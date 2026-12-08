//! Lightweight multi-threaded HTTP server for `brouter-fast`, CLI-compatible with
//! `brouter serve` and `scripts/bench_vs_java.py` (`GET /brouter?...`).

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};

use brouter_core::{
    NogoArea, OutputFormat, RoutingRequest, TurnInstructionMode, WaypointInput,
};
use brouter_expressions::{CompiledProfile, LookupMetadata};
use brouter_fast::{
    CompiledFastProfile, EvalScratch, FastRd5Store, FastRoutingEngine, FastTileStore,
    SearchPolicy, SearchScratch, alloc_profile_cache_id,
};
use brouter_mapaccess::{FileSegmentSource, SegmentSource};
use brouter_util::RawCoord;
use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "brouter_fast_server", about = "HTTP server for brouter-fast")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Serve {
        #[arg(long)]
        segments: PathBuf,
        #[arg(long)]
        profiles: PathBuf,
        #[arg(long)]
        custom_profiles: Option<PathBuf>,
        #[arg(long, default_value = "127.0.0.1:17777")]
        bind: String,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        #[arg(long, default_value_t = 60)]
        timeout_secs: u64,
        #[arg(long, default_value_t = false)]
        no_mcp: bool,
        #[arg(long, default_value_t = false)]
        exact_compat: bool,
        /// Optional directory containing prebuilt `<profile>.bfidx` acceleration indexes (ALT + MLD)
        #[arg(long)]
        index_dir: Option<PathBuf>,
    },
}

type ProfileCache = HashMap<String, (std::time::SystemTime, Arc<CompiledFastProfile>, u64)>;
type LoadedProfile = (Arc<CompiledFastProfile>, u64, Option<Arc<brouter_fast::RoutingIndex>>);

struct ServerState {
    profiles_dir: PathBuf,
    index_dir: Option<PathBuf>,
    segments_hash: Option<u64>,
    lookups: Arc<LookupMetadata>,
    store: Arc<FastTileStore>,
    profiles: parking_lot::Mutex<ProfileCache>,
    indexes: parking_lot::Mutex<HashMap<String, Option<Arc<brouter_fast::RoutingIndex>>>>,
    timeout_ms: u64,
    policy: SearchPolicy,
}

impl ServerState {
    fn get_profile(
        &self,
        name: &str,
        overrides: &HashMap<String, String>,
    ) -> Result<LoadedProfile, String> {
        let mut key = name.to_owned();
        if !overrides.is_empty() {
            let mut pairs: Vec<(&String, &String)> = overrides.iter().collect();
            pairs.sort_by_key(|(k, _)| *k);
            for (k, v) in pairs {
                key.push(';');
                key.push_str(k);
                key.push('=');
                key.push_str(v);
            }
        }
        let path = self.profiles_dir.join(format!("{name}.brf"));
        let mtime = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .unwrap_or(std::time::UNIX_EPOCH);

        let (fast, pid) = if let Some((cached_mtime, fast, pid)) = self.profiles.lock().get(&key)
            && *cached_mtime == mtime
        {
            (Arc::clone(fast), *pid)
        } else {
            let compiled = Arc::new(
                CompiledProfile::from_file(&path, Arc::clone(&self.lookups), overrides)
                    .map_err(|e| format!("profile '{name}': {e}"))?,
            );
            let fast = Arc::new(CompiledFastProfile::compile(compiled));
            let pid = alloc_profile_cache_id();
            let mut cache = self.profiles.lock();
            cache.insert(key.clone(), (mtime, Arc::clone(&fast), pid));
            (fast, pid)
        };

        let idx = if overrides.is_empty()
            && let (Some(idx_dir), Some(seg_hash)) = (&self.index_dir, self.segments_hash)
        {
            let mut idx_cache = self.indexes.lock();
            let expected = brouter_fast::IndexFingerprint::new(
                self.lookups.lookup_version,
                seg_hash,
                brouter_fast::index::metric::fingerprint_profile(&fast),
            );
            let entry = idx_cache.entry(name.to_owned()).or_insert_with(|| {
                let p = idx_dir.join(format!("{name}.bfidx"));
                brouter_fast::RoutingIndex::load(&p).ok().map(Arc::new)
            });
            entry.as_ref().filter(|i| i.matches(&expected)).cloned()
        } else {
            None
        };

        Ok((fast, pid, idx))
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                    out.push((h << 4) | l);
                    i += 3;
                } else {
                    out.push(bytes[i]);
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_query(qs: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = match pair.split_once('=') {
            Some((k, v)) => (percent_decode(k), percent_decode(v)),
            None => (percent_decode(pair), String::new()),
        };
        map.insert(k, v);
    }
    map
}

fn build_request(
    params: &HashMap<String, String>,
    timeout_ms: u64,
) -> Result<(String, HashMap<String, String>, RoutingRequest), String> {
    let lonlats = params
        .get("lonlats")
        .ok_or_else(|| "missing lonlats".to_owned())?;
    let mut wps = Vec::new();
    for (i, part) in lonlats.split('|').enumerate() {
        if part.is_empty() {
            continue;
        }
        let mut it = part.split(',');
        let lon: f64 = it
            .next()
            .ok_or("missing lon")?
            .trim()
            .parse()
            .map_err(|_| "bad lon")?;
        let lat: f64 = it
            .next()
            .ok_or("missing lat")?
            .trim()
            .parse()
            .map_err(|_| "bad lat")?;
        wps.push(WaypointInput::from_lon_lat(format!("wp{i}"), lon, lat));
    }
    if wps.len() < 2 {
        return Err("need at least 2 waypoints".into());
    }

    if let Some(straight) = params.get("straight") {
        for tok in straight.split(',') {
            if let Ok(idx) = tok.trim().parse::<usize>()
                && idx < wps.len()
            {
                wps[idx].is_direct = true;
            }
        }
    }

    let mut req = RoutingRequest::new(wps);
    req.timeout_ms = Some(timeout_ms);
    if let Some(fmt) = params.get("format") {
        req.format = OutputFormat::parse(fmt);
    }
    if let Some(alt) = params.get("alternativeidx")
        && let Ok(a) = alt.parse::<u8>()
    {
        req.alternative_idx = a;
    }
    if let Some(tm) = params.get("timode")
        && let Ok(code) = tm.parse::<i32>()
    {
        req.turn_instruction_mode = Some(TurnInstructionMode::from_code(code));
    }
    if let Some(h) = params.get("heading")
        && let Ok(deg) = h.parse::<i32>()
    {
        req.heading = Some(deg);
    }
    if let Some(ew) = params.get("exportWaypoints") {
        req.export_waypoints = ew == "1" || ew.eq_ignore_ascii_case("true");
    }

    if let Some(nogos) = params.get("nogos") {
        for (i, part) in nogos.split('|').enumerate() {
            let toks: Vec<&str> = part.split(',').filter(|s| !s.is_empty()).collect();
            if toks.len() >= 3 {
                let lon: f64 = toks[0].parse().map_err(|_| "bad nogo lon")?;
                let lat: f64 = toks[1].parse().map_err(|_| "bad nogo lat")?;
                let rad: f64 = toks[2].parse().map_err(|_| "bad nogo rad")?;
                let weight = toks.get(3).and_then(|s| s.parse::<f64>().ok());
                req.nogos.push(NogoArea::circle(
                    format!("nogo{i}"),
                    RawCoord::from_lon_lat(lon, lat),
                    rad,
                    weight,
                ));
            }
        }
    }

    for (key, closed) in [("polygons", true), ("polylines", false)] {
        if let Some(raw) = params.get(key) {
            for (i, part) in raw.split('|').enumerate() {
                let toks: Vec<&str> = part.split(',').filter(|s| !s.is_empty()).collect();
                if toks.len() < 4 {
                    continue;
                }
                let (coord_toks, weight) = if toks.len() % 2 == 1 {
                    (&toks[..toks.len() - 1], toks.last().and_then(|s| s.parse().ok()))
                } else {
                    (&toks[..], None)
                };
                let mut coords = Vec::with_capacity(coord_toks.len() / 2);
                for &[lon_s, lat_s] in coord_toks.as_chunks::<2>().0 {
                    let lon: f64 = lon_s.parse().map_err(|_| "bad shape lon")?;
                    let lat: f64 = lat_s.parse().map_err(|_| "bad shape lat")?;
                    coords.push(RawCoord::from_lon_lat(lon, lat));
                }
                req.nogos
                    .push(NogoArea::polygon(format!("{key}{i}"), coords, closed, weight));
            }
        }
    }

    let profile_name = params
        .get("profile")
        .cloned()
        .unwrap_or_else(|| "trekking".into());
    let mut overrides = HashMap::new();
    for (k, v) in params {
        if let Some(var) = k.strip_prefix("profile:") {
            overrides.insert(var.to_owned(), v.clone());
        }
    }
    Ok((profile_name, overrides, req))
}

fn write_response(mut stream: TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle_client(
    stream: TcpStream,
    state: &ServerState,
    scratch: &mut SearchScratch,
    eval_scratch: &mut Option<EvalScratch>,
) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut first_line = String::new();
    if reader.read_line(&mut first_line).is_err() || first_line.is_empty() {
        return;
    }
    // Drain request headers
    let mut hdr = String::new();
    loop {
        hdr.clear();
        match reader.read_line(&mut hdr) {
            Ok(0) | Err(_) => break,
            Ok(_) if hdr == "\r\n" || hdr == "\n" => break,
            Ok(_) => {}
        }
    }

    let target = first_line.split_whitespace().nth(1).unwrap_or("");
    let (path, qs) = target.split_once('?').unwrap_or((target, ""));
    if path != "/brouter" {
        write_response(stream, "404 Not Found", "text/plain", b"not found");
        return;
    }

    let params = parse_query(qs);
    let (profile_name, overrides, req) = match build_request(&params, state.timeout_ms) {
        Ok(v) => v,
        Err(msg) => {
            write_response(stream, "400 Bad Request", "text/plain", msg.as_bytes());
            return;
        }
    };

    let (fast_prof, pid, index_opt) = match state.get_profile(&profile_name, &overrides) {
        Ok(p) => p,
        Err(msg) => {
            write_response(stream, "400 Bad Request", "text/plain", msg.as_bytes());
            return;
        }
    };

    let es = eval_scratch.get_or_insert_with(|| fast_prof.new_scratch());
    let mut engine = FastRoutingEngine::with_store_and_compiled(
        Arc::clone(&state.store),
        fast_prof,
        pid,
    )
    .with_policy(state.policy);
    if let Some(idx) = index_opt {
        engine = engine.with_index(idx);
    }

    match engine.route_with_scratch(&req, scratch, es) {
        Ok(out) => write_response(stream, "200 OK", out.mime_type, out.formatted.as_bytes()),
        Err(err) => {
            let msg = format!("routing error: {err}");
            write_response(stream, "500 Internal Server Error", "text/plain", msg.as_bytes());
        }
    }
    scratch.trim_after_query();
}

fn main() {
    let cli = Cli::parse();
    let Command::Serve {
        segments,
        profiles,
        custom_profiles: _,
        bind,
        threads,
        timeout_secs,
        no_mcp: _,
        exact_compat,
        index_dir,
    } = cli.cmd;

    let index_dir = index_dir.or_else(|| {
        std::env::var_os("BROUTER_FAST_INDEX_DIR")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });

    let lookups = Arc::new(
        LookupMetadata::from_file(profiles.join("lookups.dat")).expect("load lookups.dat"),
    );
    let segments_hash = index_dir
        .as_ref()
        .and_then(|_| brouter_fast::index::scan::fingerprint_segments_dir(&segments).ok())
        .map(|(h, _, _)| h);
    let source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(&segments));
    let rd5 = FastRd5Store::new(source, lookups.lookup_version);
    let store = Arc::new(FastTileStore::with_defaults(rd5));

    let state = Arc::new(ServerState {
        profiles_dir: profiles,
        index_dir,
        segments_hash,
        lookups,
        store,
        profiles: parking_lot::Mutex::new(HashMap::new()),
        indexes: parking_lot::Mutex::new(HashMap::new()),
        timeout_ms: timeout_secs.saturating_mul(1000),
        policy: if exact_compat {
            SearchPolicy::ExactCompat
        } else {
            SearchPolicy::Fast
        },
    });

    let queue: Arc<(Mutex<VecDeque<TcpStream>>, Condvar)> =
        Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));

    let n_workers = threads.max(1);
    for _ in 0..n_workers {
        let state = Arc::clone(&state);
        let queue = Arc::clone(&queue);
        std::thread::spawn(move || {
            let mut scratch = SearchScratch::new();
            let mut eval_scratch: Option<EvalScratch> = None;
            loop {
                let stream = {
                    let (lock, cvar) = &*queue;
                    let mut q = lock.lock().unwrap();
                    while q.is_empty() {
                        q = cvar.wait(q).unwrap();
                    }
                    q.pop_front().unwrap()
                };
                handle_client(stream, &state, &mut scratch, &mut eval_scratch);
            }
        });
    }

    let listener = TcpListener::bind(&bind).expect("bind HTTP listener");
    for conn in listener.incoming().flatten() {
        let _ = conn.set_nodelay(true);
        let (lock, cvar) = &*queue;
        let mut q = lock.lock().unwrap();
        q.push_back(conn);
        cvar.notify_one();
    }
}
