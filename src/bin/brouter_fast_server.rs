//! Multi-threaded HTTP/1.1 server for `brouter-fast`, compatible with upstream BRouter's
//! `/brouter` and `/brouter/profile` endpoints plus `GET /health` and `.rd5` hot-reload.

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brouter_core::{NogoArea, OutputFormat, RoutingRequest, TurnInstructionMode, WaypointInput};
use brouter_expressions::{CompiledProfile, LookupMetadata};
use brouter_fast::{
    CompiledFastProfile, EvalScratch, FastRd5Store, FastRoutingEngine, FastTileStore, RoutingIndex,
    SearchPolicy, SearchScratch, alloc_profile_cache_id,
};
use brouter_mapaccess::{FileSegmentSource, SegmentSource};
use brouter_util::RawCoord;
use clap::{Parser, Subcommand};

const MAX_REQUEST_LINE_BYTES: usize = 16 * 1024;
const MAX_HEADERS: usize = 64;
const MAX_HEADER_BYTES: usize = 32 * 1024;
const MAX_BODY_BYTES: usize = 512 * 1024;
const MAX_KEEP_ALIVE_REQS: usize = 64;
const KEEP_ALIVE_IDLE_TIMEOUT: Duration = Duration::from_millis(500);
const INITIAL_READ_TIMEOUT: Duration = Duration::from_secs(10);
const WRITE_TIMEOUT: Duration = Duration::from_secs(30);
const HOT_RELOAD_CHECK_INTERVAL: Duration = Duration::from_secs(5);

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
        /// Byte budget (MiB) for cached decoded profile-independent raw tiles
        #[arg(long, default_value_t = 96)]
        raw_cache_mb: usize,
        /// Byte budget (MiB) for cached compiled per-profile CSR overlays
        #[arg(long, default_value_t = 256)]
        overlay_cache_mb: usize,
        /// Maximum number of `.bfidx` profile indexes kept resident simultaneously (LRU)
        #[arg(long, default_value_t = 6)]
        max_indexes: usize,
    },
}

type ProfileCache = HashMap<String, (SystemTime, Arc<CompiledFastProfile>, u64)>;
type LoadedProfile = (Arc<CompiledFastProfile>, u64, Option<Arc<RoutingIndex>>);

struct IndexLru {
    cap: usize,
    tick: u64,
    entries: HashMap<String, (u64, Option<Arc<RoutingIndex>>)>,
}

impl IndexLru {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            tick: 0,
            entries: HashMap::new(),
        }
    }

    fn get_or_load(
        &mut self,
        name: &str,
        idx_dir: &Path,
        expected: &brouter_fast::IndexFingerprint,
    ) -> Option<Arc<RoutingIndex>> {
        self.tick += 1;
        let now = self.tick;
        if let Some((used, val)) = self.entries.get_mut(name) {
            *used = now;
            return val.as_ref().filter(|i| i.matches(expected)).cloned();
        }
        let path = idx_dir.join(format!("{name}.bfidx"));
        let loaded = RoutingIndex::load(&path).ok().map(Arc::new);
        if loaded.is_some() {
            while self.resident_count() >= self.cap {
                let victim = self
                    .entries
                    .iter()
                    .filter(|(_, (_, v))| v.is_some())
                    .min_by_key(|(_, (t, _))| *t)
                    .map(|(k, _)| k.clone());
                match victim {
                    Some(k) => {
                        self.entries.remove(&k);
                    }
                    None => break,
                }
            }
        }
        let ret = loaded.as_ref().filter(|i| i.matches(expected)).cloned();
        self.entries.insert(name.to_owned(), (now, loaded));
        ret
    }

    fn resident_count(&self) -> usize {
        self.entries.values().filter(|(_, v)| v.is_some()).count()
    }

    fn clear(&mut self) {
        self.entries.clear();
    }
}

struct StoreSlot {
    store: Arc<FastTileStore>,
    segments_hash: Option<u64>,
    last_checked: Instant,
}

struct ServerState {
    segments_dir: PathBuf,
    profiles_dir: PathBuf,
    custom_profiles_dir: Option<PathBuf>,
    index_dir: Option<PathBuf>,
    raw_cache_bytes: usize,
    overlay_cache_bytes: usize,
    lookups: Arc<LookupMetadata>,
    store_slot: parking_lot::Mutex<StoreSlot>,
    profiles: parking_lot::Mutex<ProfileCache>,
    custom_sources: parking_lot::Mutex<HashMap<String, (SystemTime, String)>>,
    indexes: parking_lot::Mutex<IndexLru>,
    next_custom_id: AtomicU64,
    timeout_ms: u64,
    policy: SearchPolicy,
}

fn is_safe_profile_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn build_tile_store(
    segments: &Path,
    lookup_version: i16,
    raw_bytes: usize,
    overlay_bytes: usize,
) -> Arc<FastTileStore> {
    let source: Arc<dyn SegmentSource> = Arc::new(FileSegmentSource::new(segments));
    let rd5 = FastRd5Store::new(source, lookup_version);
    Arc::new(FastTileStore::new(rd5, raw_bytes, overlay_bytes))
}

impl ServerState {
    fn current_store_and_hash(&self) -> (Arc<FastTileStore>, Option<u64>) {
        let mut slot = self.store_slot.lock();
        if slot.last_checked.elapsed() >= HOT_RELOAD_CHECK_INTERVAL {
            slot.last_checked = Instant::now();
            let fresh_hash =
                brouter_fast::index::scan::fingerprint_segments_dir(&self.segments_dir)
                    .ok()
                    .map(|(h, _, _)| h);
            if fresh_hash != slot.segments_hash {
                slot.store = build_tile_store(
                    &self.segments_dir,
                    self.lookups.lookup_version,
                    self.raw_cache_bytes,
                    self.overlay_cache_bytes,
                );
                slot.segments_hash = fresh_hash;
                self.indexes.lock().clear();
            }
        }
        (Arc::clone(&slot.store), slot.segments_hash)
    }

    fn save_custom_profile(&self, id_opt: Option<&str>, source: &str) -> Result<String, String> {
        let id = match id_opt {
            Some(existing) => {
                if !existing.starts_with("custom_") || !is_safe_profile_name(existing) {
                    return Err("invalid custom profile id".into());
                }
                existing.to_owned()
            }
            None => {
                let ts = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis();
                let seq = self.next_custom_id.fetch_add(1, Ordering::Relaxed);
                format!("custom_{ts}_{seq}")
            }
        };

        // Compile immediately to validate syntax and lookups before storing.
        let compiled = Arc::new(
            CompiledProfile::compile(
                &id,
                source,
                Arc::clone(&self.lookups),
                &HashMap::new(),
                false,
            )
            .map_err(|e| format!("profile compile error: {e}"))?,
        );
        let fast = Arc::new(CompiledFastProfile::compile(compiled));
        let pid = alloc_profile_cache_id();
        let now = SystemTime::now();

        if let Some(dir) = &self.custom_profiles_dir {
            std::fs::create_dir_all(dir).map_err(|e| format!("create custom_profiles dir: {e}"))?;
            let path = dir.join(format!("{id}.brf"));
            let tmp = dir.join(format!("{id}.brf.tmp"));
            std::fs::write(&tmp, source.as_bytes())
                .map_err(|e| format!("write custom profile: {e}"))?;
            std::fs::rename(&tmp, &path).map_err(|e| format!("install custom profile: {e}"))?;
        }
        self.custom_sources
            .lock()
            .insert(id.clone(), (now, source.to_owned()));

        let mut cache = self.profiles.lock();
        cache.retain(|k, _| k != &id && !k.starts_with(&format!("{id};")));
        cache.insert(id.clone(), (now, fast, pid));
        Ok(id)
    }

    fn get_profile(
        &self,
        name: &str,
        overrides: &HashMap<String, String>,
        segments_hash: Option<u64>,
        load_index: bool,
    ) -> Result<LoadedProfile, String> {
        if !is_safe_profile_name(name) {
            return Err(format!("invalid profile name '{name}'"));
        }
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

        let is_custom = name.starts_with("custom_");
        let (fast, pid) = if is_custom {
            // Check in-memory custom profile first, then --custom-profiles directory.
            let mem = self.custom_sources.lock().get(name).cloned();
            if let Some((stamp, src)) = mem {
                if let Some((cached_mtime, fast, pid)) = self.profiles.lock().get(&key)
                    && *cached_mtime == stamp
                {
                    (Arc::clone(fast), *pid)
                } else {
                    let compiled = Arc::new(
                        CompiledProfile::compile(
                            name,
                            &src,
                            Arc::clone(&self.lookups),
                            overrides,
                            false,
                        )
                        .map_err(|e| format!("profile '{name}': {e}"))?,
                    );
                    let fast = Arc::new(CompiledFastProfile::compile(compiled));
                    let pid = alloc_profile_cache_id();
                    self.profiles
                        .lock()
                        .insert(key.clone(), (stamp, Arc::clone(&fast), pid));
                    (fast, pid)
                }
            } else if let Some(dir) = &self.custom_profiles_dir {
                let path = dir.join(format!("{name}.brf"));
                let mtime = std::fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .map_err(|e| format!("custom profile '{name}': {e}"))?;
                if let Some((cached_mtime, fast, pid)) = self.profiles.lock().get(&key)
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
                    self.profiles
                        .lock()
                        .insert(key.clone(), (mtime, Arc::clone(&fast), pid));
                    (fast, pid)
                }
            } else {
                return Err(format!("unknown custom profile '{name}'"));
            }
        } else {
            let path = self.profiles_dir.join(format!("{name}.brf"));
            let mtime = std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .unwrap_or(UNIX_EPOCH);

            if let Some((cached_mtime, fast, pid)) = self.profiles.lock().get(&key)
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
                self.profiles
                    .lock()
                    .insert(key.clone(), (mtime, Arc::clone(&fast), pid));
                (fast, pid)
            }
        };

        let idx = if load_index
            && !is_custom
            && overrides.is_empty()
            && let (Some(idx_dir), Some(seg_hash)) = (&self.index_dir, segments_hash)
        {
            let expected = brouter_fast::IndexFingerprint::new(
                self.lookups.lookup_version,
                seg_hash,
                brouter_fast::index::metric::fingerprint_profile(&fast),
            );
            self.indexes.lock().get_or_load(name, idx_dir, &expected)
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

    if let Some(nogos) = params.get("nogos") {
        for (i, part) in nogos.split('|').enumerate() {
            if part.is_empty() {
                continue;
            }
            let nums: Vec<f64> = part
                .split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            if nums.len() >= 3 {
                let w = nums.get(3).copied().filter(|w| *w >= 0.0);
                req.nogos.push(NogoArea::circle(
                    format!("nogo{i}"),
                    RawCoord::from_lon_lat(nums[0], nums[1]),
                    nums[2],
                    w,
                ));
            }
        }
    }
    for (param_name, closed) in [("polygons", true), ("polylines", false)] {
        if let Some(val) = params.get(param_name) {
            for (i, part) in val.split('|').enumerate() {
                if part.is_empty() {
                    continue;
                }
                let nums: Vec<f64> = part
                    .split(',')
                    .filter_map(|s| s.trim().parse().ok())
                    .collect();
                let n_coords = nums.len() / 2;
                let weight = if nums.len() % 2 == 1 {
                    nums.last().copied().filter(|w| *w >= 0.0)
                } else {
                    None
                };
                if n_coords >= 2 {
                    let pts: Vec<RawCoord> = (0..n_coords)
                        .map(|j| RawCoord::from_lon_lat(nums[j * 2], nums[j * 2 + 1]))
                        .collect();
                    req.nogos.push(NogoArea::polygon(
                        format!("{param_name}{i}"),
                        pts,
                        closed,
                        weight,
                    ));
                }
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

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
) -> Result<Option<String>, ()> {
    let mut buf = Vec::new();
    loop {
        let avail = match reader.fill_buf() {
            Ok([]) => {
                return if buf.is_empty() {
                    Ok(None)
                } else {
                    Ok(Some(String::from_utf8_lossy(&buf).into_owned()))
                };
            }
            Ok(b) => b,
            Err(_) => return Err(()),
        };
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            if buf.len() + pos + 1 > max_bytes {
                return Err(());
            }
            buf.extend_from_slice(&avail[..=pos]);
            reader.consume(pos + 1);
            return Ok(Some(String::from_utf8_lossy(&buf).into_owned()));
        }
        if buf.len() + avail.len() > max_bytes {
            return Err(());
        }
        buf.extend_from_slice(avail);
        let len = avail.len();
        reader.consume(len);
    }
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) -> bool {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).is_ok()
        && stream.write_all(body).is_ok()
        && stream.flush().is_ok()
}

fn handle_client(
    mut stream: TcpStream,
    state: &ServerState,
    scratch: &mut SearchScratch,
    eval_scratch: &mut Option<EvalScratch>,
) {
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    for req_idx in 0..MAX_KEEP_ALIVE_REQS {
        let read_timeout = if req_idx == 0 {
            INITIAL_READ_TIMEOUT
        } else {
            KEEP_ALIVE_IDLE_TIMEOUT
        };
        let _ = reader.get_ref().set_read_timeout(Some(read_timeout));

        let first_line = match read_bounded_line(&mut reader, MAX_REQUEST_LINE_BYTES) {
            Ok(Some(line)) if !line.trim().is_empty() => line,
            Ok(_) => return,
            Err(()) => {
                let _ = write_response(
                    &mut stream,
                    "414 URI Too Long",
                    "text/plain",
                    b"request line too long or read error",
                    false,
                );
                return;
            }
        };

        let mut parts = first_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let target = parts.next().unwrap_or("");
        let version = parts.next().unwrap_or("HTTP/1.0");

        let mut content_length: usize = 0;
        let mut conn_header_close = false;
        let mut conn_header_keep_alive = false;
        let mut header_bytes = 0usize;
        let mut header_count = 0usize;
        loop {
            let line = match read_bounded_line(&mut reader, MAX_HEADER_BYTES) {
                Ok(Some(l)) => l,
                _ => return,
            };
            if line == "\r\n" || line == "\n" {
                break;
            }
            header_count += 1;
            header_bytes += line.len();
            if header_count > MAX_HEADERS || header_bytes > MAX_HEADER_BYTES {
                let _ = write_response(
                    &mut stream,
                    "431 Request Header Fields Too Large",
                    "text/plain",
                    b"headers too large",
                    false,
                );
                return;
            }
            if let Some((k, v)) = line.split_once(':') {
                let k = k.trim();
                let v = v.trim();
                if k.eq_ignore_ascii_case("content-length") {
                    content_length = v.parse().unwrap_or(0);
                } else if k.eq_ignore_ascii_case("connection") {
                    if v.eq_ignore_ascii_case("close") {
                        conn_header_close = true;
                    } else if v.eq_ignore_ascii_case("keep-alive") {
                        conn_header_keep_alive = true;
                    }
                }
            }
        }

        if content_length > MAX_BODY_BYTES {
            let _ = write_response(
                &mut stream,
                "413 Payload Too Large",
                "text/plain",
                b"request body exceeds 512 KiB limit",
                false,
            );
            return;
        }
        let mut body = vec![0u8; content_length];
        if content_length > 0 && reader.read_exact(&mut body).is_err() {
            return;
        }

        let keep_alive = req_idx + 1 < MAX_KEEP_ALIVE_REQS
            && !conn_header_close
            && (version == "HTTP/1.1" || conn_header_keep_alive);

        let (path, qs) = target.split_once('?').unwrap_or((target, ""));

        if path == "/health" && method == "GET" {
            let (store, _) = state.current_store_and_hash();
            let stats = store.stats();
            let loaded_indexes = state.indexes.lock().resident_count();
            let json = format!(
                "{{\"status\":\"ok\",\"raw_cache_bytes\":{},\"overlay_cache_bytes\":{},\"loaded_indexes\":{}}}",
                stats.raw_bytes, stats.overlay_bytes, loaded_indexes
            );
            if !write_response(
                &mut stream,
                "200 OK",
                "application/json",
                json.as_bytes(),
                keep_alive,
            ) || !keep_alive
            {
                return;
            }
            continue;
        }

        if method == "POST" && (path == "/brouter/profile" || path.starts_with("/brouter/profile/"))
        {
            let existing_id = path
                .strip_prefix("/brouter/profile/")
                .filter(|s| !s.is_empty());
            let body_str = match std::str::from_utf8(&body) {
                Ok(s) => s,
                Err(_) => {
                    let _ = write_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        b"{\"error\":\"profile body must be valid UTF-8\"}",
                        keep_alive,
                    );
                    if !keep_alive {
                        return;
                    }
                    continue;
                }
            };
            let ok = match state.save_custom_profile(existing_id, body_str) {
                Ok(id) => {
                    let resp = format!("{{\"profileid\":\"{id}\"}}");
                    write_response(
                        &mut stream,
                        "200 OK",
                        "application/json",
                        resp.as_bytes(),
                        keep_alive,
                    )
                }
                Err(msg) => {
                    let resp = serde_json::json!({ "error": msg }).to_string();
                    write_response(
                        &mut stream,
                        "400 Bad Request",
                        "application/json",
                        resp.as_bytes(),
                        keep_alive,
                    )
                }
            };
            if !ok || !keep_alive {
                return;
            }
            continue;
        }

        if path != "/brouter" {
            let ok = write_response(
                &mut stream,
                "404 Not Found",
                "text/plain",
                b"not found",
                keep_alive,
            );
            if !ok || !keep_alive {
                return;
            }
            continue;
        }

        let params = parse_query(qs);
        let (profile_name, overrides, req) = match build_request(&params, state.timeout_ms) {
            Ok(v) => v,
            Err(msg) => {
                let ok = write_response(
                    &mut stream,
                    "400 Bad Request",
                    "text/plain",
                    msg.as_bytes(),
                    keep_alive,
                );
                if !ok || !keep_alive {
                    return;
                }
                continue;
            }
        };

        let (store, segments_hash) = state.current_store_and_hash();
        let need_index = req.alternative_idx == 0
            && req
                .waypoints
                .windows(2)
                .any(|w| !w[1].is_direct && w[0].coord.distance_to(w[1].coord) >= 24_000.0);
        let (fast_prof, pid, index_opt) =
            match state.get_profile(&profile_name, &overrides, segments_hash, need_index) {
                Ok(p) => p,
                Err(msg) => {
                    let ok = write_response(
                        &mut stream,
                        "400 Bad Request",
                        "text/plain",
                        msg.as_bytes(),
                        keep_alive,
                    );
                    if !ok || !keep_alive {
                        return;
                    }
                    continue;
                }
            };

        let es = eval_scratch.get_or_insert_with(|| fast_prof.new_scratch());
        let mut engine = FastRoutingEngine::with_store_and_compiled(store, fast_prof, pid)
            .with_policy(state.policy);
        if let Some(idx) = index_opt {
            engine = engine.with_index(idx);
        }

        let ok = match engine.route_with_scratch(&req, scratch, es) {
            Ok(out) => write_response(
                &mut stream,
                "200 OK",
                out.mime_type,
                out.formatted.as_bytes(),
                keep_alive,
            ),
            Err(err) => {
                let msg = format!("routing error: {err}");
                write_response(
                    &mut stream,
                    "500 Internal Server Error",
                    "text/plain",
                    msg.as_bytes(),
                    keep_alive,
                )
            }
        };
        scratch.trim_after_query();
        if !ok || !keep_alive {
            return;
        }
    }
}

fn main() {
    let cli = Cli::parse();
    let Command::Serve {
        segments,
        profiles,
        custom_profiles,
        bind,
        threads,
        timeout_secs,
        no_mcp: _,
        exact_compat,
        index_dir,
        raw_cache_mb,
        overlay_cache_mb,
        max_indexes,
    } = cli.cmd;

    let index_dir = index_dir.or_else(|| {
        std::env::var_os("BROUTER_FAST_INDEX_DIR")
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });

    let lookups = Arc::new(
        LookupMetadata::from_file(profiles.join("lookups.dat")).expect("load lookups.dat"),
    );
    let raw_cache_bytes = raw_cache_mb.saturating_mul(1024 * 1024);
    let overlay_cache_bytes = overlay_cache_mb.saturating_mul(1024 * 1024);
    let segments_hash = brouter_fast::index::scan::fingerprint_segments_dir(&segments)
        .ok()
        .map(|(h, _, _)| h);
    let store = build_tile_store(
        &segments,
        lookups.lookup_version,
        raw_cache_bytes,
        overlay_cache_bytes,
    );

    let state = Arc::new(ServerState {
        segments_dir: segments,
        profiles_dir: profiles,
        custom_profiles_dir: custom_profiles,
        index_dir,
        raw_cache_bytes,
        overlay_cache_bytes,
        lookups,
        store_slot: parking_lot::Mutex::new(StoreSlot {
            store,
            segments_hash,
            last_checked: Instant::now(),
        }),
        profiles: parking_lot::Mutex::new(HashMap::new()),
        custom_sources: parking_lot::Mutex::new(HashMap::new()),
        indexes: parking_lot::Mutex::new(IndexLru::new(max_indexes)),
        next_custom_id: AtomicU64::new(1),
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
