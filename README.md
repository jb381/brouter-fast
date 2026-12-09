# `brouter-fast`

[![CI](https://github.com/jb381/brouter-fast/actions/workflows/ci.yml/badge.svg)](https://github.com/jb381/brouter-fast/actions/workflows/ci.yml)

> **Status: Experimental Proof of Concept**
>
> `brouter-fast` is an experimental, ground-up Rust rewrite of the [BRouter](https://github.com/abrensch/brouter) routing engine built to explore how fast BRouter-compatible routing can run when redesigned around data-oriented layouts, bytecode profile evaluation, and bidirectional corridor search.
>
> All benchmark numbers below were measured in a **local, sandboxed test environment** (single Linux workstation, 4 Central Europe `.rd5` tiles covering `727 MiB` of Germany/Switzerland/Austria/Alsace, loopback HTTP, no public traffic or long-term production soak). While it is significantly faster than both upstream Java BRouter 1.7.10 and [`brouter-rust`](https://github.com/jb381/brouter-rust)'s `brouter-core` in these benchmarks, it is **not yet a battle-tested production replacement** for upstream BRouter.

---

## What It Is

`brouter-fast` is a drop-in compatible routing engine targeting [`brouter-core`](https://github.com/jb381/brouter-rust)'s types (`RoutingRequest`, `RouteOutput`, `OsmTrack`, `CompiledProfile`, `SegmentSource`) and official `brouter.de` 5°×5° `.rd5` segment files + `.brf` profiles.

It supports:
- `StdModel` (cycling/hiking profiles with elevation hysteresis, turn/crossing/node costs, and classifier `initialcost`) and `KinematicModel` / `KinematicNoCostModel` (cars/velomobiles with speed/energy physics).
- Turn restrictions, circular/polyline/polygon no-go zones (hard and weighted soft penalties), alternative routes (`0..=3`), multi-via & direct beeline legs, voice hints, roundtrips, `GetElev`/`GetInfo`, `point_info`, and GPX / GeoJSON / KML / CSV output.
- Zero route-answer caching — every speedup applies to arbitrary unseen origin/destination pairs.
- `SearchPolicy::ExactCompat` fallback mode for legacy 2-pass exact queue compatibility.
- Optional offline `.bfidx` acceleration indexes (Coarse ALT landmarks + 3-level MLD/CRP overlay with certified narrow-first corridor search and dynamic nogo bypass).
- Multi-threaded HTTP/1.1 server (`brouter_fast_server`) with keep-alive connections, bounded request/body/timeout limits, `POST /brouter/profile` & `/brouter/profile/{id}` custom profile uploads, `GET /health`, configurable cache/index budgets, and automatic `.rd5` hot-reload.

---

## How Fast Is It?

All results below were measured on a single Linux workstation against the **exact same 4 Central Europe `.rd5` files** (`E5_N45`, `E5_N50`, `E10_N45`, `E10_N50`, `727.4 MiB`, `93,400` populated 1/32° micro-tiles) and upstream `profiles2/` `.brf` profiles, using release builds (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`).

### 1. Head-to-Head vs Upstream Java BRouter 1.7.10 (HTTP Server, 4 Threads)

Measured via `bench_vs_java.py` comparing `brouter_fast_server` against `brouter-1.7.10-all.jar` (OpenJDK 21 JRE, `-Xmx512m`) over loopback HTTP:

| Metric | Java BRouter 1.7.10 | `brouter-fast` (Default, Zero-Preproc) | `brouter-fast` (Opt-in ALT+MLD Index) |
|---|---:|---:|---:|
| **Cold Start** (launch → first HTTP 200) | `963.6–1,049.4 ms` (`105–113 MiB`) | **`43.8 ms`** (`13.3 MiB`) — **24.0× faster** | **`41.6 ms`** (`13.4 MiB`) — **23.2× faster** |
| **Warm Latency (13 routes, geomean)** | `1.00×` (`30,019 ms` sum) | **16.58×** (`1,743 ms` sum; `7.98×–25.64×`) | **18.70×** (`1,475 ms` sum; `7.84×–35.87×`) |
| **Cold First-Hit (32 routes, geomean)** | `1.00×` | **9.28×** (up to **25.81×**) | **8.49×** (up to **26.54×**) |
| **Concurrent Throughput — 1 worker** | `2.3 req/s` | **`22.4 req/s`** (**9.83×**) | **`27.5 req/s`** (**12.13×**) |
| **Concurrent Throughput — 4 workers** | `6.8–6.9 req/s` | **`71.9 req/s`** (**10.57×**) | **`87.5 req/s`** (**12.76×**) |
| **Concurrent Throughput — 8 workers** | `5.6–6.3 req/s` | **`71.0 req/s`** (**11.32×**, 0 errs) | **`87.2 req/s`** (**15.58×**, 0 errs) |
| **Idle / Warm / Post-Load RSS** | `105–113 / 189–191 / 338–388 MiB` | `13.3 / 687.5 / 747.6 MiB` | `13.4 / 1,225.5 / 1,336.4 MiB` |
| **Cost Parity (32 real routes/profiles/features)** | Reference | **0 cases > 0.5%** (24 exact `0.0 m`, 2 lower cost, max **`+0.41%`**) | **0 cases > 0.5%** (24 exact `0.0 m`, 2 lower cost, max **`+0.20%`**) |

#### Selected Per-Route Warm HTTP Latencies vs Java BRouter 1.7.10 (Median)

| Route | Profile | Java 1.7.10 | `brouter-fast` Default | Speedup | `brouter-fast` ALT+MLD | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Frankfurt city (3 km) | `trekking` | `125.7 ms` | **`6.3 ms`** | **19.9×** | `6.7 ms` | 18.7× |
| Cologne city (3 km) | `fastbike` | `113.1 ms` | **`5.1 ms`** | **22.4×** | `5.1 ms` | 22.4× |
| Munich → Starnberg (25 km) | `fastbike` | `770.2 ms` | **`40.0 ms`** | **19.3×** | `40.1 ms` | 19.1× |
| Zurich → Winterthur (25 km) | `trekking` | `899.3 ms` | **`112.7 ms`** | **8.0×** | `115.0 ms` | 7.8× |
| Freiburg → Titisee (35 km) | `mtb` | `1,055.4 ms` | `99.5 ms` | 10.6× | **`40.3 ms`** | **26.1×** |
| Basel → Strasbourg (130 km) | `fastbike` | `1,767.9 ms` | **`98.5 ms`** | **18.0×** | `116.0 ms` | 15.5× |
| Zurich → Interlaken (120 km) | `trekking` | `7,039.3 ms` | `274.6 ms` | 25.6× | **`231.7 ms`** | **30.5×** |
| Munich → Innsbruck Alps (140 km) | `trekking` | `6,190.6 ms` | `351.7 ms` | 17.6× | **`310.8 ms`** | **20.0×** |
| Frankfurt → Cologne (180 km) | `fastbike` | `8,670.8 ms` | `574.7 ms` | 15.1× | **`465.4 ms`** | **18.6×** |
| Frankfurt → Nuremberg (220 km) | `car-vario` | `2,265.8 ms` | `96.3 ms` | 23.5× | **`64.1 ms`** | **35.9×** |

### 2. Head-to-Head vs `brouter-core` (In-Process Rust, `bench_suite --full --runs 3`)

| Suite / Mode | Warm Geomean vs `brouter-core` | Warm Range (15 Speed Routes) | Cold Uncached Geomean (vs Warm Core) | Total Warm Time (15 Speed Routes) | Cost Parity |
|---|---:|---:|---:|---:|---|
| **Default (Zero Preprocessing)**, 38-case suite | **13.74×** | `6.01×` – **`41.21×`** (`380 km` car) | **5.75×** | `2,285.0 ms` | **0 diffs across all 38 cases** (27 exact, 2 lower, 9 `<= 0.41%`) |
| **Opt-in ALT+MLD Index**, 15 speed routes | **15.77×** | `5.96×` – **`48.63×`** (`380 km` car) | **7.33×** | `1,984.5 ms` | **0 diffs across all 15 routes** (9 exact, 1 lower, 5 `<= 0.25%`) |

Notable profile cases in the 38-case default suite: `profile_mtb` matches `brouter-core` identically (`+0.00% EXACT`, `96.9 ms`, `11.5×`) and `profile_car_nocost` (`KinematicNoCostModel`) runs bidirectional A\* at `26.2 ms` (`7.6×`, `+0.00% EXACT`).

---

## Why Is It Faster?

Upstream BRouter (and direct ports like `brouter-core`) spend the bulk of route time in three places: bit-level `.rd5` decoding, AST-interpreted `.brf` tag evaluation per edge, and pointer-heavy unidirectional 2-pass A\* with full graph wipes between passes. `brouter-fast` attacks every stage of the pipeline:

1. **Zero-Allocation LUT `.rd5` Decoder (`src/rd5/`, `src/tile/raw.rs`)**
   - Single-pass profile-independent tile decoding using a 64-bit bit reservoir (`BitReader64`), a 12-bit varbit lookup table, branchless `decode_bounded`, a flat 8-bit primary Huffman LUT (`FlatHuffmanDecoder`), `crc32fast`, and degree-index header caching (`FastRd5Store`).
2. **Bytecode `.brf` Profile VM (`src/profile/`)**
   - Compiles `.brf` expression ASTs into a flat bytecode VM (`BytecodeProgram`) with inline 1-/2-value lookups, short-circuit jumps, cross-tile filtered tag caches (`way_cache` / `node_cache`), precomputed elevation divisors/cutoffs (`DirWayProps`), and interval-arithmetic minimum cost-factor certification.
3. **Immutable Per-`(Tile, Profile)` CSR Overlays (`src/tile/`, `src/search/graph.rs`)**
   - Compiles each tile once per profile into a compact 16-byte CSR adjacency array (`InternalAdjEntry`) with L1-resident deduplicated `unique_way_props`, inline straight-edge meter distances (`fast_dist_m: u8`), 2-core dead-end & degree-2 pass-through topology flags, cached bit-exact `meter_scales`, and bitset boundary flags (`node_has_ext`).
   - Interior nodes (~98% of the graph) are never copied into per-query data structures; only ~2% external boundary links are woven lazily into `QueryGraph`.
4. **Cache-Friendly Kernels & Two-Stage Corridor Bidirectional A\* (`src/search/`)**
   - **Data layout**: Branchless 4-ary packed `u64` min-heap (`FourAryHeap`), exact 64-byte `Copy` `StdLabel` / `KinLabel` states, compact 4-byte hot/cold dominance & stale-pop arrays (avoiding 64-byte cache misses on dominated/stale pops), L2-resident 1-bit closed bitsets with O(touched) dirty resets, and reusable scratch arenas with post-query capacity trimming.
   - **Graph pruning**: Zero-`raw.links`-touch fast path on straight internal edges, 2-core dead-end tree pruning, and post-pop degree-2 chain fast-forwarding.
   - **Two-Stage Corridor Search (default, zero preprocessing)**: Short/regional legs (`< 25 km`) and alternatives run single-pass Bidirectional A\* (including `KinematicNoCostModel` and classifier-aware meeting slack for non-certified profiles like `mtb`). Long legs (`>= 25 km`) run a fast Stage-1 goal-directed Fast-Lane guide pass (with automatic unfiltered fallback) to extract a tight tile corridor + valid upper bound, followed by a preloaded, **lock-free 2-thread wave-synced parallel Stage-2** Bidirectional A\* refinement (automatically single-threaded under high server concurrency).
   - **Cold prefetching**: Parallel waypoint and corridor tile prefetching (`prefetch_coords_parallel`, `prefetch_corridor_parallel`).
5. **Linear Detail Replay (`src/replay.rs`)**
   - Replays the winning path in `O(path length)` directly over the already-attached `QueryGraph` to generate exact transfer points, `MessageData`, kinematic time/energy, and voice-hint off-track branches — completely eliminating Java BRouter's graph wipes and tile re-decoding.
6. **Optional Precomputed `.bfidx` Indexes (`src/index/`)**
   - **Coarse ALT (`alt.rs`)**: 1/16° directed 16-landmark lower bounds (`~3 MiB/profile`, built in ~5–6 s on 6 cores), mathematically certified admissible for eligible `StdModel` profiles and gated per leg so Euclidean-tight legs incur zero overhead.
   - **3-Level MLD/CRP (`mld.rs`)**: Adaptive tile-portal overlay (`~24–40 MiB/profile`, compact `u16`-target CSR matrices in RAM, built in ~12–19 s on 6 cores) with dynamic nogo dirty-cell bypass, model-aware slack corridors, and a certified narrow-first Stage-2 fast path (automatically widening with the incumbent upper bound if needed).

---

## Trade-Offs & Limitations (Honest Caveats)

- **Sandboxed proof of concept**: Tested on 4 Central Europe `.rd5` tiles (`727 MiB`) on a single Linux machine. While the HTTP server supports HTTP/1.1 keep-alive, timeouts, request/body size limits, `/health`, custom profile uploads, and `.rd5` hot-reload, it is still a minimal stdlib TCP server without TLS, authentication, or per-IP rate limiting — place it behind a reverse proxy if exposing beyond localhost.
- **Higher warm memory footprint**: Caching decoded raw tiles (default `96 MiB`) + compiled per-profile CSR overlays (default `256 MiB`) trades RAM for speed (`~688 MiB` warm RSS vs Java's `~190 MiB` in the 32-route mixed-profile HTTP suite; `~1.23 GiB` when 4 MLD `.bfidx` indexes are resident). Idle RSS is much lower than Java (`13.3 MiB` vs `105–113 MiB`), and cache budgets are tunable via `--raw-cache-mb`, `--overlay-cache-mb`, and `--max-indexes`.
- **Heuristic parity**: `SearchPolicy::Fast` targets `<= 0.5%` route-cost parity with `brouter-core`/Java and currently achieves **0 diffs across all 38 `bench_suite` cases** (max `+0.41%`) and **0 cost diffs > 0.5% across all 32 Java HTTP routes** (max `+0.41%` default, `+0.20%` MLD). Use `SearchPolicy::ExactCompat` (`--exact-compat` on the server) when strict legacy queue equivalence is required.
- **Opt-in MLD trade-offs**: MLD boosts warm speed (`18.70×` vs Java, up to `48.6×` vs `brouter-core` on 380 km car routes), cold speed (`7.33×` vs `brouter-core`), and mixed HTTP throughput (`87.5 req/s`), while adding ~12–19 s per-profile offline builds (schema v2, auto-invalidated on segment/profile changes) and ~120–150 MiB RAM per resident indexed profile.

---

## Quick Start

Requires **Rust 1.89+** (Edition 2024). Dependencies on `brouter-util`, `brouter-codec`, `brouter-expressions`, `brouter-mapaccess`, and `brouter-core` are fetched automatically from [`jb381/brouter-rust`](https://github.com/jb381/brouter-rust).

### 1. Run Tests & Clippy (Works Standalone Out of the Box)

Upstream `profiles2/` profiles and `lookups.dat` are bundled in `fixtures/profiles2/`, so all unit tests, bytecode VM parity tests, and synthetic adversarial tests run immediately without downloading map data:

```bash
git clone https://github.com/jb381/brouter-fast.git
cd brouter-fast

cargo test --release
cargo clippy --all-targets -- -D warnings
```

*(Real-map integration tests automatically activate when `.rd5` tiles such as `E5_N50.rd5` are placed in `segments-full/`.)*

### 2. Download `.rd5` Segments (Optional, for Real Routing & Benchmarks)

Download official 5°×5° segments from `https://brouter.de/brouter/segments4/` into `segments-full/`, e.g. the Central Europe benchmark set:

```bash
mkdir -p segments-full
for tile in E5_N45 E5_N50 E10_N45 E10_N50; do
  curl -fL "https://brouter.de/brouter/segments4/${tile}.rd5" -o "segments-full/${tile}.rd5"
done
```

### 3. Route via CLI or HTTP Server

```bash
# Single route on the CLI (outputs GeoJSON + timing stats)
cargo run --release --bin brouter_fast -- \
  --segments segments-full \
  --profile fixtures/profiles2/trekking.brf \
  --lonlats "8.6821,50.1109|8.6512,50.1155" \
  --format geojson --stats

# Drop-in HTTP/1.1 server compatible with BRouter's /brouter and /brouter/profile endpoints
cargo run --release --bin brouter_fast_server -- serve \
  --segments segments-full \
  --profiles fixtures/profiles2 \
  --bind 127.0.0.1:17777 \
  --threads 4 \
  --raw-cache-mb 96 \
  --overlay-cache-mb 256 \
  --max-indexes 6

# Query a route
curl "http://127.0.0.1:17777/brouter?lonlats=8.6821,50.1109|8.6512,50.1155&profile=trekking&format=geojson"

# Upload a custom .brf profile (compatible with BRouter-Web)
curl -X POST --data-binary @fixtures/profiles2/trekking.brf "http://127.0.0.1:17777/brouter/profile"

# Check health & cache usage
curl "http://127.0.0.1:17777/health"
```

### 4. Run the Benchmark Suite Against `brouter-core`

```bash
# Full 38-case cold + warm + parity suite vs brouter-core
cargo run --release --bin bench_suite -- --full --runs 3

# Fast warm-only iteration pass
cargo run --release --bin bench_suite -- --runs 3 --skip-core --skip-cold
```

### 5. Optional Precomputed Indexes (`.bfidx`, Schema v2)

Build ALT indexes (default) or ALT+MLD indexes (`--mld true`) from the exact segments and profiles the server uses:

```bash
# Coarse ALT only (~3 MiB/profile, ~5-6 s build)
cargo run --release --bin brouter_fast_index -- \
  --segments segments-full --profiles-dir fixtures/profiles2 \
  --profiles trekking,fastbike,car-vario,mtb --out-dir indexes

# ALT + 3-level MLD (~24-40 MiB/profile, ~17-24 s build on 6 workers)
cargo run --release --bin brouter_fast_index -- \
  --segments segments-full --profiles-dir fixtures/profiles2 \
  --profiles trekking,fastbike,car-vario,mtb --out-dir indexes \
  --alt true --mld true --workers 6
```

Pass `--index-dir indexes` (or set `BROUTER_FAST_INDEX_DIR=indexes`) to `brouter_fast_server serve` or `bench_suite`. Indexes are loaded lazily on long non-alternative legs (`>= 24 km`), validated via CRC32 and segment/profile fingerprints, evicted via LRU (`--max-indexes`), and cleared automatically if `.rd5` files change on disk.

---

## Credits & License

- Built on top of [`jb381/brouter-rust`](https://github.com/jb381/brouter-rust) and inspired by Arndt Brenschede's [`abrensch/brouter`](https://github.com/abrensch/brouter).
- Licensed under the [MIT License](LICENSE).
