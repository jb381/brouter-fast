# `brouter-fast`

[![CI](https://github.com/jb381/brouter-fast/actions/workflows/ci.yml/badge.svg)](https://github.com/jb381/brouter-fast/actions/workflows/ci.yml)

> **Status: Experimental Proof of Concept**
>
> `brouter-fast` is an experimental, ground-up Rust rewrite of the [BRouter](https://github.com/abrensch/brouter) routing engine built to explore how fast BRouter-compatible routing can run when redesigned around data-oriented layouts, bytecode profile evaluation, bidirectional corridor search, and zero-copy `mmap` multilevel overlays.
>
> All benchmark numbers below were measured in a **local, sandboxed test environment** (single Linux workstation, 4 Central Europe `.rd5` tiles covering `727 MiB` of Germany/Switzerland/Austria/Alsace, loopback HTTP, no public traffic or long-term production deployment). While it is significantly faster than both upstream Java BRouter 1.7.10 and [`brouter-rust`](https://github.com/jb381/brouter-rust)'s `brouter-core` in these benchmarks—and verified on a 1,446-route held-out differential corpus plus a 10,000-route concurrent soak test—it is **not yet a battle-tested production replacement** for upstream BRouter.

---

## What It Is

`brouter-fast` is a drop-in compatible routing engine targeting [`brouter-core`](https://github.com/jb381/brouter-rust)'s types (`RoutingRequest`, `RouteOutput`, `OsmTrack`, `CompiledProfile`, `SegmentSource`) and official `brouter.de` 5°×5° `.rd5` segment files + `.brf` profiles.

It supports:
- `StdModel` (cycling/hiking profiles with elevation hysteresis, turn/crossing/node costs, and classifier `initialcost`) and `KinematicModel` / `KinematicNoCostModel` (cars/velomobiles with speed/energy physics).
- Turn restrictions, circular/polyline/polygon no-go zones (hard and weighted soft penalties), alternative routes (`0..=3`), multi-via & direct beeline legs, voice hints, roundtrips, `GetElev`/`GetInfo`, `point_info`, and GPX / GeoJSON / KML / CSV output.
- Zero route-answer caching — every speedup applies to arbitrary unseen origin/destination pairs.
- `SearchPolicy::ExactCompat` fallback mode for legacy 2-pass exact queue compatibility.
- Optional offline `.bfidx` (`BFIDX002`) zero-copy `mmap` acceleration indexes (Coarse ALT landmarks + 3-level MLD/CRP overlay with C⁰ Lipschitz bilinear road-network potentials, dynamic nogo dirty-cell bypass, and a self-healing discrepancy guard).
- Multi-threaded HTTP/1.1 server (`brouter_fast_server`) with keep-alive connections, bounded request/body/timeout limits, `POST /brouter/profile` & `/brouter/profile/{id}` custom profile uploads, `GET /health`, configurable cache/index budgets, and automatic `.rd5` hot-reload.

---

## How Fast Is It?

All results below were measured on a single Linux workstation against the **exact same 4 Central Europe `.rd5` files** (`E5_N45`, `E5_N50`, `E10_N45`, `E10_N50`, `727.4 MiB`, `93,400` populated 1/32° micro-tiles) and upstream `profiles2/` `.brf` profiles, using release builds (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`).

### 1. Head-to-Head vs Upstream Java BRouter 1.7.10 (HTTP Server, 6 Threads)

Measured via `bench_vs_java.py` comparing `brouter_fast_server` against `brouter-1.7.10-all.jar` (OpenJDK 21 JRE, `-Xmx512m`) over loopback HTTP:

| Metric | Java BRouter 1.7.10 | `brouter-fast` (Default, Zero-Preproc) | `brouter-fast` (Opt-in `BFIDX002` ALT+MLD) |
|---|---:|---:|---:|
| **Cold Start** (launch → first HTTP 200) | `912.0–1,056.2 ms` (`109–110 MiB`) | **`45.6 ms`** (`13.5 MiB`) — **23.2× faster** | **`42.3 ms`** (`13.6 MiB`) — **21.6× faster** |
| **Warm Latency (13 routes, geomean)** | `1.00×` (`29,440–29,793 ms` sum) | **14.27×** (`2,540 ms` sum; `7.37×–28.66×`) | **19.67×** (`1,376 ms` sum; `7.52×–34.49×`) |
| **Cold First-Hit (32 routes, geomean)** | `1.00×` | **8.06×** (up to **29.94×**) | **11.01×** (up to **29.90×**) |
| **Concurrent Throughput — 1 worker** | `2.3 req/s` | **`22.2 req/s`** (**9.59×**) | **`29.0 req/s`** (**12.60×**) |
| **Concurrent Throughput — 4 workers** | `6.9–7.0 req/s` | **`70.3 req/s`** (**10.10×**) | **`87.0 req/s`** (**12.54×**) |
| **Concurrent Throughput — 8 workers** | `7.2–7.3 req/s` | **`91.8 req/s`** (**12.50×**, 0 errs) | **`116.1 req/s`** (**16.07×**, 0 errs) |
| **Idle / Warm / Post-Load RSS** | `109–110 / 202–249 / 458–494 MiB` | `13.5 / 913.1 / 1,027.5 MiB` | `13.6 / 1,033.8 / 1,150.9 MiB` |
| **Cost Parity (32 real routes/profiles/features)** | Reference | 23 exact `0.0 m`, 2 lower cost, 2 > 0.5% (max **`+1.39%`**) | **0 cases > 0.5%** (23 exact `0.0 m`, 2 lower cost, max **`+0.47%`**) |

#### Selected Per-Route Warm HTTP Latencies vs Java BRouter 1.7.10 (Median)

| Route | Profile | Java 1.7.10 | `brouter-fast` Default | Speedup | `brouter-fast` ALT+MLD | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Frankfurt city (3 km) | `trekking` | `125.8 ms` | `6.7 ms` | 19.2× | **`6.3 ms`** | **19.9×** |
| Cologne city (3 km) | `fastbike` | `111.8 ms` | **`5.3 ms`** | **21.2×** | `5.4 ms` | 20.8× |
| Munich → Starnberg (25 km) | `fastbike` | `756.4 ms` | `42.1 ms` | 17.9× | **`41.3 ms`** | **18.3×** |
| Zurich → Winterthur (25 km) | `trekking` | `885.5 ms` | **`117.3 ms`** | **7.4×** | `117.7 ms` | 7.5× |
| Frankfurt → Wiesbaden (35 km) | `trekking` | `841.0 ms` | `69.4 ms` | 12.1× | **`43.8 ms`** | **19.2×** |
| Freiburg → Titisee (35 km) | `mtb` | `1,045.9 ms` | `97.7 ms` | 10.6× | **`38.8 ms`** | **27.0×** |
| Basel → Strasbourg (130 km) | `fastbike` | `1,755.5 ms` | `95.7 ms` | 18.2× | **`85.0 ms`** | **20.7×** |
| Zurich → Interlaken (120 km) | `trekking` | `7,006.2 ms` | `574.5 ms` | 12.0× | **`207.3 ms`** | **33.8×** |
| Munich → Innsbruck Alps (140 km) | `trekking` | `6,117.0 ms` | `547.5 ms` | 11.1× | **`319.4 ms`** | **19.2×** |
| Frankfurt → Cologne (180 km) | `fastbike` | `8,608.7 ms` | `885.5 ms` | 9.5× | **`427.2 ms`** | **20.2×** |
| Frankfurt → Nuremberg (220 km) | `car-vario` | `2,270.6 ms` | `80.2 ms` | 28.7× | **`65.8 ms`** | **34.5×** |

### 2. Head-to-Head vs `brouter-core` (In-Process Rust, `bench_suite --full --runs 3`)

| Suite / Mode | Warm Geomean vs `brouter-core` | Warm Range (15 Speed Routes) | Cold Uncached Geomean (vs Warm Core) | Total Warm Time (15 Speed Routes) | Cost Parity (All 38 Cases) |
|---|---:|---:|---:|---:|---|
| **Default (Zero Preprocessing)**, 38-case suite | **11.47×** | `5.81×` – **`26.49×`** (`380 km` car) | **5.11×** | `3,454.6 ms` | 36/38 `<= 0.5%`, 2 diffs (`+0.59%`, `+1.39%`) |
| **Opt-in `BFIDX002` ALT+MLD**, 38-case suite | **16.20×** | `5.92×` – **`52.35×`** (`380 km` car) | **6.42×** | `1,906.1 ms` | **0 diffs across all 38 cases** (max `+0.47%`) |

### 3. Held-Out Differential Corpus (1,446 Unseen Routes) & 10,000-Route Concurrent Soak (`bench_heldout`)

To avoid overfitting to a small fixed benchmark set, `bench_heldout` samples **1,446 unseen routes** spatially across all 93,400 populated micro-tiles (`450` short 2–10 km, `450` regional 10–40 km, `400` long 40–150 km, `146` ultra 150–360 km) across **8 profiles** (`trekking`, `fastbike`, `mtb`, `gravel`, `car-vario`, `car-vario-nocost`, `hiking-mountain`, `vm-forum-velomobil-schnell`) plus randomized hard/soft/polygon nogos, 3-point via legs, `alt1`, and voice hints, and checks every route against `brouter-core` ground truth:

| Evaluation (`bench_heldout`, 6 threads) | Routes | Profiles | Total Wall-Clock vs `brouter-core` | Geomean (Ultra 150–360 km) | `<= 0.5%` Parity | Exact / Better (`<= 0%`) | `FAIL` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Default (Zero-Preproc)** | `1,446` | All 8 | **7.1×** (`528.9 s` vs `3,736.0 s`) | `7.53×` (**`12.02×`** ultra) | **`93.3%`** (`mtb 100%`, `velomobil 96.1%`, `car-nocost 98.5%`, `gravel 96.6%`, `poly_nogo 100%`, `hard_nogo 98.2%`) | `76.8%` (`1,110/1,446`) | **`0`** |
| **Opt-in `BFIDX002` ALT+MLD** | `780` | 4 indexed (`trekking`, `fastbike`, `car-vario`, `mtb`) | **26.8×** (`86.1 s` vs `2,306.3 s`) | `11.82×` (**`30.97×`** ultra; min `2.10×`) | **`82.7%`** (`mtb 93.1%`, `car-vario 88.2%`) | `65.1%` (`508/780`) | **`0`** |

- **Default zero-preproc trade-off**: Replacing road-dropping `FastLane` with unfiltered balanced Stage 1 (`stop_ratio_permille = 970` + compile-time probed `typical_road_cf()`) traded a small amount of latency on the 15 fixed routes (`14.27×` vs `16.58×` vs Java) in exchange for slashing held-out failures across 1,446 unseen routes from `21 FAILs` / `275 !DIFFs` (`maxΔ = +515%`) down to **`0 FAILs` / `97 !DIFFs` (`93.3%` within `<= 0.5%`)**.
- **10,000-Route Concurrent Soak & Invariant Stress Test** (`--soak 10000 --threads 6 --raw-cache-mb 64 --overlay-cache-mb 128`):
  - **`10,000` random routes in `872.4 s` (`11.5 req/s`)** — `9,860 ok`, `140` expected unroutable water/island errors, **`0` panics, `0` invariant violations** (cost/distance/timestamp monotonicity, endpoint snapping, track integrity).
  - **Memory stability**: `RSS@25% = 5,121 MiB → RSS@100% = 3,993 MiB` (zero leak across 10,000 queries; shared tile caches strictly bounded at `64.0 MiB` raw / `128.0 MiB` overlay).

---

## Why Is It Faster?

Upstream BRouter (and direct ports like `brouter-core`) spend the bulk of route time in three places: bit-level `.rd5` decoding, AST-interpreted `.brf` tag evaluation per edge, and pointer-heavy unidirectional 2-pass A\* with full graph wipes between passes. `brouter-fast` attacks every stage of the pipeline:

1. **Zero-Allocation LUT `.rd5` Decoder (`src/rd5/`, `src/tile/raw.rs`)**
   - Single-pass profile-independent tile decoding using a 64-bit bit reservoir (`BitReader64`), a 12-bit varbit lookup table, branchless `decode_bounded`, a flat 8-bit primary Huffman LUT (`FlatHuffmanDecoder`), `crc32fast`, and degree-index header caching (`FastRd5Store`).
2. **Bytecode `.brf` Profile VM (`src/profile/`)**
   - Compiles `.brf` expression ASTs into a flat bytecode VM (`BytecodeProgram`) with inline 1-/2-value lookups, short-circuit jumps, cross-tile filtered tag caches (`way_cache` / `node_cache`), precomputed elevation divisors/cutoffs (`DirWayProps`), interval-arithmetic minimum cost-factor certification, and compile-time `typical_road_cf()` probing.
3. **Immutable Per-`(Tile, Profile)` CSR Overlays (`src/tile/`, `src/search/graph.rs`)**
   - Compiles each tile once per profile into a compact 16-byte CSR adjacency array (`InternalAdjEntry`) with L1-resident deduplicated `unique_way_props`, inline straight-edge meter distances (`fast_dist_m: u8`), 2-core dead-end & degree-2 pass-through topology flags, cached bit-exact `meter_scales`, and bitset boundary flags (`node_has_ext`).
   - Interior nodes (~98% of the graph) are never copied into per-query data structures; only ~2% external boundary links are woven lazily into `QueryGraph`.
4. **Cache-Friendly Kernels & Two-Stage Corridor Bidirectional A\* (`src/search/`)**
   - **Data layout**: Branchless 4-ary packed `u64` min-heap (`FourAryHeap`), exact 64-byte `Copy` `StdLabel` / `KinLabel` states, compact 4-byte hot/cold dominance & stale-pop arrays (avoiding 64-byte cache misses on dominated/stale pops), L2-resident 1-bit closed bitsets with O(touched) dirty resets, and reusable scratch arenas with post-query capacity trimming.
   - **Graph pruning & exactness**: Zero-`raw.links`-touch fast path on straight internal edges, 2-core dead-end tree pruning (deferred during island checks), ghost-free degree-2 chain fast-forwarding, immediate opposite-frontier meeting detection on open & closed holders, and bounded island-blacklisting recovery.
   - **Two-Stage Corridor Search (default, zero preprocessing)**: Short/regional legs (`< 25 km`) and alternatives run single-pass Bidirectional A\* (including `KinematicNoCostModel`). Long legs (`>= 25 km`) run an unfiltered balanced Stage-1 guide pass (`stop_ratio_permille = 970`, zero road dropping) to extract a tight tile corridor + valid upper bound, followed by a preloaded, **lock-free 2-thread wave-synced parallel Stage-2** Bidirectional A\* refinement (automatically single-threaded under high server concurrency).
   - **Cold prefetching**: Parallel waypoint and corridor tile prefetching (`prefetch_coords_parallel`, `prefetch_corridor_parallel`).
5. **Linear Detail Replay (`src/replay.rs`)**
   - Replays the winning path in `O(path length)` directly over the already-attached `QueryGraph` to generate exact transfer points, `MessageData`, kinematic time/energy, and voice-hint off-track branches — completely eliminating Java BRouter's graph wipes and tile re-decoding.
6. **Optional Zero-Copy `mmap` `.bfidx` Indexes (`BFIDX002`, `src/index/`)**
   - **Coarse ALT (`alt.rs`)**: 1/16° directed 16-landmark lower bounds (`~3 MiB/profile`, built in ~5–6 s on 6 cores), mathematically certified admissible for eligible `StdModel` profiles and gated per leg so Euclidean-tight legs incur zero overhead.
   - **3-Level MLD/CRP (`mld.rs`)**: Adaptive tile-portal overlay (`~13–19 s` build on 6 cores) with dynamic nogo dirty-cell bypass, conservative kinematic physics matching `kernel_kin.rs`, bidirectional cross-tile `initialcost` handling, **C⁰ Lipschitz-clamped bilinear 1/32° road-network tile potentials** for Stage-2 A\* ordering, and a **self-healing discrepancy guard** that recovers via bounded fallback whenever real Stage-2 cost diverges > 16% from the scalar MLD bound.
   - **Zero-copy `BFIDX002` (`mmap`)**: Pre-built forward & backward base CSR, cell portals, and `u16`-target shortcut matrices are stored as aligned flat little-endian slices and mapped read-only via `memmap2` (`U32Slice`/`U16Slice`), eliminating heap decoding at startup and letting the OS demand-page only touched pages (`+30%` faster cold first-hit vs Java and `-192 MiB` lower warm RSS vs `BFIDX001`).

---

## Trade-Offs & Limitations (Honest Caveats)

- **Sandboxed proof of concept**: Tested on 4 Central Europe `.rd5` tiles (`727 MiB`) on a single Linux machine. While the HTTP server supports HTTP/1.1 keep-alive, timeouts, request/body size limits, `/health`, custom profile uploads, and `.rd5` hot-reload, it is still a minimal stdlib TCP server without TLS, authentication, or per-IP rate limiting — place it behind a reverse proxy if exposing beyond localhost.
- **Higher warm memory footprint**: Caching decoded raw tiles (default `96 MiB`) + compiled per-profile CSR overlays (default `256 MiB`) trades RAM for speed (`~913 MiB` warm RSS in the 6-thread mixed-profile HTTP suite; `~1,034 MiB` with 4 demand-paged `BFIDX002` indexes). Idle RSS is much lower than Java (`13.5 MiB` vs `109–110 MiB`), and cache budgets are tunable via `--raw-cache-mb`, `--overlay-cache-mb`, and `--max-indexes`.
- **Heuristic parity**: `SearchPolicy::Fast` achieves **93.3% `<= 0.5%` parity with 0 failures across 1,446 unseen routes** (Default) and **0 diffs across all 38 `bench_suite` cases & 32 Java HTTP routes** (MLD). On unseen ultra-long routes (`150–360 km`), MLD's bounded corridor trades a higher diff rate (`82.7%` within `<= 0.5%` across 780 unseen routes) for **`26.8×` total speedup (`31×` geomean on ultra routes)**. Use `SearchPolicy::ExactCompat` (`--exact-compat` on the server) when strict legacy queue equivalence is required.
- **Opt-in `BFIDX002` disk footprint**: Storing uncompressed flat forward + backward CSR & shortcut matrices for zero-copy `mmap` increases on-disk `.bfidx` size from ~35 MiB (`BFIDX001`) to ~111 MiB per profile (~15% of the `727 MiB` `.rd5` map files) in exchange for instant `mmap` loading, `+30%` faster cold first-hit, and `-192 MiB` lower warm RSS. Legacy `BFIDX001` files remain readable.

---

## Quick Start

Requires **Rust 1.89+** (Edition 2024). Dependencies on `brouter-util`, `brouter-codec`, `brouter-expressions`, `brouter-mapaccess`, and `brouter-core` are fetched automatically from [`jb381/brouter-rust`](https://github.com/jb381/brouter-rust).

### 1. Run Tests & Clippy (Works Standalone Out of the Box)

Upstream `profiles2/` profiles and `lookups.dat` are bundled in `fixtures/profiles2/`, so all unit tests, bytecode VM parity tests, `BFIDX002` mmap roundtrip tests, and synthetic adversarial tests run immediately without downloading map data:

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
  --threads 6 \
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

### 4. Run Benchmarks, Held-Out Differential Corpus, and Soak Tests

```bash
# Full 38-case cold + warm + parity suite vs brouter-core
cargo run --release --bin bench_suite -- --full --runs 3

# Build a reusable 1,500-route held-out brouter-core ground-truth corpus
cargo run --release --bin bench_heldout -- \
  --segments segments-full --build-corpus /tmp/corpus_1500.json --threads 6

# Evaluate brouter-fast (Default or with --index-dir indexes) on the held-out corpus
cargo run --release --bin bench_heldout -- \
  --segments segments-full --corpus /tmp/corpus_1500.json --threads 6

# Run a 10,000-route concurrent soak & invariant stress test
cargo run --release --bin bench_heldout -- \
  --segments segments-full --soak 10000 --threads 6 --raw-cache-mb 64 --overlay-cache-mb 128
```

### 5. Optional Precomputed Indexes (`.bfidx`, `BFIDX002` Zero-Copy `mmap`)

Build ALT indexes (default) or ALT+MLD indexes (`--mld true`) from the exact segments and profiles the server uses:

```bash
# Coarse ALT only (~3 MiB/profile, ~5-6 s build)
cargo run --release --bin brouter_fast_index -- \
  --segments segments-full --profiles-dir fixtures/profiles2 \
  --profiles trekking,fastbike,car-vario,mtb --out-dir indexes

# ALT + 3-level MLD (~111 MiB/profile zero-copy mmap, ~19-25 s build on 6 workers)
cargo run --release --bin brouter_fast_index -- \
  --segments segments-full --profiles-dir fixtures/profiles2 \
  --profiles trekking,fastbike,car-vario,mtb --out-dir indexes \
  --alt true --mld true --workers 6
```

Pass `--index-dir indexes` (or set `BROUTER_FAST_INDEX_DIR=indexes`) to `brouter_fast_server serve`, `bench_suite`, or `bench_heldout`. Indexes are loaded lazily on long non-alternative legs (`>= 25 km`), validated via metadata CRC32 + section-bounds checks + segment/profile fingerprints, evicted via LRU (`--max-indexes`), and cleared automatically if `.rd5` files change on disk.

---

## Credits & License

- Built on top of [`jb381/brouter-rust`](https://github.com/jb381/brouter-rust) and inspired by Arndt Brenschede's [`abrensch/brouter`](https://github.com/abrensch/brouter).
- Licensed under the [MIT License](LICENSE).
