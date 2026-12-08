# `brouter-fast`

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
- Optional offline `.bfidx` acceleration indexes (Coarse ALT landmarks + experimental 3-level MLD/CRP overlay with dynamic nogo bypass).

---

## How Fast Is It?

All results below were measured on a single Linux workstation against the **exact same 4 Central Europe `.rd5` files** (`E5_N45`, `E5_N50`, `E10_N45`, `E10_N50`, `727.4 MiB`, `93,400` populated 1/32° micro-tiles) and upstream `profiles2/` `.brf` profiles, using release builds (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`).

### 1. Head-to-Head vs Upstream Java BRouter 1.7.10 (HTTP Server, 4 Threads)

Measured via `bench_vs_java.py` comparing `brouter_fast_server` against `brouter-1.7.10-all.jar` (OpenJDK 21 JRE, `-Xmx512m`) over loopback HTTP:

| Metric | Java BRouter 1.7.10 | `brouter-fast` (Default, Zero-Preproc) | `brouter-fast` (Opt-in ALT+MLD Index) |
|---|---:|---:|---:|
| **Cold Start** (launch → first HTTP 200) | `1,064.5 ms` (`111.9 MiB`) | **`46.3 ms`** (`13.3 MiB`) — **23.0× faster** | `354.5 ms` (`176.0 MiB`) — **2.3× faster** |
| **Warm Latency (13 routes, geomean)** | `1.00×` (`30,521 ms` sum) | **16.18×** (`1,860 ms` sum; `4.88×–26.60×`) | **16.33×** (`2,343 ms` sum; `5.97×–29.97×`) |
| **Cold First-Hit (32 routes, geomean)** | `1.00×` | **9.49×** (up to **27.39×**) | **8.02×** (up to **25.27×**) |
| **Concurrent Throughput — 1 worker** | `2.3 req/s` | **`21.2 req/s`** (**9.40×**) | **`26.5 req/s`** (**11.72×**) |
| **Concurrent Throughput — 4 workers** | `6.7 req/s` | **`69.2 req/s`** (**10.33×**) | **`87.0 req/s`** (**12.75×**) |
| **Concurrent Throughput — 8 workers** | `5.7–6.3 req/s` (2 errs*) | **`70.4 req/s`** (**11.26×**, 0 errs) | **`87.0 req/s`** (**15.26×**, 0 errs) |
| **Warm / Post-Load RSS** | `183–190 / 335–407 MiB` | `659.7 / 763.9 MiB` | `1,276.5 / 1,381.1 MiB` |
| **Parity (32 real routes/profiles/features)** | Reference | 23 exact `0.0 m`, 2 lower cost, 5 `<= 0.41%`, 1 `+0.72%` (`profile_mtb`) | Same (23 exact, 2 lower, 5 `<= 0.41%`, 1 `+0.72%`) |

<sub>*In the 8-worker stress run of the second pass, Java returned 2 HTTP errors under saturation while `brouter-fast` returned 0 errors across all runs.</sub>

#### Selected Per-Route Warm HTTP Latencies vs Java BRouter 1.7.10 (Median)

| Route | Profile | Java 1.7.10 | `brouter-fast` Default | Speedup | `brouter-fast` ALT+MLD | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Frankfurt city (3 km) | `trekking` | `129.3 ms` | **`6.5 ms`** | **20.0×** | `6.8 ms` | 20.1× |
| Cologne city (3 km) | `fastbike` | `113.0 ms` | **`5.3 ms`** | **21.3×** | `5.7 ms` | 20.4× |
| Munich → Starnberg (25 km) | `fastbike` | `1,069.9 ms` | **`40.2 ms`** | **26.6×** | `71.2 ms` | 15.4× |
| Freiburg → Titisee (35 km) | `mtb` | `1,052.8 ms` | `98.4 ms` | 10.7× | **`74.0 ms`** | **19.7×** |
| Basel → Strasbourg (130 km) | `fastbike` | `1,759.7 ms` | **`99.3 ms`** | **17.7×** | `118.4 ms` | 14.8× |
| Munich → Innsbruck Alps (140 km) | `trekking` | `6,158.6 ms` | `356.8 ms` | 17.3× | **`312.8 ms`** | **20.0×** |
| Zurich → Interlaken (120 km) | `trekking` | `7,306.2 ms` | `280.8 ms` | 26.0× | **`235.0 ms`** | **30.0×** |
| Frankfurt → Cologne (180 km) | `fastbike` | `8,527.4 ms` | **`585.2 ms`** | **14.6×** | `1,145.1 ms` | 8.3× |
| Frankfurt → Nuremberg (220 km) | `car-vario` | `2,288.7 ms` | `98.1 ms` | 23.3× | **`80.0 ms`** | **29.7×** |

### 2. Head-to-Head vs `brouter-core` (In-Process Rust, `bench_suite --full --runs 3`)

| Suite / Mode | Warm Geomean vs `brouter-core` | Warm Range (15 Speed Routes) | Cold Uncached Geomean (vs Warm Core) | Total Warm Time (15 Speed Routes) | Cost Parity (15 Speed Routes) |
|---|---:|---:|---:|---:|---|
| **Default (Zero Preprocessing)**, 38-case suite | **13.54×** | `5.91×` – **`35.5×`** (`380 km` car) | **5.86×** | `2,267.1 ms` | **0 diffs** (`<= 0.41%`; full 38-case: 26 exact, 2 lower, 9 `<= 0.41%`, 1 `profile_mtb` `+0.72%`) |
| **Opt-in ALT+MLD Index**, 15 speed routes | **15.05×** | `5.95×` – **`46.2×`** (`380 km` car) | **7.20×** | `2,048.5 ms` | **0 diffs** (9 exact, 5 `<= 0.25%`, 1 lower cost) |

In the extended 38-case default suite, the single slowest relative case is `profile_car_nocost` (`3.9×` warm, since `KinematicNoCostModel` uses the legacy 2-pass path).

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
   - **Two-Stage Corridor Search (default, zero preprocessing)**: Short/regional legs (`< 25 km`) and alternatives run single-pass Bidirectional A\*. Long legs (`>= 25 km`) run a fast Stage-1 goal-directed Fast-Lane guide pass (with automatic unfiltered fallback) to extract a tight tile corridor + valid upper bound, followed by a preloaded, **lock-free 2-thread wave-synced parallel Stage-2** Bidirectional A\* refinement (automatically single-threaded under high server concurrency).
   - **Cold prefetching**: Parallel waypoint and corridor tile prefetching (`prefetch_coords_parallel`, `prefetch_corridor_parallel`).
5. **Linear Detail Replay (`src/replay.rs`)**
   - Replays the winning path in `O(path length)` directly over the already-attached `QueryGraph` to generate exact transfer points, `MessageData`, kinematic time/energy, and voice-hint off-track branches — completely eliminating Java BRouter's graph wipes and tile re-decoding.
6. **Optional Precomputed `.bfidx` Indexes (`src/index/`)**
   - **Coarse ALT (`alt.rs`)**: 1/16° directed 16-landmark lower bounds (`~3 MiB/profile`, built in ~5–6 s on 6 cores), mathematically certified admissible for eligible `StdModel` profiles and gated per leg so Euclidean-tight legs incur zero overhead.
   - **Experimental 3-Level MLD/CRP (`mld.rs`)**: Adaptive tile-portal overlay (`~26–38 MiB/profile`, built in ~11–18 s on 6 cores) with dynamic nogo dirty-cell bypass and distance-adaptive near-optimal slack corridor unpacking.

---

## Trade-Offs & Limitations (Honest Caveats)

- **Sandboxed proof of concept**: Tested on 4 Central Europe `.rd5` tiles (`727 MiB`) on a single machine. Not yet hardened for internet-facing multi-tenant deployment (minimal stdlib TCP HTTP server without TLS, auth, or rate limiting).
- **Higher warm memory footprint**: Caching decoded raw tiles + compiled per-profile CSR overlays trades RAM for speed (`~660 MiB` warm RSS vs Java's `~183 MiB` in the 32-route mixed-profile HTTP suite; `~1.28 GiB` when loading multiple MLD `.bfidx` files simultaneously). Idle RSS is much lower than Java (`13.3 MiB` vs `111.9 MiB`).
- **Heuristic parity edge cases**: `SearchPolicy::Fast` targets `<= 0.5%` route-cost parity with `brouter-core`/Java. Across the 38-case suite, 37 cases pass (26 exact, 2 strictly better cost), with one known `+0.72%` difference on `profile_mtb` (`7.5 m` median geometry). Use `SearchPolicy::ExactCompat` (`--exact-compat` on the server) when strict legacy queue equivalence is required.
- **Opt-in MLD trade-offs**: While MLD boosts cold speed (`7.20×` vs `5.86×` default), long car routes (up to `46.2×` vs `brouter-core`), and mixed HTTP throughput (`87 req/s`), it requires per-profile offline builds (schema v2, invalidated on segment/profile changes), uses more RAM, and can occasionally run slower than the default two-stage engine on wide corridors (e.g., `frankfurt_cologne` over HTTP). The default zero-preprocessing engine is recommended for general use.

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

# Drop-in HTTP server compatible with BRouter's /brouter endpoint
cargo run --release --bin brouter_fast_server -- serve \
  --segments segments-full \
  --profiles fixtures/profiles2 \
  --bind 127.0.0.1:17777 \
  --threads 4

# Query it
curl "http://127.0.0.1:17777/brouter?lonlats=8.6821,50.1109|8.6512,50.1155&profile=trekking&format=geojson"
```

### 4. Run the Benchmark Suite Against `brouter-core`

```bash
# Full 38-case cold + warm + parity suite vs brouter-core
cargo run --release --bin bench_suite -- --full --runs 3

# Fast warm-only iteration pass
cargo run --release --bin bench_suite -- --runs 3 --skip-core --skip-cold
```

### 5. Optional Precomputed Indexes (`.bfidx`, Schema v2)

Build ALT indexes (default) or experimental ALT+MLD indexes (`--mld true`) from the exact segments and profiles the server uses:

```bash
# Coarse ALT only (~3 MiB/profile, ~5-6 s build)
cargo run --release --bin brouter_fast_index -- \
  --segments segments-full --profiles-dir fixtures/profiles2 \
  --profiles trekking,fastbike,car-vario,mtb --out-dir indexes

# ALT + experimental 3-level MLD (~26-38 MiB/profile, ~17-24 s build on 6 workers)
cargo run --release --bin brouter_fast_index -- \
  --segments segments-full --profiles-dir fixtures/profiles2 \
  --profiles trekking,fastbike,car-vario,mtb --out-dir indexes \
  --alt true --mld true --workers 6
```

Pass `--index-dir indexes` (or set `BROUTER_FAST_INDEX_DIR=indexes`) to `brouter_fast_server serve` or `bench_suite`. Indexes are automatically validated via CRC32 and segment/profile fingerprints; modified or custom profiles fall back seamlessly to the unindexed engine.

---

## Credits & License

- Built on top of [`jb381/brouter-rust`](https://github.com/jb381/brouter-rust) and inspired by Arndt Brenschede's [`abrensch/brouter`](https://github.com/abrensch/brouter).
- Licensed under the [MIT License](LICENSE).
