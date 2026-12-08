//! `brouter-fast`: High-performance ground-up rewrite of the BRouter routing engine.
//!
//! Drop-in compatible with `brouter-core`'s `RoutingRequest`, `RouteOutput`, `OsmTrack`,
//! `CompiledProfile`, and `SegmentSource` while delivering >= 5x speedup via:
//! - Single-pass zero-alloc `.rd5` decoding with `u64` bit reservoir & flat 8-bit Huffman LUT
//! - Immutable profile-independent `RawTile`s and per-profile CSR `ProfileOverlay`s
//! - Flat bytecode `.brf` expression compilation & precomputed `DirWayProps`/`NodeEvalResult`
//! - Lock-free lazy edge geometry precomputation & straight-edge / flat fast paths
//! - Specialized `StdModel` & `KinematicModel` A* kernels with 4-ary packed `u64` heap
//!   and generation-stamped reusable scratch arenas
//! - Admissible A* Pass-2 acceleration and linear O(path_len) detail replay

pub mod engine;
pub mod index;
pub mod profile;
pub mod rd5;
pub mod replay;
pub mod search;
pub mod tile;
pub mod types;

pub use engine::FastRoutingEngine;
pub use index::{AltIndex, IndexFingerprint, MldIndex, RoutingIndex};
pub use profile::{CompiledFastProfile, EvalScratch};
pub use rd5::FastRd5Store;
pub use search::SearchScratch;
pub use tile::{FastTileStore, ProfileOverlay, alloc_profile_cache_id};
pub use types::{
    BiWayProps, DirWayProps, NodeEvalResult, RawTile, RouteTelemetry, SearchPolicy, TileKey,
};
