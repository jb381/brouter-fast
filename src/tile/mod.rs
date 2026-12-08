//! Profile-independent decoded tiles, per-profile CSR overlays, and bounded tile store.

pub mod overlay;
pub mod raw;
pub mod store;

pub use overlay::{
    ADJ_FLAG_HAS_GEOM, ADJ_FLAG_REVERSE, ADJ_FLAG_TARGET_DEAD_END, ADJ_FLAG_TARGET_PASS_THROUGH,
    ADJ_FLAG_TARGET_PURE_DEG2, InternalAdjEntry, ProfileOverlay,
};
pub use raw::decode_raw_tile;
pub use store::{FastTileStore, TileLoadResult, alloc_profile_cache_id};
