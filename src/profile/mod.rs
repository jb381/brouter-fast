//! Compiled bytecode and precomputed routing properties for a BRouter profile.

pub mod ir;
pub mod props;

pub use ir::BytecodeProgram;
pub use props::{CompiledFastProfile, EvalScratch};
