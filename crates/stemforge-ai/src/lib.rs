//! HTDemucs 4-stem ONNX inference engine, chunked overlap-add synthesis, and
//! first-run SHA-256 verified model store for StemForge.

pub mod manifest;
pub mod ola;
pub mod separator;
pub mod store;

pub use manifest::{HTDEMUCS_4S_FP16, ModelManifest};
pub use ola::{build_ola_window, compute_chunk_offsets, run_chunked_ola};
pub use separator::{OrtStemSeparator, SeparatorConfig};
pub use store::{
    HttpModelStore, default_model_cache_dir, detect_recommended_memory_profile, sha256_file,
};
