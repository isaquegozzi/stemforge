//! StemForge core domain types, frozen crate boundary traits, and deterministic
//! synthetic test signal fixtures.

pub mod audio;
pub mod chords;
pub mod error;
pub mod traits;

#[cfg(any(test, feature = "test-utils"))]
pub mod synth;

pub use audio::{SeparatedTrack, StemKind, StereoBuffer, WaveformPeaks};
pub use chords::{BeatGrid, ChordEvent, ChordQuality, HarmonicAnalysis, PitchClass};
pub use error::CoreError;
pub use traits::{
    AudioCommand, AudioDecoder, AudioEncoder, AudioTelemetry, ChordAnalyzer, ExecutionBackend,
    ExportFormat, LoopRegion, MemoryProfile, ModelDownloadProgress, ModelStore, RetiredResource,
    SeparationProgress, SeparationStage, StemChannelState, StemSeparator,
};
