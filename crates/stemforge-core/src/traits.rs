use crate::{BeatGrid, CoreError, HarmonicAnalysis, SeparatedTrack, StemKind, StereoBuffer};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

// --- Boundary Trait 1: Pure-Rust Audio I/O (implemented in `stemforge-dsp`) ---

pub trait AudioDecoder: Send + Sync {
    fn decode_file(&self, path: &Path) -> Result<StereoBuffer, CoreError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExportFormat {
    Wav32Float,
    Wav24Pcm,
    Flac16,
}

pub trait AudioEncoder: Send + Sync {
    fn encode_file(
        &self,
        path: &Path,
        audio: &StereoBuffer,
        format: ExportFormat,
    ) -> Result<(), CoreError>;
}

// --- Boundary Trait 2: AI Stem Separation (implemented in `stemforge-ai`) ---

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionBackend {
    Cpu,
    /// Opt-in GPU accelerators (never default on HTDemucs due to DirectML bug & CoreML compile time).
    Cuda,
    CoreMl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemoryProfile {
    /// `arena = true` (~1.8 GiB peak, ~2.9 s/chunk on 6C CPU).
    Balanced,
    /// `arena = false` (~1.3 GiB peak, ~4.2 s/chunk; recommended on <= 8 GiB systems).
    LowRam,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SeparationStage {
    DownloadingModel,
    LoadingSession,
    InferringChunks,
    Finalizing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeparationProgress {
    pub completed_chunks: usize,
    pub total_chunks: usize,
    pub stage: SeparationStage,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelDownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
}

pub trait ModelStore: Send + Sync {
    fn model_path(&self) -> PathBuf;
    fn is_cached_and_valid(&self) -> Result<bool, CoreError>;
    fn ensure_available(
        &self,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(ModelDownloadProgress),
    ) -> Result<PathBuf, CoreError>;
}

pub trait StemSeparator: Send {
    /// Separates a 44.1 kHz stereo buffer into `[Drums, Bass, Other, Vocals]`.
    fn separate(
        &mut self,
        input_44k: &StereoBuffer,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(SeparationProgress),
    ) -> Result<[StereoBuffer; 4], CoreError>;
}

// --- Boundary Trait 3: Real-Time Lock-Free Mixer Control (implemented in `stemforge-dsp`) ---

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StemChannelState {
    /// Linear gain `0.0..=2.0` (smoothed per sample on RT thread).
    pub gain: f32,
    pub mute: bool,
    pub solo: bool,
}

impl Default for StemChannelState {
    fn default() -> Self {
        Self {
            gain: 1.0,
            mute: false,
            solo: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LoopRegion {
    pub enabled: bool,
    pub start_frame: usize,
    pub end_frame: usize,
}

#[derive(Debug, Clone)]
pub enum AudioCommand {
    LoadTrack(Arc<SeparatedTrack>),
    SetPlaying(bool),
    SeekFrame(usize),
    SetStemState {
        stem: StemKind,
        state: StemChannelState,
    },
    SetMasterGain(f32),
    /// Playback speed ratio clamped to `0.50..=1.50`.
    SetSpeed(f64),
    /// Pitch shift in semitones clamped to `-6.0..=+6.0`.
    SetPitchSemitones(f32),
    /// Default `false` (keeps drums un-transposed when changing song key).
    SetTransposeDrums(bool),
    /// Default `true` (preserves natural vocal formants when transposing).
    SetVocalFormantPreserve(bool),
    SetLoop(LoopRegion),
    SetBeatGrid(Arc<BeatGrid>),
    SetMetronome {
        enabled: bool,
        gain: f32,
    },
}

/// Heap-owning resources retired by the RT thread and returned over an `rtrb` SPSC queue
/// so `Drop` / deallocation ALWAYS executes off the audio callback thread.
#[derive(Debug)]
pub enum RetiredResource {
    Track(Arc<SeparatedTrack>),
    BeatGrid(Arc<BeatGrid>),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct AudioTelemetry {
    /// Monotonic track generation ID preventing stale playhead renders right after `LoadTrack`.
    pub track_id: u64,
    pub playhead_frame: usize,
    pub is_playing: bool,
    pub stem_peaks: [[f32; 2]; 4],
    pub master_peaks: [f32; 2],
    pub underrun_count: u64,
}

// --- Boundary Trait 4: Stem-Aware Beat & Chord Analysis (implemented in `stemforge-chords`) ---

pub trait ChordAnalyzer: Send + Sync {
    /// Analyzes separated stems directly (`drums` -> beat grid, `other` -> chroma, `bass` -> F0).
    /// Implementations use `stem.sample_rate()` dynamically (default pipeline is 44.1 kHz).
    fn analyze_stems(
        &self,
        stems: &[StereoBuffer; 4],
        cancel: &AtomicBool,
    ) -> Result<HarmonicAnalysis, CoreError>;
}
