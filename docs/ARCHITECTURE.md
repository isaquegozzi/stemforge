# StemForge — Architecture & v0.1 Engineering Specification

> **Status:** Approved & Frozen (M0 verified; **UI Stack Locked: Option A — Tauri 2 + React/Tailwind + HTML5 `<canvas>`**)  
> **Repository:** `https://github.com/isaquegozzi/stemforge`  
> **License:** MIT (application code & vendored DSP headers; ONNX weights downloaded on first run under upstream research terms)

---

## 1. Mission & Non-Negotiable Engineering Principles

**StemForge** is an open-source, 100% local, free, cross-platform (Linux, Windows, macOS) desktop workstation for musicians that replaces Moises.ai + Chordify:

1. **Zero Friction for Musicians:** Zero Python, zero `ffmpeg`, zero system runtime installations. Pure-Rust audio decoding (`symphonia`), embedded ONNX Runtime (`ort`), automatic 1st-run model download with SHA-256 verification and visual progress, and safe CPU default with opt-in GPU acceleration.
2. **Real-Time Audio Safety (Zero Glitches):** The `cpal` audio callback thread **never** performs heap allocation, heap deallocation, blocking locks (`Mutex`/`RwLock`), file/network I/O, panics (`unwrap`/`expect`), or ONNX calls. All cross-thread communication uses wait-free SPSC ring buffers (`rtrb`) and lock-free atomics. Proven mechanically in CI via a custom Rust `#[global_allocator]` (`RtCountingAllocator`) **and** a test-feature C++ `operator new`/`delete` hook (`audit-cpp-allocs`) covering `stemforge-stretch`.
3. **Technical Differentiator — "Stem-Aware" Chord & Beat Analysis:** Beat tracking runs on the isolated **`drums`** stem; harmonic chromagram runs on the isolated **`other`** stem (free of drum transients and vocal vibrato); bass fundamental (`F0`) estimation runs on the isolated **`bass`** stem to accurately resolve inverted/slash chords (`C/E`, `G/B`, `D/F#`). Transposition updates instantaneously with pitch-shift, layered with fast manual musician overrides.
4. **Spec-First & Deterministic TDD:** All crate boundary traits are frozen here before M1 begins. Every DSP, OLA, resampler, beat, and chord algorithm is verified with deterministic synthetic signals (sine waves, polyphonic triads, slash-bass progressions, click tracks) — **zero proprietary or copyrighted audio files in Git**.
5. **Strict Repository Hygiene:** Never commit agent logs, `HANDOFF*.md`, user-specific absolute paths, copyrighted audio, or binary `.onnx` weights.

---

## 2. M0 Risk Spike — Verified Empirical Results & Resolved Risks

Before locking this architecture, the M0 risk spike (`crates/stemforge-stretch` + `spikes/m0-pipeline`) was built and executed end-to-end on real hardware (**AMD Ryzen 5 5600G, 6C/12T, 15 GiB RAM, Linux x86_64, `rustc 1.100.1`**) using the live **157.94 MiB** HTDemucs 4-stems ONNX model (`StemSplitio/htdemucs-onnx/htdemucs_fp16weights.onnx`).

### 2.1 Measured End-to-End Benchmarks (`--release`)

| Stage | Implementation | Measured Result (12.0s 48 kHz 4-part FLAC → 44.1 kHz) |
|---|---|---|
| **Audio Decode (zero ffmpeg)** | `symphonia 0.6.1` | **13.4 ms** (WAV + FLAC sample-verified round-trip; MP3/AAC/OGG/ALAC enabled) |
| **Resampling (`48 → 44.1 kHz`)** | `rubato 5.1.0` (`Fft<f32>`) | **9.7 ms**, pitch drift `< 2 cents` on both L/R |
| **1st-Run Model Download** | `ureq 3.6.0` + `sha2 0.11.3` | **157.94 MiB** downloaded + SHA-256 verified (`11.37 s`; `0.09 s` cached) |
| **ONNX Graph Contract** | `ort =2.0.0-rc.15` (ORT v1.31) | In: `mix: f32[1, 2, 343980]` → Out: `stems: f32[1, 4, 2, 343980]` (`drums, bass, other, vocals`) |
| **HTDemucs Inference (CPU Balanced)** | 6 physical cores, `opt=3`, `arena=true`, **`ConstantFolding` OFF** | **2.89–2.90 s / 7.8s chunk** (**RTF 0.484x**, ~90 s for a 3-min song on CPU only), Peak RSS **1,823 MiB** *(1-chunk run: 1,018 MiB)* |
| **HTDemucs Inference (CPU Low-RAM)** | 6 physical cores, `opt=3`, `arena=false`, **`ConstantFolding` OFF** | **4.19–4.22 s / 7.8s chunk** (RTF 0.702x), Peak RSS **1,327 MiB** (740 MiB steady) |
| **Stem-Sum Reconstruction** | Quarter-segment linear OLA | **29.50 dB SNR** (identity OLA unit test `< 1e-6` per-stem max error across 1-chunk & 3-chunk tracks) |
| **4-Stem RT Stretch + Pitch + Formants** | `stemforge-stretch` (Signalsmith Stretch v1.3.2 MIT) | **avg 679.7 µs / max 1,127.2 µs** per 512-frame block vs 11,610 µs budget (**5.85% of 1 core**), **0 Rust & 0 C++ heap allocs**, `< 8–10 cents` pitch error (+>20 dB residual suppression), `< 25 ms` burst timing error across `0.5x..1.5x`, verified vocal formant preservation |
| **Self-Contained Binary (`ldd`)** | Static `onnxruntime` + static C++ stretch | **39 MiB** CLI binary; dynamic deps limited to `libc`, `libm`, `libgcc_s`, `libstdc++` |

### 2.2 Critical Risks Caught & Mitigated During Phase 0

| # | Risk Discovered in Phase 0 | Root Cause | Architectural Mitigation Frozen for M1+ |
|---|---|---|---|
| **R1** | **8.0 GiB RAM OOM bomb during ONNX session load** (measured live: `8,003 MiB VmHWM` with naive ORT defaults!) | ORT's `ConstantFolding` pass materializes huge FP16→FP32 expanded tensors inside `htdemucs_fp16weights.onnx` at `commit_from_file()` (~6.2 GiB alone!). | Disable `ConstantFolding` (`optimization.disable_specified_optimizers = "ConstantFolding"`), use physical core count, and provide `MemoryProfile::Balanced` (~1.8 GiB peak, 2.9 s/chunk) + `MemoryProfile::LowRam` (~1.3 GiB peak, auto-selected on `<= 8 GiB` RAM machines). Drop session when idle. |
| **R2** | **DirectML EP broken on HTDemucs** (`StemSplit/demucs-onnx#2`: 31 GB VRAM spike + corrupted stems) & **CoreML 5+ min cold compile** on Apple Silicon. | Upstream EP kernel/graph incompatibilities with HTDemucs ops. | Default **all 3 OSes to CPU EP** (already >2x faster than real-time per chunk on mid-range CPU!). Keep `ExecutionBackend` enum for **opt-in** CUDA (Linux/Windows) and cached CoreML (macOS) with explicit UI progress/warning. |
| **R3** | **RFC 9639 FLAC interop bug** discovered live in M0: `flacenc 0.5.1` output failed `symphonia 0.6.1` probe! | `flacenc::Stream::add_frame` shrinks `STREAMINFO.min_block_size` on trailing short frames, violating RFC 9639 §8.2 for fixed-blocksize streams. | Immediately call `stream.stream_info_mut().set_block_sizes(block_size, block_size)` after fixed-block encoding. Covered permanently by `m0-pipeline` / `stemforge-dsp` round-trip tests. |
| **R4** | **RubberBand GPL-2.0 license conflict**, `signalsmith-stretch 0.1.3` `libclang` CI burden & `setFormantBase` bug, plus Signalsmith's normalized-frequency `setFormantBase` API (`hz / sample_rate`). | Upstream crate uses `bindgen` and mis-wired `setFormantBase`; Signalsmith itself expects normalized frequency ratio `0..0.5` rather than Hz. | Built dedicated MIT crate `crates/stemforge-stretch` vendoring header-only Signalsmith Stretch + `signalsmith-linear` compiled via `cc` only (zero `libclang`, `splitComputation = true`, macOS Accelerate, explicit `set_formant_base_hz(hz, sr)` / `set_formant_base_ratio`, hardened FFI bounds, and Rust + C++ zero-alloc proofs). |
| **R5** | **HTDemucs pretrained weight licensing:** Meta code is MIT, but pretrained weights are research/non-commercial (MUSDB18-HQ). | Upstream `facebookresearch/demucs` `#327`/`#384` clarification. | Never embed or commit weights. Download on first run from HuggingFace with SHA-256 verification and transparent attribution notice; keep `ModelManifest` / `StemSeparator` swappable for alternative open weights. |
| **R6** | **Prebuilt `ort` x86-64 AVX2 baseline & missing Intel Mac archive** in `pykeio/ort` `dist.tsv`. | `download-binaries` targets `x86-64-v3` and `aarch64-apple-darwin` (Apple Silicon). | Acceptable for v0.1 (document AVX2 + Apple Silicon requirements); CI release matrix can optionally switch to `load-dynamic` + official Microsoft ORT binaries if legacy Intel Mac / pre-2013 CPU support is requested. |

---

## 3. System Architecture & Threading Model

```mermaid
flowchart LR
    subgraph UI["UI Thread (Tauri WebView / Frontend or egui)"]
        Controls["Mixer Faders / Solo / Mute<br/>Pitch / Speed / A-B Loop / Chords"]
        Canvas["60fps Canvas<br/>Waveforms + Chord Lane + Playhead"]
    end

    subgraph Workers["Background Worker Threads (Heap + I/O Allowed)"]
        DecodeWorker["Decode & Resample Worker<br/>(symphonia + rubato)"]
        AiWorker["ONNX Separation Worker<br/>(ort HTDemucs 4-stems)"]
        ChordWorker["Stem-Aware Analysis Worker<br/>(drums beats + other chroma + bass F0)"]
        ExportWorker["Offline Export Worker<br/>(WAV / FLAC)"]
    end

    subgraph RT["Real-Time Audio Thread (cpal — ZERO Alloc / Dealloc / Lock / I/O / Panic)"]
        Mixer["Lock-Free 4-Stem Mixer<br/>+ 4x Stereo Signalsmith Stretch<br/>+ A-B Loop Pre-Roll<br/>+ Beat-Grid Metronome"]
    end

    ImmutableTrack[("Immutable Arc&lt;SeparatedTrack&gt;<br/>4x Planar f32 Stereo Stems @ device_sr<br/>+ Downsampled Waveform Peaks")]

    Controls -->|"rtrb SPSC AudioCommand"| Mixer
    Mixer -->|"rtrb SPSC RetiredResource (off-RT Drop)"| Controls
    Mixer -->|"Atomics / rtrb Telemetry (60 Hz)"| Canvas
    DecodeWorker --> AiWorker
    AiWorker --> ImmutableTrack
    ImmutableTrack --> ChordWorker
    ImmutableTrack -. "Arc read-only slice (no locks)" .-> Mixer
    ImmutableTrack --> ExportWorker
    ChordWorker -->|"ChordTrack + BeatGrid"| Canvas
```

### Real-Time Thread Invariants (Audited Adversarially on Every Milestone)
1. **Immutable PCM Ownership:** Separated stems live inside `Arc<SeparatedTrack>` (validated planar `Vec<f32>` per stem, resampled once on a worker thread to `device_sr` so the audio callback never resamples on the fly).
2. **Zero Deallocation on RT Thread (`RetiredResource` Return Queue):** Any heap-owning `Arc` handed to the RT thread (`AudioCommand::LoadTrack(Arc<SeparatedTrack>)` **and** `AudioCommand::SetBeatGrid(Arc<BeatGrid>)`) is swapped in place on the RT thread, and the *replaced* `Arc` is pushed into a dedicated `rtrb::Producer<RetiredResource>` garbage-return queue drained by the UI/control thread — guaranteeing `Drop` (deallocation) **never executes on the audio callback thread**.
3. **4 Independent Stereo Stretchers (Never 1× 8-Channel):** Each stem (`Drums`, `Bass`, `Other`, `Vocals`) owns its own `Stretcher::preset_default(2, device_sr, true, ...)` instance:
   - Preserves L/R stereo phase coherence per stem while preventing cross-stem spectral peak coupling.
   - Allows keeping **`Drums` at `0.0 st`** (time-stretch only, no pitch-shifted cymbals/snare!) while transposing `Bass`, `Other`, and `Vocals` by `[-6..+6]` semitones — with formant preservation (`compensate_pitch = true`, `set_formant_base_hz(220.0, device_sr)`) enabled on `Vocals`.
   - Because `SignalsmithStretch::input_latency()` and `output_latency()` depend strictly on `(block_samples, interval_samples, split_computation)` and never on pitch/formant settings, all 4 stems share **identical nominal latency** (verified within `< 5.8 ms` energy-centroid tolerance across `0 st` drums vs `-4 st` formant-shifted vocals).
4. **Click-Free Loop & Seek:** A–B loop wraps and manual seeks feed `seek_stereo_planar` pre-roll + apply a short 5 ms equal-power crossfade window to eliminate clicks.
5. **Zero-Alloc Mechanical Proof:** `stemforge-dsp/tests/rt_no_alloc.rs` installs `RtCountingAllocator` as `#[global_allocator]` and enables `stemforge-stretch/audit-cpp-allocs` in CI (`cargo test --workspace --all-features`) to prove `(rust_allocs, rust_deallocs, rust_reallocs, cpp_allocs, cpp_deallocs) == (0, 0, 0, 0, 0)` across transport, solo/mute, gain smoothing, pitch/speed sweeps, A–B loop wrap, metronome clicks, track swaps, and beat-grid swaps.

---

## 4. Workspace Layout & Frozen Crate Boundary Contracts

```text
stemforge/
├── Cargo.toml                  # Workspace manifest + opt-level=3 for stemforge-stretch in dev
├── docs/
│   └── ARCHITECTURE.md         # This frozen specification
├── crates/
│   ├── stemforge-core/         # Pure domain types, frozen boundary traits, deterministic synth fixtures
│   ├── stemforge-stretch/      # MIT vendored Signalsmith Stretch C++14 FFI (M0 complete & tested)
│   ├── stemforge-dsp/          # symphonia decode, rubato resample, RT 4-stem mixer, cpal host, WAV/FLAC export
│   ├── stemforge-ai/           # Model manifest, 1st-run downloader + SHA-256, ort HTDemucs separator
│   └── stemforge-chords/       # Stem-aware beat grid (drums), chromagram (other), bass F0 (bass), HMM chords
├── apps/
│   └── stemforge-desktop/      # Desktop GUI shell (Tauri 2 + React/Tailwind OR egui — pending Gate decision)
└── spikes/
    └── m0-pipeline/            # M0 risk-spike CLI (kept as reproducible benchmark harness)
```

### 4.1 Frozen Domain Types & Boundary Traits (`stemforge-core`)

Every crate implements and communicates exclusively through these contracts so parallel subagents can implement `stemforge-dsp`, `stemforge-ai`, `stemforge-chords`, and the UI against stable interfaces:

```rust
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use thiserror::Error;

/// Canonical error type shared across crate boundaries.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid audio data or invariant violation: {0}")]
    InvalidAudio(String),
    #[error("unsupported or corrupt media: {0}")]
    Decode(String),
    #[error("audio encoding failed: {0}")]
    Encode(String),
    #[error("resampling failed: {0}")]
    Resample(String),
    #[error("model download or checksum verification failed: {0}")]
    Model(String),
    #[error("ONNX inference failed: {0}")]
    Inference(String),
    #[error("DSP processing failed: {0}")]
    Dsp(String),
    #[error("operation cancelled by caller")]
    Cancelled,
}

/// Canonical HTDemucs 4-stem ordering (matches ONNX output axis 1: [1, 4, 2, N]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum StemKind {
    Drums = 0,
    Bass = 1,
    Other = 2,
    Vocals = 3,
}

/// Validated planar stereo f32 PCM buffer (`left.len() == right.len()`, `sample_rate > 0`).
/// Private fields enforce length and sample-rate invariants via validated constructors.
#[derive(Debug, Clone)]
pub struct StereoBuffer {
    sample_rate: u32,
    left: Vec<f32>,
    right: Vec<f32>,
}

impl StereoBuffer {
    pub fn new(sample_rate: u32, left: Vec<f32>, right: Vec<f32>) -> Result<Self, CoreError>;
    pub fn sample_rate(&self) -> u32;
    pub fn frames(&self) -> usize;
    pub fn duration_secs(&self) -> f64;
    pub fn left(&self) -> &[f32];
    pub fn right(&self) -> &[f32];
}

/// Downsampled min/max peak envelope per stem for 60fps waveform rendering.
#[derive(Debug, Clone)]
pub struct WaveformPeaks {
    pub frames_per_bucket: usize,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
}

/// Validated immutable separated track ready for lock-free RT playback & stem-aware analysis.
/// All 4 stems are guaranteed by `SeparatedTrack::new` to share identical `sample_rate` and `frames`.
#[derive(Debug, Clone)]
pub struct SeparatedTrack {
    id: u64,
    title: String,
    sample_rate: u32,
    frames: usize,
    stems: [StereoBuffer; 4], // indexed by StemKind as usize
    peaks: [WaveformPeaks; 4],
}

impl SeparatedTrack {
    pub fn new(
        id: u64,
        title: String,
        stems: [StereoBuffer; 4],
        peaks: [WaveformPeaks; 4],
    ) -> Result<Self, CoreError>;
    pub fn id(&self) -> u64;
    pub fn title(&self) -> &str;
    pub fn sample_rate(&self) -> u32;
    pub fn frames(&self) -> usize;
    pub fn stem(&self, kind: StemKind) -> &StereoBuffer;
    pub fn stems(&self) -> &[StereoBuffer; 4];
    pub fn peaks(&self, kind: StemKind) -> &WaveformPeaks;
}

// --- Boundary Trait 1: Pure-Rust Audio I/O (implemented in `stemforge-dsp`) ---

pub trait AudioDecoder: Send + Sync {
    fn decode_file(&self, path: &Path) -> Result<StereoBuffer, CoreError>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionBackend {
    Cpu,
    // Opt-in accelerators (never default on HTDemucs due to DirectML bug & CoreML cold compile):
    Cuda,
    CoreMl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryProfile {
    Balanced, // arena=true  (~1.8 GiB peak, ~2.9 s/chunk on 6C CPU)
    LowRam,   // arena=false (~1.3 GiB peak, ~4.2 s/chunk; auto on <=8 GiB systems)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeparationStage {
    DownloadingModel,
    LoadingSession,
    InferringChunks,
    Finalizing,
}

#[derive(Debug, Clone, Copy)]
pub struct SeparationProgress {
    pub completed_chunks: usize,
    pub total_chunks: usize,
    pub stage: SeparationStage,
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

#[derive(Debug, Clone, Copy)]
pub struct StemChannelState {
    pub gain: f32, // linear 0.0..=2.0 (smoothed per sample on RT thread)
    pub mute: bool,
    pub solo: bool,
}

#[derive(Debug, Clone, Copy)]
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
    SetStemState { stem: StemKind, state: StemChannelState },
    SetMasterGain(f32),
    SetSpeed(f64),                 // clamped 0.50..=1.50
    SetPitchSemitones(f32),        // clamped -6.0..=+6.0
    SetTransposeDrums(bool),       // default false (musical best practice!)
    SetVocalFormantPreserve(bool), // default true
    SetLoop(LoopRegion),
    SetBeatGrid(Arc<BeatGrid>),
    SetMetronome { enabled: bool, gain: f32 },
}

/// Heap-owning resources retired by the RT thread and returned over an `rtrb` SPSC queue
/// so `Drop` / deallocation ALWAYS happens on a non-RT thread.
#[derive(Debug)]
pub enum RetiredResource {
    Track(Arc<SeparatedTrack>),
    BeatGrid(Arc<BeatGrid>),
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AudioTelemetry {
    pub track_id: u64, // monotonic generation ID preventing stale playhead renders after LoadTrack
    pub playhead_frame: usize,
    pub is_playing: bool,
    pub stem_peaks: [[f32; 2]; 4], // stereo peak meters for 4 stems
    pub master_peaks: [f32; 2],
    pub underrun_count: u64,
}

// --- Boundary Trait 4: Stem-Aware Beat & Chord Analysis (implemented in `stemforge-chords`) ---

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PitchClass {
    C = 0, Cs = 1, D = 2, Ds = 3, E = 4, F = 5,
    Fs = 6, G = 7, Gs = 8, A = 9, As = 10, B = 11,
}

impl PitchClass {
    #[must_use]
    pub fn transpose(self, semitones: i8) -> Self { /* mod-12 arithmetic */ }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ChordQuality {
    Major, Minor, Dominant7, Major7, Minor7, Diminished, Augmented, Sus2, Sus4, Power5, NoChord,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChordEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub root: Option<PitchClass>,
    pub quality: ChordQuality,
    /// Optional explicit bass pitch class when different from `root` (e.g., `C/E`, `G/B`).
    pub bass: Option<PitchClass>,
    pub confidence: f32,
    pub user_edited: bool,
}

#[derive(Debug, Clone)]
pub struct BeatGrid {
    pub bpm: f64,
    pub time_signature_num: u8, // e.g., 4 for 4/4
    pub beat_times_sec: Vec<f64>,
    pub downbeat_indices: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct HarmonicAnalysis {
    pub key_root: PitchClass,
    pub key_is_minor: bool,
    pub beat_grid: BeatGrid,
    pub chords: Vec<ChordEvent>,
}

pub trait ChordAnalyzer: Send + Sync {
    /// Analyzes 44.1 kHz separated stems directly (`drums` -> beat grid, `other` -> chroma,
    /// `bass` -> F0). Implementations accept any common audio rate (`>= 22_050 Hz`) using
    /// `stem.sample_rate()` dynamically, defaulting to the 44.1 kHz HTDemucs pipeline output.
    fn analyze_stems(
        &self,
        stems: &[StereoBuffer; 4],
        cancel: &AtomicBool,
    ) -> Result<HarmonicAnalysis, CoreError>;
}
```

---

## 5. Stem-Aware Chord & Beat Pipeline (`stemforge-chords` — M2)

Traditional tools (Chordify, librosa chroma on full mix) suffer from three structural error sources: drum transients smear chroma bins, vocal vibrato/melisma injects spurious non-chord tones, and full-mix low-end mud hides chord inversions (`C/E` vs `C`, `G/B` vs `G`). StemForge eliminates all three by analyzing the separated stems directly:

1. **Percussion-Only Beat Grid (`stems[Drums]`):**
   - Compute half-wave rectified spectral flux onset envelope (`realfft`, 2048-pt Hann, hop 512, rate-aware using `stems[Drums].sample_rate()`).
   - Estimate tempo (`60–200 BPM`) via weighted autocorrelation + harmonic-octave disambiguation, then extract a monotonic beat sequence via dynamic programming (Ellis-style transition penalty) and accent-based downbeat phase detection.
   - Fallback gracefully to combined `drums + bass` onset envelope for drumless acoustic tracks.
2. **Clean Harmonic Chromagram (`stems[Other]`):**
   - Compute 12-bin pitch-class profile (C2–C6, tuning-offset compensated around A4=440 Hz ±50 cents) via `realfft` (`N=8192`, ~5.4 Hz resolution @ 44.1 kHz) mapped with Gaussian pitch-class weighting.
   - Synchronize and median-pool chroma vectors across beat/half-beat intervals from Step 1 to reject transient passing tones.
3. **Dedicated Bass Fundamental `F0` (`stems[Bass]`):**
   - Band-limit to `32–280 Hz` and run beat-synchronous YIN / harmonic-product-spectrum pitch detection with periodicity confidence threshold.
   - Map detected `F0` to a `PitchClass` (`bass_pc`) per beat.
4. **Viterbi HMM Chord Decoder + Inversion Resolver:**
   - Score each beat against 10 chord quality templates × 12 roots + `NoChord`, combining `other` chroma cosine similarity with a soft bass-compatibility bonus (root or 3rd/5th/7th chord-tone bass).
   - Apply Viterbi smoothing with key-informed transition priors (Krumhansl-Schmuckler global key estimation) so chords don't flicker mid-bar.
   - Emit explicit slash notation (`root/bass`) whenever `bass_pc != root`, bass confidence exceeds threshold, and `bass_pc` is harmonically consistent (e.g., 3rd/5th/7th inversion or pedal bass).
5. **Live Transposition & Manual Editing:**
   - UI displays `chord.transposed(pitch_semitones.round() as i8)` instantaneously with zero re-analysis.
   - Musicians can click any chord cell to override root/quality/bass (stored as non-destructive `user_edited: true` overrides on top of the detected chord track).

---

## 6. UI Framework Decision (Locked: Option A — Tauri 2)

> **Decision Locked:** **Option A — Tauri 2 (`2.13.0`) + React + Tailwind + HTML5 `<canvas>`** (approved at Phase 0 Gate).

Both options keep **100% of audio decoding, ONNX inference, DSP, chord analysis, and lock-free `cpal` playback strictly in pure Rust crates**, decoupled from the UI shell.

| Criterion | **Option A: Tauri 2 (`2.13.0`) + React + Tailwind + HTML5 `<canvas>`** *(Recommended)* | **Option B: `egui` / `eframe` (`0.38.0`) (`wgpu` / `glow`)** |
|---|---|---|
| **60fps Waveforms, Scrolling Chords, A–B Loop Handles & Playhead** | **Excellent** when waveforms, playhead, loop handles, and scrolling chord lane render on `<canvas>` driven by 60 Hz binary `tauri::ipc::Channel<Vec<u8>>` frames (~64 B/frame, zero JSON GC churn). React renders only low-frequency chrome (faders, buttons, chord editor popover). | **Best raw frame determinism**, zero IPC boundary (direct atomic reads & `rtrb::Producer` push in-process). Requires disciplined VSync capping + waveform mesh caching to avoid GPU fan spin. |
| **UX Polish for 80 Real Musicians (vs Moises.ai / Chordify)** | **Decisive advantage:** dark studio aesthetic, responsive layouts, accessible chord-editing popover (keyboard nav, quality/slash picker), crisp typography, drag-and-drop, and future SVG chord diagrams are fast to build and feel commercial-grade. | **High custom-widget cost:** great for engineering tools, but matching Moises.ai/Chordify polish (typography, popovers, responsive mixer lanes) requires substantial custom `Painter` code. |
| **Binary & Installer Size (1-Click Install)** | **Small 1-click installers:** Win NSIS/MSI ~15–25 MB (system WebView2 + static ORT); macOS DMG ~25–35 MB (system WKWebView + static ORT); Linux `.deb`/AppImage ~35–55 MB. Turnkey packaging via `tauri-apps/tauri-action` + `tauri-plugin-updater`. | **Self-contained binary** (~45–55 MB including static ORT), zero WebView dependency. Packaging via `cargo-packager` (more DIY installer/updater maintenance). |
| **Platform Graphics Risks** | **Windows & macOS:** rock-solid (WebView2 / WKWebView).<br>**Linux Wayland + NVIDIA:** WebKitGTK DMA-BUF bug can blank-screen → **mitigated** by setting `WEBKIT_DISABLE_DMABUF_RENDERER=1` at startup on Linux (with env opt-out). | **Linux:** rock-solid.<br>**Older Windows laptops (6–8+ yr Intel iGPUs):** `eframe 0.38` defaults to `wgpu` (DX12/Vulkan), which can fail/stutter on old drivers → requires `glow` (OpenGL) fallback on Windows. |
| **Build Chain Complexity** | Rust + Node/Vite/React frontend step in CI (standard, well-documented). | Pure Cargo / Rust only (simpler CI, faster full rebuilds). |

### Recommendation for the Phase 0 Gate
**Recommend Option A: Tauri 2 + React/Tailwind + HTML5 `<canvas>`**, because the v0.1 target audience is **~80 real musicians** (predominantly Windows & macOS) evaluating StemForge directly against Moises.ai and Chordify. Strict architectural guardrails guarantee the Rust audio/AI/chord workspace remains 100% UI-agnostic and the audio thread never touches WebView/IPC.

---

## 7. Locked v0.1 Milestone Plan & Subagent Ownership

No feature creep beyond the locked v0.1 scope. Every milestone closes **only** after:
1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets --all-features -- -D warnings`
3. `cargo test --workspace --all-features` (all deterministic synthetic tests + mechanical Rust & C++ zero-alloc RT proofs green)
4. **Adversarial Reviewer subagent** audit passes with zero unresolved `CRITICAL` or `MAJOR` findings.

| Milestone | Scope & Deliverables | Isolated Subagent Ownership (Exclusive File Boundaries) | Exit Verification |
|---|---|---|---|
| **M0 (Done — Gate Now)** | Research ONNX/DSP/UI; build `stemforge-stretch` + `m0-pipeline`; run live HTDemucs ONNX + stretch benchmark; freeze `docs/ARCHITECTURE.md`. | Main + 2 Phase 0 researchers + Adversarial Reviewer | Live 2.9s/chunk CPU, 1.3–1.8 GiB multi-chunk RAM, 5.85% 4-stem RT CPU, Rust+C++ 0-alloc proof, all tests/clippy/fmt green. |
| **M1: Audio Engine & DSP + AI Separator** | 1. Freeze `crates/stemforge-core` (validated types, traits, `synth` test fixtures).<br>2. Implement `crates/stemforge-dsp`: `symphonia` decoder, `rubato` resampler, lock-free 4-stem `MixerEngine` (solo/mute/gain smoothing, `-6..+6` st, `50%..150%` speed, Drums 0st lock, Vocals formant preservation, click-free A–B loop, beat-grid metronome, `RetiredResource` off-RT drop), `cpal` host, `hound` + `flacenc` exporter, waveform peak builder.<br>3. Implement `crates/stemforge-ai`: model manifest, 1st-run streaming downloader + SHA-256 + progress + timeouts, `ort` HTDemucs separator (`Balanced`/`LowRam`, cancel token, idle session drop). | After `stemforge-core` lands:<br>• **Impl A:** `crates/stemforge-dsp/**`<br>• **Impl B:** `crates/stemforge-ai/**`<br>• **Reviewer:** Adversarial audit | Mechanical Rust+C++ 0-alloc proof across full mixer/loop/metronome/track+beatgrid-swap; synthetic DSP & OLA tests; `fmt` + `clippy -D warnings` + `test --all-features`. |
| **M2: Stem-Aware Chord & Beat Detection** | Implement `crates/stemforge-chords`: drums onset/BPM/beat grid, `other` beat-sync chromagram, `bass` `F0` detector, Viterbi HMM chord + slash-bass resolver, global key estimation, transposition & user override layer. | • **Impl C:** `crates/stemforge-chords/**`<br>• **Reviewer:** Adversarial audit | Deterministic synthetic test suite: click-track BPM accuracy (`±0.5 BPM`), triad/7th recognition (`C, G, Am, F, Dm7, G7`), **slash-chord disambiguation (`C` vs `C/E` vs `G/B` using bass stem!)**, pitch-shift transposition sync. |
| **M3: Desktop UI & Export** | Implement `apps/stemforge-desktop` (chosen UI stack from Gate): drag-and-drop audio import, 1st-run model download progress modal, separation progress + cancel, 60fps 4-stem waveforms + playhead + draggable A–B loop, stem mixer (gain/solo/mute/meters), speed/pitch/key/metronome controls, synchronized scrolling chord lane + click-to-edit chord popover, export stems & custom mix (WAV/FLAC). | • **Impl D:** `apps/stemforge-desktop/**`<br>• **Reviewer:** Adversarial audit | End-to-end headless/integration verification of IPC/commands, export round-trip, Linux Wayland/NVIDIA launch check, zero RT violations. |
| **M4: CI, Cross-Platform Releases & Launch** | GitHub Actions workflow building & testing Linux, Windows, macOS + building release installers; reproducible CLI benchmark (`tempo/RAM/CPU`); polished visual `README.md` ready for Show HN / Reddit; launch checklist. | • **Impl E:** `.github/workflows/**`, `README.md`, benchmark docs<br>• **Reviewer:** Final release & repo hygiene audit | All 3 OS CI matrices green; zero local paths/logs/models/copyrighted audio in git history; reproducible benchmark documented. |
