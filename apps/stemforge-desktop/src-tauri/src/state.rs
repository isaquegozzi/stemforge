//! Pure-Rust testable application backend (`AppBackend`) and camelCase IPC DTOs,
//! fully decoupled from `tauri::AppHandle` so the entire pipeline can be tested
//! headlessly and deterministically.

use serde::{Deserialize, Serialize};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use stemforge_ai::{
    HTDEMUCS_4S_FP16, HttpModelStore, OrtStemSeparator, SeparatorConfig, default_model_cache_dir,
    detect_recommended_memory_profile,
};
use stemforge_chords::{ChordSheet, StemAwareChordAnalyzer};
use stemforge_core::{
    AudioDecoder, AudioTelemetry, BeatGrid, ChordAnalyzer, ChordEvent, ChordQuality, CoreError,
    ExportFormat, LoopRegion, MemoryProfile, ModelStore, PitchClass, SeparatedTrack,
    SeparationProgress, SeparationStage, StemChannelState, StemKind, StemSeparator, StereoBuffer,
    WaveformPeaks,
};
use stemforge_dsp::{
    AudioOutputHost, ExportMixConfig, MixerHandle, MixerProcessor, SymphoniaDecoder,
    export_mix_to_file, export_single_stem_to_file, resample_stems, resample_stereo,
};

/// Default sample rate used when falling back to headless mode without an OS audio device.
pub const DEFAULT_HEADLESS_SAMPLE_RATE: u32 = 44_100;
/// Downsampled waveform envelope bucket count per stem for 60 fps canvas rendering.
pub const WAVEFORM_TARGET_BUCKETS: usize = 2_000;

const MIN_GAIN: f32 = 0.0;
const MAX_GAIN: f32 = 2.0;
const MIN_SPEED: f64 = 0.50;
const MAX_SPEED: f64 = 1.50;
const MIN_PITCH_ST: f32 = -6.0;
const MAX_PITCH_ST: f32 = 6.0;
const DEFAULT_METRONOME_GAIN: f32 = 0.5;

/// Model cache, memory profile, and audio hardware readiness snapshot for the UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelStatusDto {
    pub cached: bool,
    pub model_name: String,
    pub expected_bytes: u64,
    pub cache_path: String,
    pub license_notice: String,
    pub memory_profile: String,
    pub audio_ready: bool,
    pub device_sample_rate: u32,
}

/// First-run ONNX model download progress payload streamed over a Tauri channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DownloadProgressEvent {
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub percent: f32,
}

/// Multi-stage load/separation/analysis progress payload streamed over a Tauri channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PipelineProgressEvent {
    pub stage: String,
    pub percent: f32,
    pub completed_chunks: usize,
    pub total_chunks: usize,
    pub message: String,
}

/// Downsampled min/max waveform peak envelope serialized with camelCase field names.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WaveformPeaksDto {
    pub frames_per_bucket: usize,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
}

impl From<&WaveformPeaks> for WaveformPeaksDto {
    fn from(peaks: &WaveformPeaks) -> Self {
        Self {
            frames_per_bucket: peaks.frames_per_bucket,
            min: peaks.min.clone(),
            max: peaks.max.clone(),
        }
    }
}

/// Complete separated track metadata, 4-stem waveform envelopes, beat grid, and chord track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackLoadedDto {
    pub id: u64,
    pub title: String,
    pub sample_rate: u32,
    pub frames: usize,
    pub duration_secs: f64,
    pub peaks: [WaveformPeaksDto; 4],
    pub key_root: PitchClass,
    pub key_is_minor: bool,
    pub beat_grid: BeatGrid,
    pub chords: Vec<ChordEvent>,
}

/// Target selection for offline WAV/FLAC export (`"mix" | "drums" | "bass" | "other" | "vocals"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportTargetDto {
    Mix,
    Drums,
    Bass,
    Other,
    Vocals,
}

/// Request payload for offline stem or full-mix WAV/FLAC rendering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportRequestDto {
    pub output_path: String,
    pub format: ExportFormat,
    pub target: ExportTargetDto,
    pub include_loop_only: bool,
}

/// RAII guard that drops the ONNX Runtime session as soon as separation exits
/// (on success, error, or cancellation) so playback RAM remains low.
struct SeparatorSessionGuard<'a> {
    guard: MutexGuard<'a, Option<OrtStemSeparator>>,
}

impl Drop for SeparatorSessionGuard<'_> {
    fn drop(&mut self) {
        *self.guard = None;
    }
}

/// Consolidated track, chord-sheet, and mixer configuration snapshot protected by a
/// single mutex so commits and offline exports never observe torn cross-field state.
struct SessionState {
    current_track: Option<Arc<SeparatedTrack>>,
    chord_sheet: Option<ChordSheet>,
    stem_states: [StemChannelState; 4],
    master_gain: f32,
    current_speed: f64,
    current_pitch_semitones: f32,
    transpose_drums: bool,
    vocal_formant_preserve: bool,
    loop_region: LoopRegion,
    metronome: (bool, f32),
}

impl Default for SessionState {
    fn default() -> Self {
        Self {
            current_track: None,
            chord_sheet: None,
            stem_states: [StemChannelState::default(); 4],
            master_gain: 1.0,
            current_speed: 1.0,
            current_pitch_semitones: 0.0,
            transpose_drums: false,
            vocal_formant_preserve: true,
            loop_region: LoopRegion::default(),
            metronome: (false, DEFAULT_METRONOME_GAIN),
        }
    }
}

/// Pure-Rust desktop application backend owning the audio host, lock-free mixer handle,
/// model store, lazy ONNX separator, chord override sheet, and job cancellation state.
///
/// NOTE: Every `Mutex` inside `AppBackend` lives strictly on UI/IPC and worker threads.
/// The real-time `cpal` audio callback thread NEVER acquires any lock and communicates
/// exclusively via `MixerHandle`'s wait-free `rtrb` SPSC queues and lock-free atomics.
///
/// Strict lock acquisition order across all methods (prevents deadlocks):
/// `separator` < `active_cancel` < `session` < `headless_processor` < `mixer`.
pub struct AppBackend {
    audio_host: Option<AudioOutputHost>,
    /// Holds and actively drains the fallback `MixerProcessor` when no OS audio device exists.
    headless_processor: Option<Mutex<MixerProcessor>>,
    mixer: Mutex<MixerHandle>,
    device_sample_rate: u32,
    audio_ready: bool,
    model_store: HttpModelStore,
    separator: Mutex<Option<OrtStemSeparator>>,
    active_cancel: Mutex<Arc<AtomicBool>>,
    next_track_id: AtomicU64,
    session: Mutex<SessionState>,
}

// Compile-time guarantee that `AppBackend` can safely be managed in Tauri's `Arc` state.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<AppBackend>();
};

fn lock_mutex<'a, T>(mutex: &'a Mutex<T>, label: &str) -> Result<MutexGuard<'a, T>, CoreError> {
    mutex
        .lock()
        .map_err(|_| CoreError::Dsp(format!("{label} state mutex poisoned")))
}

#[inline]
fn check_cancelled(cancel: &AtomicBool) -> Result<(), CoreError> {
    if cancel.load(Ordering::Relaxed) {
        Err(CoreError::Cancelled)
    } else {
        Ok(())
    }
}

fn compute_download_percent(
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    fallback_bytes: u64,
) -> f32 {
    let denom = total_bytes.filter(|&b| b > 0).unwrap_or(fallback_bytes);
    if denom == 0 {
        return 0.0;
    }
    ((downloaded_bytes as f64 / denom as f64) * 100.0).clamp(0.0, 100.0) as f32
}

fn memory_profile_label(profile: MemoryProfile) -> &'static str {
    match profile {
        MemoryProfile::Balanced => "Balanced",
        MemoryProfile::LowRam => "LowRam",
    }
}

fn title_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Untitled Track")
        .to_owned()
}

/// Validate an offline audio export destination strictly BEFORE executing DSP rendering.
///
/// Rejects empty/untrimmed paths, embedded NUL bytes, `..` traversal components,
/// existing directories, missing parent directories, and mismatched file extensions so
/// the custom `export_audio` IPC command cannot overwrite arbitrary non-audio files.
pub fn validate_export_path(raw: &str, format: ExportFormat) -> Result<PathBuf, CoreError> {
    if raw.contains('\0') {
        return Err(CoreError::InvalidAudio(
            "export output_path must not contain NUL bytes".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(CoreError::InvalidAudio(
            "export output_path must not be empty".to_owned(),
        ));
    }
    if trimmed != raw {
        return Err(CoreError::InvalidAudio(
            "export output_path must not have leading or trailing whitespace".to_owned(),
        ));
    }

    let path = Path::new(trimmed);
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(CoreError::InvalidAudio(
            "export output_path must not contain parent-directory ('..') traversal components"
                .to_owned(),
        ));
    }
    if path.file_name().is_none() {
        return Err(CoreError::InvalidAudio(
            "export output_path must include a file name".to_owned(),
        ));
    }
    if path.is_dir() {
        return Err(CoreError::InvalidAudio(format!(
            "export output_path '{}' points to an existing directory",
            path.display()
        )));
    }
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.is_dir()
    {
        return Err(CoreError::InvalidAudio(format!(
            "export destination directory '{}' does not exist",
            parent.display()
        )));
    }

    let expected_ext = match format {
        ExportFormat::Wav32Float | ExportFormat::Wav24Pcm => "wav",
        ExportFormat::Flac16 => "flac",
    };
    let actual_ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or_default();
    if !actual_ext.eq_ignore_ascii_case(expected_ext) {
        return Err(CoreError::InvalidAudio(format!(
            "export format {format:?} requires a '.{expected_ext}' file extension, got '{}'",
            path.display()
        )));
    }

    Ok(path.to_path_buf())
}

impl AppBackend {
    /// Construct the production desktop backend, starting the default OS `cpal` audio host.
    ///
    /// If no hardware audio output device is present (e.g. headless Linux CI), falls back
    /// gracefully to an offline 44.1 kHz mixer with `audio_ready = false` without panicking.
    pub fn new() -> Result<Self, CoreError> {
        let model_store = HttpModelStore::new(HTDEMUCS_4S_FP16, default_model_cache_dir());
        match AudioOutputHost::start_default() {
            Ok((host, mixer)) => {
                let device_sample_rate = host.sample_rate();
                Ok(Self::from_parts(
                    Some(host),
                    None,
                    mixer,
                    device_sample_rate,
                    true,
                    model_store,
                ))
            }
            Err(err) => {
                eprintln!(
                    "[stemforge] no default audio output device ({err}); falling back to headless mixer"
                );
                let (processor, mixer) = MixerProcessor::new(DEFAULT_HEADLESS_SAMPLE_RATE)?;
                Ok(Self::from_parts(
                    None,
                    Some(Mutex::new(processor)),
                    mixer,
                    DEFAULT_HEADLESS_SAMPLE_RATE,
                    false,
                    model_store,
                ))
            }
        }
    }

    /// Construct a deterministic headless `(AppBackend, MixerProcessor)` pair for tests
    /// so callers can drive `MixerProcessor::render_interleaved` directly without hardware audio.
    pub fn new_headless(sample_rate: u32) -> Result<(Self, MixerProcessor), CoreError> {
        let model_store = HttpModelStore::new(HTDEMUCS_4S_FP16, default_model_cache_dir());
        Self::new_headless_with_model_store(sample_rate, model_store)
    }

    /// Construct a deterministic headless `(AppBackend, MixerProcessor)` pair with a custom [`HttpModelStore`].
    pub fn new_headless_with_model_store(
        sample_rate: u32,
        model_store: HttpModelStore,
    ) -> Result<(Self, MixerProcessor), CoreError> {
        let (processor, mixer) = MixerProcessor::new(sample_rate)?;
        let backend = Self::from_parts(None, None, mixer, sample_rate, false, model_store);
        Ok((backend, processor))
    }

    /// Construct a self-draining offline fallback backend (identical to [`Self::new`] when
    /// no hardware audio output device exists) so tests can verify queue draining without hardware.
    pub fn new_headless_offline_fallback(sample_rate: u32) -> Result<Self, CoreError> {
        let model_store = HttpModelStore::new(HTDEMUCS_4S_FP16, default_model_cache_dir());
        let (processor, mixer) = MixerProcessor::new(sample_rate)?;
        Ok(Self::from_parts(
            None,
            Some(Mutex::new(processor)),
            mixer,
            sample_rate,
            false,
            model_store,
        ))
    }

    fn from_parts(
        audio_host: Option<AudioOutputHost>,
        headless_processor: Option<Mutex<MixerProcessor>>,
        mixer: MixerHandle,
        device_sample_rate: u32,
        audio_ready: bool,
        model_store: HttpModelStore,
    ) -> Self {
        Self {
            audio_host,
            headless_processor,
            mixer: Mutex::new(mixer),
            device_sample_rate,
            audio_ready,
            model_store,
            separator: Mutex::new(None),
            active_cancel: Mutex::new(Arc::new(AtomicBool::new(false))),
            next_track_id: AtomicU64::new(1),
            session: Mutex::new(SessionState::default()),
        }
    }

    /// Tick the offline fallback `MixerProcessor` with a zero-frame slice so pending SPSC
    /// commands are applied, replaced `Arc`s are retired, and telemetry stays current without
    /// synthesizing audio. Must be called before acquiring `self.mixer` (respecting lock order).
    fn tick_headless_processor(&self) -> Result<(), CoreError> {
        if let Some(proc_mtx) = &self.headless_processor {
            let mut proc = lock_mutex(proc_mtx, "headless_processor")?;
            proc.render_interleaved(&mut []);
        }
        Ok(())
    }

    /// Returns `true` when an active OS `cpal` audio output stream is running.
    #[must_use]
    pub const fn is_audio_ready(&self) -> bool {
        self.audio_ready
    }

    /// Active playback device sample rate (Hz), or `44_100` in headless fallback mode.
    #[must_use]
    pub const fn device_sample_rate(&self) -> u32 {
        self.device_sample_rate
    }

    /// Active OS audio output device name when hardware audio is initialized.
    #[must_use]
    pub fn audio_device_name(&self) -> Option<&str> {
        self.audio_host.as_ref().map(AudioOutputHost::device_name)
    }

    /// Returns `true` if an ONNX Runtime separator session is currently resident.
    #[must_use]
    pub fn is_separator_loaded(&self) -> bool {
        self.separator.lock().is_ok_and(|guard| guard.is_some())
    }

    /// Query current ONNX model cache status, host memory profile, and audio device status.
    pub fn get_model_status(&self) -> Result<ModelStatusDto, CoreError> {
        let cached = self.model_store.is_cached_and_valid()?;
        let manifest = self.model_store.manifest();
        let profile = detect_recommended_memory_profile();

        Ok(ModelStatusDto {
            cached,
            model_name: manifest.display_name.to_owned(),
            expected_bytes: manifest.expected_bytes,
            cache_path: self.model_store.model_path().to_string_lossy().into_owned(),
            license_notice: manifest.license_notice.to_owned(),
            memory_profile: memory_profile_label(profile).to_owned(),
            audio_ready: self.audio_ready,
            device_sample_rate: self.device_sample_rate,
        })
    }

    /// Cancel any in-flight model download or separation/analysis job cooperatively.
    pub fn cancel_active_job(&self) -> Result<(), CoreError> {
        let guard = lock_mutex(&self.active_cancel, "active_cancel")?;
        guard.store(true, Ordering::SeqCst);
        Ok(())
    }

    fn begin_new_job(&self) -> Result<Arc<AtomicBool>, CoreError> {
        let next = Arc::new(AtomicBool::new(false));
        let mut guard = lock_mutex(&self.active_cancel, "active_cancel")?;
        guard.store(true, Ordering::SeqCst);
        *guard = Arc::clone(&next);
        Ok(next)
    }

    /// Download and SHA-256 verify the HTDemucs ONNX weights into the OS cache directory.
    pub fn download_model(
        &self,
        on_progress: &mut dyn FnMut(DownloadProgressEvent),
    ) -> Result<ModelStatusDto, CoreError> {
        let cancel = self.begin_new_job()?;
        let expected = self.model_store.manifest().expected_bytes;

        self.model_store
            .ensure_available(&cancel, &mut |progress| {
                let percent = compute_download_percent(
                    progress.downloaded_bytes,
                    progress.total_bytes,
                    expected,
                );
                on_progress(DownloadProgressEvent {
                    downloaded_bytes: progress.downloaded_bytes,
                    total_bytes: progress.total_bytes,
                    percent,
                });
            })?;

        self.get_model_status()
    }

    /// Full production load pipeline: decode -> resample -> ensure model -> ONNX separate
    /// (dropping the ONNX session immediately afterward) -> stem-aware chord analysis ->
    /// resample to device rate -> load lock-free RT mixer.
    pub fn load_and_separate_file(
        &self,
        path: &Path,
        on_progress: &mut dyn FnMut(PipelineProgressEvent),
    ) -> Result<TrackLoadedDto, CoreError> {
        let cancel = self.begin_new_job()?;
        self.run_pipeline_with_cancel(
            path,
            &cancel,
            on_progress,
            |input_44k, cancel_flag, progress_cb| {
                let expected = self.model_store.manifest().expected_bytes;
                let model_path = if self.model_store.is_cached_and_valid()? {
                    self.model_store.model_path()
                } else {
                    progress_cb(PipelineProgressEvent {
                        stage: "downloading".to_owned(),
                        percent: 15.0,
                        completed_chunks: 0,
                        total_chunks: 0,
                        message: "Downloading HTDemucs ONNX weights...".to_owned(),
                    });
                    check_cancelled(cancel_flag)?;
                    self.model_store.ensure_available(cancel_flag, &mut |dl| {
                        let frac =
                            compute_download_percent(dl.downloaded_bytes, dl.total_bytes, expected)
                                / 100.0;
                        progress_cb(PipelineProgressEvent {
                            stage: "downloading".to_owned(),
                            percent: 15.0 + frac * 10.0,
                            completed_chunks: 0,
                            total_chunks: 0,
                            message: format!(
                                "Downloading HTDemucs model ({:.1}%)...",
                                frac * 100.0
                            ),
                        });
                    })?
                };

                check_cancelled(cancel_flag)?;

                let mut sep_slot = SeparatorSessionGuard {
                    guard: lock_mutex(&self.separator, "separator")?,
                };
                let separator = sep_slot.guard.get_or_insert_with(|| {
                    OrtStemSeparator::new(SeparatorConfig::default_for_model(model_path))
                });

                run_separator_stage(separator, input_44k, cancel_flag, progress_cb)
                // `sep_slot` drops here immediately after separation, freeing the ORT session
                // before chord analysis and playback preparation.
            },
        )
    }

    /// Generic end-to-end load pipeline accepting any [`StemSeparator`] implementation
    /// (enabling deterministic headless tests without binary `.onnx` weights).
    pub fn load_and_separate_with_separator<S: StemSeparator>(
        &self,
        path: &Path,
        separator: &mut S,
        on_progress: &mut dyn FnMut(PipelineProgressEvent),
    ) -> Result<TrackLoadedDto, CoreError> {
        let cancel = self.begin_new_job()?;
        self.run_pipeline_with_cancel(
            path,
            &cancel,
            on_progress,
            |input_44k, cancel_flag, progress_cb| {
                run_separator_stage(separator, input_44k, cancel_flag, progress_cb)
            },
        )
    }

    fn run_pipeline_with_cancel<F>(
        &self,
        path: &Path,
        cancel: &Arc<AtomicBool>,
        on_progress: &mut dyn FnMut(PipelineProgressEvent),
        separate_fn: F,
    ) -> Result<TrackLoadedDto, CoreError>
    where
        F: FnOnce(
            &StereoBuffer,
            &AtomicBool,
            &mut dyn FnMut(PipelineProgressEvent),
        ) -> Result<[StereoBuffer; 4], CoreError>,
    {
        check_cancelled(cancel)?;

        // Stage 1: Pure-Rust Symphonia audio decoding
        on_progress(PipelineProgressEvent {
            stage: "decoding".to_owned(),
            percent: 5.0,
            completed_chunks: 0,
            total_chunks: 0,
            message: "Decoding audio file...".to_owned(),
        });
        check_cancelled(cancel)?;
        let decoded = SymphoniaDecoder::new().decode_file(path)?;
        check_cancelled(cancel)?;

        // Stage 2: Resample to model rate (44.1 kHz) when required
        let model_sr = self.model_store.manifest().sample_rate;
        let input_44k = if decoded.sample_rate() != model_sr {
            on_progress(PipelineProgressEvent {
                stage: "resampling".to_owned(),
                percent: 12.0,
                completed_chunks: 0,
                total_chunks: 0,
                message: format!(
                    "Resampling {} Hz -> {} Hz...",
                    decoded.sample_rate(),
                    model_sr
                ),
            });
            check_cancelled(cancel)?;
            resample_stereo(&decoded, model_sr)?
        } else {
            decoded
        };
        check_cancelled(cancel)?;

        // Stage 3: Stem separation (downloading / loadingModel / separating)
        let stems_44k = separate_fn(&input_44k, cancel, on_progress)?;
        check_cancelled(cancel)?;

        // Stage 4: Stem-aware beat grid, bass F0, and Viterbi chord analysis
        on_progress(PipelineProgressEvent {
            stage: "analyzingChords".to_owned(),
            percent: 80.0,
            completed_chunks: 0,
            total_chunks: 0,
            message: "Analyzing drums beat grid, bass F0, and chords...".to_owned(),
        });
        check_cancelled(cancel)?;
        let analysis = StemAwareChordAnalyzer::new().analyze_stems(&stems_44k, cancel)?;
        check_cancelled(cancel)?;

        // Stage 5: Prepare playback stems at native device sample rate + waveform peaks
        on_progress(PipelineProgressEvent {
            stage: "preparingPlayback".to_owned(),
            percent: 92.0,
            completed_chunks: 0,
            total_chunks: 0,
            message: "Preparing lock-free playback buffers...".to_owned(),
        });
        check_cancelled(cancel)?;

        let playback_stems = if self.device_sample_rate != model_sr {
            resample_stems(&stems_44k, self.device_sample_rate)?
        } else {
            stems_44k
        };
        check_cancelled(cancel)?;

        let track_id = self.next_track_id.fetch_add(1, Ordering::Relaxed);
        let title = title_from_path(path);
        let separated_track = SeparatedTrack::from_stems(
            track_id,
            title.clone(),
            playback_stems,
            WAVEFORM_TARGET_BUCKETS,
        )?;
        let track = Arc::new(separated_track);

        let beat_grid_arc = Arc::new(analysis.beat_grid.clone());
        let key_root = analysis.key_root;
        let key_is_minor = analysis.key_is_minor;
        let beat_grid = analysis.beat_grid.clone();
        let chords = analysis.chords.clone();
        let sheet = ChordSheet::new(analysis);

        let peaks = [
            WaveformPeaksDto::from(track.peaks(StemKind::Drums)),
            WaveformPeaksDto::from(track.peaks(StemKind::Bass)),
            WaveformPeaksDto::from(track.peaks(StemKind::Other)),
            WaveformPeaksDto::from(track.peaks(StemKind::Vocals)),
        ];

        // Atomic commit section — lock order: active_cancel -> session -> headless_processor -> mixer.
        // Verifies under lock that this job is still the active job and uncancelled before
        // touching the RT mixer or SessionState, eliminating overlapping-job commit races.
        {
            let active_guard = lock_mutex(&self.active_cancel, "active_cancel")?;
            if !Arc::ptr_eq(&*active_guard, cancel) || cancel.load(Ordering::SeqCst) {
                return Err(CoreError::Cancelled);
            }

            let mut session = lock_mutex(&self.session, "session")?;
            let mut headless_guard = match &self.headless_processor {
                Some(proc_mtx) => Some(lock_mutex(proc_mtx, "headless_processor")?),
                None => None,
            };
            if let Some(proc) = headless_guard.as_mut() {
                proc.render_interleaved(&mut []);
            }

            let mut mixer = lock_mutex(&self.mixer, "mixer")?;
            mixer.drain_retired();
            mixer.set_playing(false)?;
            mixer.set_loop(LoopRegion::default())?;
            for stem in StemKind::ALL {
                mixer.set_stem_state(stem, StemChannelState::default())?;
            }
            mixer.set_master_gain(1.0)?;
            mixer.set_speed(1.0)?;
            mixer.set_pitch_semitones(0.0)?;
            mixer.set_transpose_drums(false)?;
            mixer.set_vocal_formant_preserve(true)?;
            mixer.set_metronome(false, DEFAULT_METRONOME_GAIN)?;
            mixer.load_track(Arc::clone(&track))?;
            mixer.set_beat_grid(beat_grid_arc)?;

            if let Some(proc) = headless_guard.as_mut() {
                proc.render_interleaved(&mut []);
                mixer.drain_retired();
            }

            *session = SessionState {
                current_track: Some(Arc::clone(&track)),
                chord_sheet: Some(sheet),
                ..SessionState::default()
            };
        }

        let dto = TrackLoadedDto {
            id: track.id(),
            title,
            sample_rate: track.sample_rate(),
            frames: track.frames(),
            duration_secs: track.duration_secs(),
            peaks,
            key_root,
            key_is_minor,
            beat_grid,
            chords,
        };

        on_progress(PipelineProgressEvent {
            stage: "done".to_owned(),
            percent: 100.0,
            completed_chunks: 0,
            total_chunks: 0,
            message: "Track ready.".to_owned(),
        });

        Ok(dto)
    }

    /// Drain retired heap resources from the RT audio thread and return the latest
    /// lock-free [`AudioTelemetry`] snapshot.
    ///
    /// Called at 60 Hz by the telemetry thread so `Arc<SeparatedTrack>` / `Arc<BeatGrid>`
    /// returned by the RT thread are continuously freed off the audio callback.
    #[must_use]
    pub fn poll_and_drain_telemetry(&self) -> AudioTelemetry {
        self.poll_and_drain_telemetry_with_count().0
    }

    /// Same as [`Self::poll_and_drain_telemetry`], also returning how many retired
    /// heap resources were drained and dropped off the RT thread.
    #[must_use]
    pub fn poll_and_drain_telemetry_with_count(&self) -> (AudioTelemetry, usize) {
        if let Some(proc_mtx) = &self.headless_processor
            && let Ok(mut proc) = proc_mtx.lock()
        {
            proc.render_interleaved(&mut []);
        }
        if let Ok(mut mixer) = self.mixer.lock() {
            let drained = mixer.drain_retired();
            let snapshot = mixer.poll_telemetry();
            (snapshot, drained)
        } else {
            (AudioTelemetry::default(), 0)
        }
    }

    /// Start or pause lock-free real-time playback.
    pub fn set_playing(&self, playing: bool) -> Result<(), CoreError> {
        self.tick_headless_processor()?;
        let mut mixer = lock_mutex(&self.mixer, "mixer")?;
        mixer.set_playing(playing)
    }

    /// Seek playback playhead to `frame` (clamped by the RT mixer to the loaded track length).
    pub fn seek_frame(&self, frame: u64) -> Result<(), CoreError> {
        let target = usize::try_from(frame).unwrap_or(usize::MAX);
        self.tick_headless_processor()?;
        let mut mixer = lock_mutex(&self.mixer, "mixer")?;
        mixer.seek_frame(target)
    }

    /// Update gain (`0.0..=2.0`), mute, and solo for one stem channel.
    pub fn set_stem_state(
        &self,
        stem: StemKind,
        gain: f32,
        mute: bool,
        solo: bool,
    ) -> Result<(), CoreError> {
        if !gain.is_finite() {
            return Err(CoreError::InvalidAudio(format!(
                "stem gain must be finite, got {gain}"
            )));
        }
        let state = StemChannelState {
            gain: gain.clamp(MIN_GAIN, MAX_GAIN),
            mute,
            solo,
        };
        let mut session = lock_mutex(&self.session, "session")?;
        self.tick_headless_processor()?;
        {
            let mut mixer = lock_mutex(&self.mixer, "mixer")?;
            mixer.set_stem_state(stem, state)?;
        }
        session.stem_states[stem.index()] = state;
        Ok(())
    }

    /// Update master output gain (`0.0..=2.0`).
    pub fn set_master_gain(&self, gain: f32) -> Result<(), CoreError> {
        if !gain.is_finite() {
            return Err(CoreError::InvalidAudio(format!(
                "master gain must be finite, got {gain}"
            )));
        }
        let clamped = gain.clamp(MIN_GAIN, MAX_GAIN);
        let mut session = lock_mutex(&self.session, "session")?;
        self.tick_headless_processor()?;
        {
            let mut mixer = lock_mutex(&self.mixer, "mixer")?;
            mixer.set_master_gain(clamped)?;
        }
        session.master_gain = clamped;
        Ok(())
    }

    /// Update playback speed ratio (`0.50..=1.50`).
    pub fn set_speed(&self, speed: f64) -> Result<(), CoreError> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(CoreError::InvalidAudio(format!(
                "playback speed must be finite and positive, got {speed}"
            )));
        }
        let clamped = speed.clamp(MIN_SPEED, MAX_SPEED);
        let mut session = lock_mutex(&self.session, "session")?;
        self.tick_headless_processor()?;
        {
            let mut mixer = lock_mutex(&self.mixer, "mixer")?;
            mixer.set_speed(clamped)?;
        }
        session.current_speed = clamped;
        Ok(())
    }

    /// Update pitch transposition in semitones (`-6.0..=+6.0`).
    pub fn set_pitch_semitones(&self, semitones: f32) -> Result<(), CoreError> {
        if !semitones.is_finite() {
            return Err(CoreError::InvalidAudio(format!(
                "pitch_semitones must be finite, got {semitones}"
            )));
        }
        let clamped = semitones.clamp(MIN_PITCH_ST, MAX_PITCH_ST);
        let mut session = lock_mutex(&self.session, "session")?;
        self.tick_headless_processor()?;
        {
            let mut mixer = lock_mutex(&self.mixer, "mixer")?;
            mixer.set_pitch_semitones(clamped)?;
        }
        session.current_pitch_semitones = clamped;
        Ok(())
    }

    /// Toggle whether the `Drums` stem is pitch-transposed alongside harmonic stems (default `false`).
    pub fn set_transpose_drums(&self, transpose: bool) -> Result<(), CoreError> {
        let mut session = lock_mutex(&self.session, "session")?;
        self.tick_headless_processor()?;
        {
            let mut mixer = lock_mutex(&self.mixer, "mixer")?;
            mixer.set_transpose_drums(transpose)?;
        }
        session.transpose_drums = transpose;
        Ok(())
    }

    /// Toggle vocal formant preservation during pitch transposition (default `true`).
    pub fn set_vocal_formant_preserve(&self, preserve: bool) -> Result<(), CoreError> {
        let mut session = lock_mutex(&self.session, "session")?;
        self.tick_headless_processor()?;
        {
            let mut mixer = lock_mutex(&self.mixer, "mixer")?;
            mixer.set_vocal_formant_preserve(preserve)?;
        }
        session.vocal_formant_preserve = preserve;
        Ok(())
    }

    /// Configure the A–B loop region in source track frames.
    pub fn set_loop_region(
        &self,
        enabled: bool,
        start_frame: u64,
        end_frame: u64,
    ) -> Result<(), CoreError> {
        let start = usize::try_from(start_frame).unwrap_or(usize::MAX);
        let end = usize::try_from(end_frame).unwrap_or(usize::MAX);
        if enabled && end <= start {
            return Err(CoreError::InvalidAudio(format!(
                "enabled loop requires end_frame ({end}) > start_frame ({start})"
            )));
        }

        let region = LoopRegion {
            enabled,
            start_frame: start,
            end_frame: end,
        };
        let mut session = lock_mutex(&self.session, "session")?;
        self.tick_headless_processor()?;
        {
            let mut mixer = lock_mutex(&self.mixer, "mixer")?;
            mixer.set_loop(region)?;
        }
        session.loop_region = region;
        Ok(())
    }

    /// Configure the beat-grid metronome enabled flag and gain (`0.0..=2.0`).
    pub fn set_metronome(&self, enabled: bool, gain: f32) -> Result<(), CoreError> {
        if !gain.is_finite() {
            return Err(CoreError::InvalidAudio(format!(
                "metronome gain must be finite, got {gain}"
            )));
        }
        let clamped = gain.clamp(MIN_GAIN, MAX_GAIN);
        let mut session = lock_mutex(&self.session, "session")?;
        self.tick_headless_processor()?;
        {
            let mut mixer = lock_mutex(&self.mixer, "mixer")?;
            mixer.set_metronome(enabled, clamped)?;
        }
        session.metronome = (enabled, clamped);
        Ok(())
    }

    /// Apply a non-destructive manual musician override to chord `index` and return
    /// the updated base-key chord track (`user_edited = true` on overridden slots).
    pub fn apply_chord_override(
        &self,
        index: usize,
        root: Option<PitchClass>,
        quality: ChordQuality,
        bass: Option<PitchClass>,
    ) -> Result<Vec<ChordEvent>, CoreError> {
        let mut session = lock_mutex(&self.session, "session")?;
        let sheet = session
            .chord_sheet
            .as_mut()
            .ok_or_else(|| CoreError::InvalidAudio("no chord sheet loaded".to_owned()))?;
        sheet.apply_override(index, root, quality, bass)?;
        Ok(sheet.effective_chords(0))
    }

    /// Revert any manual override on chord `index`, restoring the detected chord.
    pub fn revert_chord_override(&self, index: usize) -> Result<Vec<ChordEvent>, CoreError> {
        let mut session = lock_mutex(&self.session, "session")?;
        let sheet = session
            .chord_sheet
            .as_mut()
            .ok_or_else(|| CoreError::InvalidAudio("no chord sheet loaded".to_owned()))?;
        sheet.revert_override(index)?;
        Ok(sheet.effective_chords(0))
    }

    /// Render the currently loaded track offline using an atomic snapshot of the active
    /// mixer settings (stem gain/mute/solo, master gain, speed, pitch, drums lock, vocal
    /// formant preservation, and optional A–B loop slice) and encode it to WAV or FLAC.
    pub fn export_audio(&self, request: &ExportRequestDto) -> Result<String, CoreError> {
        let out_path = validate_export_path(&request.output_path, request.format)?;

        let (track, config) = {
            let session = lock_mutex(&self.session, "session")?;
            let track = session
                .current_track
                .as_ref()
                .map(Arc::clone)
                .ok_or_else(|| CoreError::InvalidAudio("no track loaded to export".to_owned()))?;

            let loop_region = if request.include_loop_only {
                if session.loop_region.end_frame <= session.loop_region.start_frame {
                    return Err(CoreError::InvalidAudio(
                        "loop-only export requested without a valid A–B loop range".to_owned(),
                    ));
                }
                Some(LoopRegion {
                    enabled: true,
                    start_frame: session.loop_region.start_frame,
                    end_frame: session.loop_region.end_frame,
                })
            } else {
                None
            };

            let config = ExportMixConfig {
                stems: session.stem_states,
                master_gain: session.master_gain,
                speed: session.current_speed,
                pitch_semitones: session.current_pitch_semitones,
                transpose_drums: session.transpose_drums,
                vocal_formant_preserve: session.vocal_formant_preserve,
                loop_region,
            };
            (track, config)
        };

        match request.target {
            ExportTargetDto::Mix => export_mix_to_file(&track, &config, &out_path, request.format)?,
            ExportTargetDto::Drums => export_single_stem_to_file(
                &track,
                StemKind::Drums,
                &config,
                &out_path,
                request.format,
            )?,
            ExportTargetDto::Bass => export_single_stem_to_file(
                &track,
                StemKind::Bass,
                &config,
                &out_path,
                request.format,
            )?,
            ExportTargetDto::Other => export_single_stem_to_file(
                &track,
                StemKind::Other,
                &config,
                &out_path,
                request.format,
            )?,
            ExportTargetDto::Vocals => export_single_stem_to_file(
                &track,
                StemKind::Vocals,
                &config,
                &out_path,
                request.format,
            )?,
        }

        Ok(out_path.to_string_lossy().into_owned())
    }
}

fn run_separator_stage<S: StemSeparator>(
    separator: &mut S,
    input_44k: &StereoBuffer,
    cancel: &AtomicBool,
    on_progress: &mut dyn FnMut(PipelineProgressEvent),
) -> Result<[StereoBuffer; 4], CoreError> {
    let mut map_progress = |p: SeparationProgress| {
        let event = match p.stage {
            SeparationStage::DownloadingModel => PipelineProgressEvent {
                stage: "downloading".to_owned(),
                percent: 18.0,
                completed_chunks: p.completed_chunks,
                total_chunks: p.total_chunks,
                message: "Downloading HTDemucs ONNX weights...".to_owned(),
            },
            SeparationStage::LoadingSession => PipelineProgressEvent {
                stage: "loadingModel".to_owned(),
                percent: 25.0,
                completed_chunks: p.completed_chunks,
                total_chunks: p.total_chunks,
                message: "Loading HTDemucs ONNX session...".to_owned(),
            },
            SeparationStage::InferringChunks => {
                let frac = if p.total_chunks > 0 {
                    (p.completed_chunks as f32 / p.total_chunks as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                PipelineProgressEvent {
                    stage: "separating".to_owned(),
                    percent: 30.0 + frac * 45.0,
                    completed_chunks: p.completed_chunks,
                    total_chunks: p.total_chunks,
                    message: format!(
                        "Separating stems ({}/{} chunks)...",
                        p.completed_chunks, p.total_chunks
                    ),
                }
            }
            SeparationStage::Finalizing => PipelineProgressEvent {
                stage: "separating".to_owned(),
                percent: 75.0,
                completed_chunks: p.completed_chunks,
                total_chunks: p.total_chunks,
                message: "Finalizing separated stems...".to_owned(),
            },
        };
        on_progress(event);
    };

    separator.separate(input_44k, cancel, &mut map_progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dto_serde_matches_frontend_camel_case_contract() {
        let status = ModelStatusDto {
            cached: true,
            model_name: "HTDemucs".to_owned(),
            expected_bytes: 165_612_636,
            cache_path: "/tmp/model.onnx".to_owned(),
            license_notice: "MIT".to_owned(),
            memory_profile: "Balanced".to_owned(),
            audio_ready: true,
            device_sample_rate: 48_000,
        };
        let status_json = serde_json::to_value(&status).unwrap();
        assert_eq!(status_json["modelName"], "HTDemucs");
        assert_eq!(status_json["expectedBytes"], 165_612_636);
        assert_eq!(status_json["cachePath"], "/tmp/model.onnx");
        assert_eq!(status_json["licenseNotice"], "MIT");
        assert_eq!(status_json["memoryProfile"], "Balanced");
        assert_eq!(status_json["audioReady"], true);
        assert_eq!(status_json["deviceSampleRate"], 48_000);

        let req_json = serde_json::json!({
            "outputPath": "/tmp/out.flac",
            "format": "Flac16",
            "target": "bass",
            "includeLoopOnly": true
        });
        let parsed: ExportRequestDto = serde_json::from_value(req_json).unwrap();
        assert_eq!(parsed.output_path, "/tmp/out.flac");
        assert_eq!(parsed.format, ExportFormat::Flac16);
        assert_eq!(parsed.target, ExportTargetDto::Bass);
        assert!(parsed.include_loop_only);
    }
}
