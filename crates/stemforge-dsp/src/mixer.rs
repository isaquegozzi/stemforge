//! Lock-free real-time 4-stem audio mixer (`MixerProcessor` + `MixerHandle`).
//!
//! Architecture:
//! - Control thread owns [`MixerHandle`]; audio callback thread owns [`MixerProcessor`].
//! - Commands flow over an SPSC `rtrb` queue (`AudioCommand`).
//! - Replaced `Arc<SeparatedTrack>` and `Arc<BeatGrid>` are NEVER dropped on the audio thread;
//!   they are pushed onto a dedicated SPSC `rtrb` garbage-return queue (`RetiredResource`) and
//!   dropped off-thread via [`MixerHandle::drain_retired`]. If both the retired queue and
//!   staging slots are full, `drain_commands` uses wait-free `peek()` backpressure so an `Arc`
//!   is never popped and dropped on the RT thread.
//! - Lock-free SeqLock atomics publish tear-free [`AudioTelemetry`] snapshots without allocations
//!   or blocking locks.
//! - Metronome triggering and telemetry playhead compensate for Signalsmith Stretch's
//!   `input_latency + output_latency * effective_rate` delay so clicks and UI playhead align
//!   with the audible stretched audio at every playback speed.

use crate::metronome::MetronomeSynth;
use rtrb::{Consumer, Producer, RingBuffer};
use std::cell::Cell;
use std::f32::consts::PI;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};
use stemforge_core::{
    AudioCommand, AudioTelemetry, BeatGrid, CoreError, LoopRegion, RetiredResource, SeparatedTrack,
    StemChannelState, StemKind,
};
use stemforge_stretch::Stretcher;

/// Maximum internal processing sub-block length (frames) for zero-allocation RT rendering.
pub const MAX_SUB_BLOCK: usize = 512;
/// Default SPSC command queue capacity (`MixerHandle` -> `MixerProcessor`).
pub const DEFAULT_COMMAND_CAPACITY: usize = 256;
/// Default SPSC retired-resource queue capacity (`MixerProcessor` -> `MixerHandle`).
/// Sized `>= DEFAULT_COMMAND_CAPACITY` so a full command burst can retire without stalling.
pub const DEFAULT_RETIRED_CAPACITY: usize = 256;

const RAMP_MS: f64 = 5.0;
const XFADE_MS: f64 = 5.0;
const RETIRED_OVERFLOW_CAP: usize = 8;

const MIN_SPEED: f64 = 0.50;
const MAX_SPEED: f64 = 1.50;
const MIN_PITCH_ST: f32 = -6.0;
const MAX_PITCH_ST: f32 = 6.0;
const MIN_GAIN: f32 = 0.0;
const MAX_GAIN: f32 = 2.0;

#[inline]
fn sanitize_rt(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

/// Linear per-sample gain smoother (~5 ms) that reaches exact target with zero denormals.
#[derive(Debug, Clone, Copy)]
struct GainSmoother {
    current: f32,
    target: f32,
    step: f32,
    remaining: usize,
    ramp_samples: usize,
}

impl GainSmoother {
    fn new(initial: f32, ramp_samples: usize) -> Self {
        let clamped = if initial.is_finite() { initial } else { 0.0 };
        Self {
            current: clamped,
            target: clamped,
            step: 0.0,
            remaining: 0,
            ramp_samples: ramp_samples.max(1),
        }
    }

    fn set_target(&mut self, target: f32) {
        let clamped = if target.is_finite() { target } else { 0.0 };
        if (clamped - self.target).abs() > 1e-7 {
            self.target = clamped;
            self.remaining = self.ramp_samples;
            self.step = (clamped - self.current) / (self.remaining as f32);
        }
    }

    #[inline]
    fn current(&self) -> f32 {
        self.current
    }

    #[inline]
    fn next(&mut self) -> f32 {
        if self.remaining > 0 {
            self.remaining -= 1;
            if self.remaining == 0 {
                self.current = self.target;
            } else {
                self.current += self.step;
            }
        }
        self.current
    }
}

/// Lock-free SeqLock telemetry store shared between `MixerProcessor` (single writer),
/// `MixerHandle` (reader), and `AudioOutputHost` (atomic underrun counter).
pub(crate) struct SharedTelemetry {
    seq: AtomicU64,
    track_id: AtomicU64,
    playhead_frame: AtomicUsize,
    is_playing: AtomicBool,
    stem_peaks: [[AtomicU32; 2]; 4],
    master_peaks: [AtomicU32; 2],
    underrun_count: AtomicU64,
}

impl SharedTelemetry {
    fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            track_id: AtomicU64::new(0),
            playhead_frame: AtomicUsize::new(0),
            is_playing: AtomicBool::new(false),
            stem_peaks: [
                [AtomicU32::new(0), AtomicU32::new(0)],
                [AtomicU32::new(0), AtomicU32::new(0)],
                [AtomicU32::new(0), AtomicU32::new(0)],
                [AtomicU32::new(0), AtomicU32::new(0)],
            ],
            master_peaks: [AtomicU32::new(0), AtomicU32::new(0)],
            underrun_count: AtomicU64::new(0),
        }
    }

    /// Wait-free single-writer publish from the RT audio callback thread.
    fn publish(
        &self,
        track_id: u64,
        playhead_frame: usize,
        is_playing: bool,
        stem_peaks: [[f32; 2]; 4],
        master_peaks: [f32; 2],
    ) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);

        self.track_id.store(track_id, Ordering::Relaxed);
        self.playhead_frame.store(playhead_frame, Ordering::Relaxed);
        self.is_playing.store(is_playing, Ordering::Relaxed);
        for (dst, src) in self.stem_peaks.iter().zip(stem_peaks.iter()) {
            dst[0].store(src[0].to_bits(), Ordering::Relaxed);
            dst[1].store(src[1].to_bits(), Ordering::Relaxed);
        }
        self.master_peaks[0].store(master_peaks[0].to_bits(), Ordering::Relaxed);
        self.master_peaks[1].store(master_peaks[1].to_bits(), Ordering::Relaxed);

        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Lock-free tear-free snapshot read.
    ///
    /// Returns `Some(snapshot)` ONLY when `s1 == s2` (guaranteed consistent). If the
    /// writer stays continuously active past the spin + yield budget, returns `None` so
    /// callers can fall back to their cached last-known-good snapshot rather than
    /// exposing torn or zero-fabricated telemetry.
    fn try_read(&self) -> Option<AudioTelemetry> {
        const SPIN_ATTEMPTS: usize = 32;
        const TOTAL_ATTEMPTS: usize = 64;

        for attempt in 0..TOTAL_ATTEMPTS {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                if attempt < SPIN_ATTEMPTS {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
                continue;
            }

            let mut candidate = AudioTelemetry {
                track_id: self.track_id.load(Ordering::Relaxed),
                playhead_frame: self.playhead_frame.load(Ordering::Relaxed),
                is_playing: self.is_playing.load(Ordering::Relaxed),
                stem_peaks: [[0.0; 2]; 4],
                master_peaks: [0.0; 2],
                underrun_count: 0,
            };
            for (dst, src) in candidate.stem_peaks.iter_mut().zip(self.stem_peaks.iter()) {
                dst[0] = f32::from_bits(src[0].load(Ordering::Relaxed));
                dst[1] = f32::from_bits(src[1].load(Ordering::Relaxed));
            }
            candidate.master_peaks[0] =
                f32::from_bits(self.master_peaks[0].load(Ordering::Relaxed));
            candidate.master_peaks[1] =
                f32::from_bits(self.master_peaks[1].load(Ordering::Relaxed));

            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                candidate.underrun_count = self.underrun_count.load(Ordering::Relaxed);
                return Some(candidate);
            }

            if attempt < SPIN_ATTEMPTS {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }

        None
    }

    fn underrun_count(&self) -> u64 {
        self.underrun_count.load(Ordering::Relaxed)
    }

    pub(crate) fn increment_underruns(&self) {
        self.underrun_count.fetch_add(1, Ordering::Relaxed);
    }
}

/// Control/UI-thread handle to the lock-free real-time 4-stem mixer.
pub struct MixerHandle {
    output_sample_rate: u32,
    cmd_tx: Producer<AudioCommand>,
    retired_rx: Consumer<RetiredResource>,
    telemetry: Arc<SharedTelemetry>,
    last_telemetry: Cell<AudioTelemetry>,
}

impl MixerHandle {
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.output_sample_rate
    }

    /// Push a command to the RT audio processor without locking.
    pub fn send(&mut self, cmd: AudioCommand) -> Result<(), CoreError> {
        self.cmd_tx
            .push(cmd)
            .map_err(|_| CoreError::Dsp("audio command queue is full".to_owned()))
    }

    /// Non-allocating try-send returning the original command back on queue full.
    pub fn try_send(&mut self, cmd: AudioCommand) -> Result<(), AudioCommand> {
        self.cmd_tx.push(cmd).map_err(|e| match e {
            rtrb::PushError::Full(c) => c,
        })
    }

    /// Pop and drop all retired heap resources (`Arc<SeparatedTrack>`, `Arc<BeatGrid>`)
    /// returned by the RT thread so deallocation always executes off the audio callback.
    pub fn drain_retired(&mut self) -> usize {
        let mut count = 0usize;
        while let Ok(resource) = self.retired_rx.pop() {
            drop(resource);
            count += 1;
        }
        count
    }

    /// Read the latest consistent lock-free telemetry snapshot.
    ///
    /// Never returns torn data or fabricated zeros; if the SeqLock is briefly contended,
    /// returns the cached last-known-good snapshot with the latest atomic `underrun_count`.
    #[must_use]
    pub fn poll_telemetry(&self) -> AudioTelemetry {
        if let Some(fresh) = self.telemetry.try_read() {
            self.last_telemetry.set(fresh);
            fresh
        } else {
            let mut cached = self.last_telemetry.get();
            cached.underrun_count = self.telemetry.underrun_count();
            self.last_telemetry.set(cached);
            cached
        }
    }

    /// Convenience wrapper for [`AudioCommand::LoadTrack`].
    pub fn load_track(&mut self, track: Arc<SeparatedTrack>) -> Result<(), CoreError> {
        self.send(AudioCommand::LoadTrack(track))
    }

    /// Convenience wrapper for [`AudioCommand::SetPlaying`].
    pub fn set_playing(&mut self, playing: bool) -> Result<(), CoreError> {
        self.send(AudioCommand::SetPlaying(playing))
    }

    /// Convenience wrapper for [`AudioCommand::SeekFrame`].
    pub fn seek_frame(&mut self, frame: usize) -> Result<(), CoreError> {
        self.send(AudioCommand::SeekFrame(frame))
    }

    /// Convenience wrapper for [`AudioCommand::SetStemState`].
    pub fn set_stem_state(
        &mut self,
        stem: StemKind,
        state: StemChannelState,
    ) -> Result<(), CoreError> {
        self.send(AudioCommand::SetStemState { stem, state })
    }

    /// Convenience wrapper for [`AudioCommand::SetMasterGain`].
    pub fn set_master_gain(&mut self, gain: f32) -> Result<(), CoreError> {
        self.send(AudioCommand::SetMasterGain(gain))
    }

    /// Convenience wrapper for [`AudioCommand::SetSpeed`].
    pub fn set_speed(&mut self, speed: f64) -> Result<(), CoreError> {
        self.send(AudioCommand::SetSpeed(speed))
    }

    /// Convenience wrapper for [`AudioCommand::SetPitchSemitones`].
    pub fn set_pitch_semitones(&mut self, semitones: f32) -> Result<(), CoreError> {
        self.send(AudioCommand::SetPitchSemitones(semitones))
    }

    /// Convenience wrapper for [`AudioCommand::SetTransposeDrums`].
    pub fn set_transpose_drums(&mut self, transpose: bool) -> Result<(), CoreError> {
        self.send(AudioCommand::SetTransposeDrums(transpose))
    }

    /// Convenience wrapper for [`AudioCommand::SetVocalFormantPreserve`].
    pub fn set_vocal_formant_preserve(&mut self, preserve: bool) -> Result<(), CoreError> {
        self.send(AudioCommand::SetVocalFormantPreserve(preserve))
    }

    /// Convenience wrapper for [`AudioCommand::SetLoop`].
    pub fn set_loop(&mut self, region: LoopRegion) -> Result<(), CoreError> {
        self.send(AudioCommand::SetLoop(region))
    }

    /// Convenience wrapper for [`AudioCommand::SetBeatGrid`].
    pub fn set_beat_grid(&mut self, grid: Arc<BeatGrid>) -> Result<(), CoreError> {
        self.send(AudioCommand::SetBeatGrid(grid))
    }

    /// Convenience wrapper for [`AudioCommand::SetMetronome`].
    pub fn set_metronome(&mut self, enabled: bool, gain: f32) -> Result<(), CoreError> {
        self.send(AudioCommand::SetMetronome { enabled, gain })
    }
}

/// Real-time audio-thread 4-stem processor.
///
/// All scratch buffers, 4 independent stereo Signalsmith Stretchers, and lock-free
/// ring buffers are allocated once in [`MixerProcessor::new`]. Subsequent calls to
/// [`MixerProcessor::render_interleaved`] perform zero heap allocations, zero heap
/// deallocations, zero locks, and zero panics.
pub struct MixerProcessor {
    output_sample_rate: u32,
    cmd_rx: Consumer<AudioCommand>,
    retired_tx: Producer<RetiredResource>,
    retired_overflow: [Option<RetiredResource>; RETIRED_OVERFLOW_CAP],
    telemetry: Arc<SharedTelemetry>,

    stretchers: [Stretcher; 4],
    seek_len: usize,
    input_latency: usize,
    output_latency: usize,

    track: Option<Arc<SeparatedTrack>>,
    beat_grid: Option<Arc<BeatGrid>>,
    metronome: MetronomeSynth,

    is_playing: bool,
    /// Input feed cursor in source track frames (leads audible playhead by stretcher latency).
    feed_frame: f64,
    src_cursor: usize,
    /// Start frame of the current linear playback segment (used to clamp warmup telemetry/clicks).
    seek_origin_frame: f64,
    /// Anchor frame inside `[loop_start, loop_end)` when loop playback started.
    loop_anchor_frame: f64,
    /// Cumulative input-equivalent frames fed since last reset/seek.
    fed_since_seek: f64,
    /// Monotonic guard preventing duplicate metronome clicks on live speed increases.
    last_audible_frame: Option<f64>,
    last_loop_unwrapped: Option<f64>,

    speed: f64,
    pitch_semitones: f32,
    transpose_drums: bool,
    vocal_formant_preserve: bool,
    loop_region: LoopRegion,

    stem_states: [StemChannelState; 4],
    stem_gains: [GainSmoother; 4],
    master_gain: GainSmoother,

    // Pre-allocated RT scratch buffers (never resized after construction)
    stem_out_l: [Vec<f32>; 4],
    stem_out_r: [Vec<f32>; 4],
    mix_l: Vec<f32>,
    mix_r: Vec<f32>,
    zero_preroll: Vec<f32>,
    tail_in_l: Vec<f32>,
    tail_in_r: Vec<f32>,

    // Click-free loop/seek crossfade state (~5 ms raised cosine)
    xfade_nominal_len: usize,
    xfade_tail_l: Vec<f32>,
    xfade_tail_r: Vec<f32>,
    xfade_len: usize,
    xfade_pos: usize,
}

// Compile-time check ensuring both halves can safely move across threads.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<MixerProcessor>();
    assert_send::<MixerHandle>();
};

/// Create a linked `(MixerProcessor, MixerHandle)` pair at `output_sample_rate` Hz.
pub fn create_mixer(output_sample_rate: u32) -> Result<(MixerProcessor, MixerHandle), CoreError> {
    MixerProcessor::new(output_sample_rate)
}

impl MixerProcessor {
    /// Construct a new lock-free 4-stem RT mixer pair at `output_sample_rate` Hz.
    pub fn new(output_sample_rate: u32) -> Result<(Self, MixerHandle), CoreError> {
        if output_sample_rate == 0 {
            return Err(CoreError::InvalidAudio(
                "output_sample_rate must be greater than zero".to_owned(),
            ));
        }

        let sr_f = output_sample_rate as f32;
        let stretchers = [
            Stretcher::preset_default(2, sr_f, true, Some(100))
                .map_err(|e| CoreError::Dsp(format!("drums stretcher init failed: {e}")))?,
            Stretcher::preset_default(2, sr_f, true, Some(101))
                .map_err(|e| CoreError::Dsp(format!("bass stretcher init failed: {e}")))?,
            Stretcher::preset_default(2, sr_f, true, Some(102))
                .map_err(|e| CoreError::Dsp(format!("other stretcher init failed: {e}")))?,
            Stretcher::preset_default(2, sr_f, true, Some(103))
                .map_err(|e| CoreError::Dsp(format!("vocals stretcher init failed: {e}")))?,
        ];

        let seek_len = stretchers[0].seek_length().max(1);
        let input_latency = stretchers[0].input_latency();
        let output_latency = stretchers[0].output_latency();
        let max_in_scratch = seek_len.max(MAX_SUB_BLOCK * 16 + 4);

        let ramp_samples = ((RAMP_MS / 1000.0) * f64::from(output_sample_rate))
            .round()
            .max(1.0) as usize;
        let xfade_nominal_len = (((XFADE_MS / 1000.0) * f64::from(output_sample_rate)).round()
            as usize)
            .clamp(16, MAX_SUB_BLOCK);

        let (cmd_tx, cmd_rx) = RingBuffer::<AudioCommand>::new(DEFAULT_COMMAND_CAPACITY);
        let (retired_tx, retired_rx) = RingBuffer::<RetiredResource>::new(DEFAULT_RETIRED_CAPACITY);
        let telemetry = Arc::new(SharedTelemetry::new());

        let mut processor = Self {
            output_sample_rate,
            cmd_rx,
            retired_tx,
            retired_overflow: std::array::from_fn(|_| None),
            telemetry: Arc::clone(&telemetry),

            stretchers,
            seek_len,
            input_latency,
            output_latency,

            track: None,
            beat_grid: None,
            metronome: MetronomeSynth::new(output_sample_rate),

            is_playing: false,
            feed_frame: 0.0,
            src_cursor: 0,
            seek_origin_frame: 0.0,
            loop_anchor_frame: 0.0,
            fed_since_seek: 0.0,
            last_audible_frame: None,
            last_loop_unwrapped: None,

            speed: 1.0,
            pitch_semitones: 0.0,
            transpose_drums: false,
            vocal_formant_preserve: true,
            loop_region: LoopRegion::default(),

            stem_states: [StemChannelState::default(); 4],
            stem_gains: [
                GainSmoother::new(1.0, ramp_samples),
                GainSmoother::new(1.0, ramp_samples),
                GainSmoother::new(1.0, ramp_samples),
                GainSmoother::new(1.0, ramp_samples),
            ],
            master_gain: GainSmoother::new(1.0, ramp_samples),

            stem_out_l: [
                vec![0.0_f32; MAX_SUB_BLOCK],
                vec![0.0_f32; MAX_SUB_BLOCK],
                vec![0.0_f32; MAX_SUB_BLOCK],
                vec![0.0_f32; MAX_SUB_BLOCK],
            ],
            stem_out_r: [
                vec![0.0_f32; MAX_SUB_BLOCK],
                vec![0.0_f32; MAX_SUB_BLOCK],
                vec![0.0_f32; MAX_SUB_BLOCK],
                vec![0.0_f32; MAX_SUB_BLOCK],
            ],
            mix_l: vec![0.0_f32; MAX_SUB_BLOCK],
            mix_r: vec![0.0_f32; MAX_SUB_BLOCK],
            zero_preroll: vec![0.0_f32; max_in_scratch],
            tail_in_l: vec![0.0_f32; max_in_scratch],
            tail_in_r: vec![0.0_f32; max_in_scratch],

            xfade_nominal_len,
            xfade_tail_l: vec![0.0_f32; xfade_nominal_len],
            xfade_tail_r: vec![0.0_f32; xfade_nominal_len],
            xfade_len: 0,
            xfade_pos: 0,
        };
        processor.apply_stretcher_params();

        let handle = MixerHandle {
            output_sample_rate,
            cmd_tx,
            retired_rx,
            telemetry,
            last_telemetry: Cell::new(AudioTelemetry::default()),
        };
        Ok((processor, handle))
    }

    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.output_sample_rate
    }

    /// Stretcher analysis latency in input frames.
    #[must_use]
    pub const fn input_latency(&self) -> usize {
        self.input_latency
    }

    /// Stretcher synthesis + split-computation latency in output frames.
    #[must_use]
    pub const fn output_latency(&self) -> usize {
        self.output_latency
    }

    pub(crate) fn shared_telemetry(&self) -> Arc<SharedTelemetry> {
        Arc::clone(&self.telemetry)
    }

    fn flush_retired_overflow(&mut self) {
        for slot in &mut self.retired_overflow {
            if let Some(res) = slot.take()
                && let Err(rtrb::PushError::Full(back)) = self.retired_tx.push(res)
            {
                *slot = Some(back);
                break;
            }
        }
    }

    #[inline]
    fn has_retire_capacity(&self) -> bool {
        !self.retired_tx.is_full() || self.retired_overflow.iter().any(Option::is_none)
    }

    /// Push a replaced heap-owning resource onto the garbage-return queue so it is
    /// NEVER dropped on the audio callback thread.
    fn retire_resource(&mut self, resource: RetiredResource) {
        self.flush_retired_overflow();
        if let Err(rtrb::PushError::Full(res)) = self.retired_tx.push(resource) {
            for slot in &mut self.retired_overflow {
                if slot.is_none() {
                    *slot = Some(res);
                    return;
                }
            }
            debug_assert!(
                false,
                "retire_resource called without available capacity despite peek() guard"
            );
        }
    }

    fn sr_ratio(&self) -> f64 {
        match self.track.as_ref() {
            Some(track) if track.sample_rate() != self.output_sample_rate => {
                f64::from(track.sample_rate()) / f64::from(self.output_sample_rate)
            }
            _ => 1.0,
        }
    }

    fn effective_rate(&self) -> f64 {
        (self.speed * self.sr_ratio()).clamp(0.0625, 16.0)
    }

    /// Total stretcher pipeline delay expressed in source-track frames:
    /// `input_latency + output_latency * effective_rate`.
    fn latency_in_frames(&self, effective_rate: f64) -> f64 {
        (self.input_latency as f64) + (self.output_latency as f64) * effective_rate
    }

    fn active_loop_bounds(&self, total_frames: usize) -> Option<(usize, usize)> {
        if self.loop_region.enabled {
            let ls = self.loop_region.start_frame.min(total_frames);
            let le = self.loop_region.end_frame.min(total_frames);
            if le > ls {
                return Some((ls, le));
            }
        }
        None
    }

    fn current_audible_frame_f64(&self) -> f64 {
        let Some(track) = self.track.as_ref() else {
            return 0.0;
        };
        let total = track.frames();
        if total == 0 {
            return 0.0;
        }
        let lat = self.latency_in_frames(self.effective_rate());
        if let Some((ls, le)) = self.active_loop_bounds(total) {
            let ls_f = ls as f64;
            let loop_len_f = (le - ls) as f64;
            if self.fed_since_seek < lat {
                self.loop_anchor_frame.clamp(ls_f, (le - 1) as f64)
            } else {
                let unwrapped = (self.loop_anchor_frame - ls_f) + self.fed_since_seek - lat;
                ls_f + unwrapped.rem_euclid(loop_len_f)
            }
        } else {
            (self.feed_frame - lat).clamp(self.seek_origin_frame, total as f64)
        }
    }

    fn apply_stretcher_params(&mut self) {
        let sr_f = self.output_sample_rate as f32;
        let tonality_limit = (8000.0 / sr_f).clamp(0.0, 0.5);
        let sr_ratio = self.sr_ratio();
        let sr_pitch_st = if (sr_ratio - 1.0).abs() > 1e-9 {
            (12.0 * sr_ratio.log2()) as f32
        } else {
            0.0
        };

        let harmonic_st = self.pitch_semitones + sr_pitch_st;
        let drums_st = if self.transpose_drums {
            harmonic_st
        } else {
            sr_pitch_st
        };
        let drums_limit = if drums_st.abs() > 1e-6 {
            tonality_limit
        } else {
            0.0
        };

        self.stretchers[StemKind::Drums.index()].set_transpose_semitones(drums_st, drums_limit);
        self.stretchers[StemKind::Bass.index()]
            .set_transpose_semitones(harmonic_st, tonality_limit);
        self.stretchers[StemKind::Other.index()]
            .set_transpose_semitones(harmonic_st, tonality_limit);

        let vocals = &mut self.stretchers[StemKind::Vocals.index()];
        vocals.set_transpose_semitones(harmonic_st, tonality_limit);
        vocals.set_formant_semitones(0.0, self.vocal_formant_preserve);
        vocals.set_formant_base_hz(220.0, sr_f);
    }

    fn recompute_stem_gain_targets(&mut self) {
        let any_solo = self.stem_states.iter().any(|s| s.solo);
        for (state, smoother) in self.stem_states.iter().zip(self.stem_gains.iter_mut()) {
            let active = if any_solo {
                state.solo && !state.mute
            } else {
                !state.mute
            };
            let g = if active && state.gain.is_finite() {
                state.gain.clamp(MIN_GAIN, MAX_GAIN)
            } else {
                0.0
            };
            smoother.set_target(g);
        }
    }

    fn capture_xfade_tail(&mut self, effective_rate: f64) {
        let len = self.xfade_nominal_len;
        self.xfade_tail_l[..len].fill(0.0);
        self.xfade_tail_r[..len].fill(0.0);

        let cont_in = (((len as f64) * effective_rate).round().max(1.0) as usize)
            .min(self.zero_preroll.len());
        let src_start = self.src_cursor;
        let src_end = src_start.saturating_add(cont_in);

        for kind in StemKind::ALL {
            let s = kind.index();
            let gain = self.stem_gains[s].current();
            let out_l = &mut self.stem_out_l[s][..len];
            let out_r = &mut self.stem_out_r[s][..len];
            out_l.fill(0.0);
            out_r.fill(0.0);

            let (in_l, in_r) = match self.track.as_ref() {
                Some(track) => {
                    let stem = track.stem(kind);
                    match (
                        stem.left().get(src_start..src_end),
                        stem.right().get(src_start..src_end),
                    ) {
                        (Some(l), Some(r)) => (l, r),
                        _ => (&self.zero_preroll[..cont_in], &self.zero_preroll[..cont_in]),
                    }
                }
                None => (&self.zero_preroll[..cont_in], &self.zero_preroll[..cont_in]),
            };

            // Use `process_stereo_planar` rather than `flush_stereo_planar` so
            // `split_computation = true` continues seamlessly from `stashedOutput`
            // with zero boundary discontinuity.
            let _ = self.stretchers[s].process_stereo_planar(in_l, in_r, out_l, out_r);
            for i in 0..len {
                self.xfade_tail_l[i] += sanitize_rt(out_l[i]) * gain;
                self.xfade_tail_r[i] += sanitize_rt(out_r[i]) * gain;
            }
        }
        self.xfade_len = len;
        self.xfade_pos = 0;
    }

    fn seek_stretchers_to(&mut self, target_frame: usize, effective_rate: f64) {
        let Some(track) = self.track.as_ref() else {
            return;
        };
        let total_frames = track.frames();
        let clamped_target = target_frame.min(total_frames);
        let seek_len = self.seek_len.min(self.zero_preroll.len());
        let rate = effective_rate.clamp(0.0625, 16.0);

        for kind in StemKind::ALL {
            let idx = kind.index();
            let stem = track.stem(kind);
            if clamped_target > 0 {
                let start = clamped_target.saturating_sub(seek_len);
                if let (Some(in_l), Some(in_r)) = (
                    stem.left().get(start..clamped_target),
                    stem.right().get(start..clamped_target),
                ) {
                    let _ = self.stretchers[idx].seek_stereo_planar(in_l, in_r, rate);
                }
            } else if seek_len > 0 {
                let zeros = &self.zero_preroll[..seek_len];
                let _ = self.stretchers[idx].seek_stereo_planar(zeros, zeros, rate);
            }
        }
    }

    fn perform_loop_wrap(&mut self, loop_start: usize, effective_rate: f64) {
        self.capture_xfade_tail(effective_rate);
        self.seek_stretchers_to(loop_start, effective_rate);
        self.feed_frame = loop_start as f64;
        self.src_cursor = loop_start;
    }

    fn sync_loop_state_on_enable(&mut self, prev_audible: f64) {
        let Some(track) = self.track.as_ref() else {
            return;
        };
        let total = track.frames();
        let Some((ls, le)) = self.active_loop_bounds(total) else {
            return;
        };
        let ls_f = ls as f64;
        let le_f = le as f64;
        let rate = self.effective_rate();
        let lat = self.latency_in_frames(rate);

        if self.feed_frame < ls_f || self.feed_frame >= le_f {
            if self.is_playing {
                self.perform_loop_wrap(ls, rate);
            } else {
                for s in &mut self.stretchers {
                    s.reset();
                }
                self.seek_stretchers_to(ls, rate);
                self.feed_frame = ls_f;
                self.src_cursor = ls;
                self.xfade_len = 0;
                self.xfade_pos = 0;
            }
            self.seek_origin_frame = ls_f;
            self.loop_anchor_frame = ls_f;
            self.fed_since_seek = 0.0;
            self.last_audible_frame = None;
            self.last_loop_unwrapped = None;
        } else if self.is_playing && prev_audible >= ls_f && prev_audible < le_f {
            // Smoothly continue audible timeline inside the newly enabled loop without jumping.
            self.loop_anchor_frame = prev_audible;
            self.fed_since_seek = lat;
            self.last_loop_unwrapped = Some(prev_audible - ls_f);
        } else {
            self.loop_anchor_frame = ls_f;
            self.fed_since_seek = (self.feed_frame - ls_f).max(0.0);
            self.last_loop_unwrapped = None;
        }
    }

    fn drain_commands(&mut self) {
        loop {
            self.flush_retired_overflow();

            // Wait-free backpressure: NEVER pop a resource-replacing command when no
            // retired-queue slot is free, guaranteeing zero RT heap deallocations.
            let needs_retire = match self.cmd_rx.peek() {
                Ok(AudioCommand::LoadTrack(_)) => self.track.is_some(),
                Ok(AudioCommand::SetBeatGrid(_)) => self.beat_grid.is_some(),
                Ok(_) => false,
                Err(_) => break,
            };
            if needs_retire && !self.has_retire_capacity() {
                break;
            }

            let Ok(cmd) = self.cmd_rx.pop() else {
                break;
            };

            match cmd {
                AudioCommand::LoadTrack(new_track) => {
                    let old = self.track.replace(new_track);
                    if let Some(old_track) = old {
                        self.retire_resource(RetiredResource::Track(old_track));
                    }
                    self.feed_frame = 0.0;
                    self.src_cursor = 0;
                    self.seek_origin_frame = 0.0;
                    self.loop_anchor_frame = 0.0;
                    self.fed_since_seek = 0.0;
                    self.last_audible_frame = None;
                    self.last_loop_unwrapped = None;
                    self.xfade_len = 0;
                    self.xfade_pos = 0;
                    self.metronome.reset();
                    for s in &mut self.stretchers {
                        s.reset();
                    }
                    self.apply_stretcher_params();
                    self.sync_loop_state_on_enable(0.0);
                }
                AudioCommand::SetPlaying(playing) => {
                    let prev_aud = self.current_audible_frame_f64();
                    self.is_playing = playing;
                    if !playing {
                        self.metronome.reset();
                    } else if self.loop_region.enabled {
                        self.sync_loop_state_on_enable(prev_aud);
                    }
                }
                AudioCommand::SeekFrame(frame) => {
                    let target = match self.track.as_ref() {
                        Some(track) => frame.min(track.frames()),
                        None => frame,
                    };
                    let rate = self.effective_rate();
                    self.metronome.reset();
                    if self.is_playing && self.track.is_some() {
                        self.capture_xfade_tail(rate);
                        self.seek_stretchers_to(target, rate);
                    } else {
                        for s in &mut self.stretchers {
                            s.reset();
                        }
                        if self.track.is_some() {
                            self.seek_stretchers_to(target, rate);
                        }
                        self.xfade_len = 0;
                        self.xfade_pos = 0;
                    }
                    self.feed_frame = target as f64;
                    self.src_cursor = target;
                    self.seek_origin_frame = target as f64;
                    self.loop_anchor_frame = target as f64;
                    self.fed_since_seek = 0.0;
                    self.last_audible_frame = None;
                    self.last_loop_unwrapped = None;
                }
                AudioCommand::SetStemState { stem, state } => {
                    self.stem_states[stem.index()] = state;
                    self.recompute_stem_gain_targets();
                }
                AudioCommand::SetMasterGain(gain) => {
                    let clamped = if gain.is_finite() {
                        gain.clamp(MIN_GAIN, MAX_GAIN)
                    } else {
                        0.0
                    };
                    self.master_gain.set_target(clamped);
                }
                AudioCommand::SetSpeed(speed) => {
                    if speed.is_finite() && speed > 0.0 {
                        self.speed = speed.clamp(MIN_SPEED, MAX_SPEED);
                    }
                }
                AudioCommand::SetPitchSemitones(st) => {
                    if st.is_finite() {
                        self.pitch_semitones = st.clamp(MIN_PITCH_ST, MAX_PITCH_ST);
                        self.apply_stretcher_params();
                    }
                }
                AudioCommand::SetTransposeDrums(transpose) => {
                    self.transpose_drums = transpose;
                    self.apply_stretcher_params();
                }
                AudioCommand::SetVocalFormantPreserve(preserve) => {
                    self.vocal_formant_preserve = preserve;
                    self.apply_stretcher_params();
                }
                AudioCommand::SetLoop(region) => {
                    let prev_aud = self.current_audible_frame_f64();
                    let was_enabled = self.loop_region.enabled;
                    self.loop_region = region;
                    if region.enabled {
                        self.sync_loop_state_on_enable(prev_aud);
                    } else if was_enabled {
                        self.seek_origin_frame = 0.0;
                        self.last_audible_frame = Some(prev_aud);
                        self.last_loop_unwrapped = None;
                    }
                }
                AudioCommand::SetBeatGrid(new_grid) => {
                    let old = self.beat_grid.replace(new_grid);
                    if let Some(old_grid) = old {
                        self.retire_resource(RetiredResource::BeatGrid(old_grid));
                    }
                }
                AudioCommand::SetMetronome { enabled, gain } => {
                    self.metronome.set_gain(gain);
                    self.metronome.set_enabled(enabled);
                }
            }
        }
    }

    pub(crate) fn publish_telemetry(&self, stem_peaks: [[f32; 2]; 4], master_peaks: [f32; 2]) {
        let (track_id, playhead_frame) = match self.track.as_ref() {
            Some(track) => {
                let total = track.frames();
                let audible = self.current_audible_frame_f64();
                let mut frame = (audible.floor().max(0.0) as usize).min(total);
                if let Some((ls, le)) = self.active_loop_bounds(total) {
                    frame = frame.clamp(ls, le - 1);
                }
                (track.id(), frame)
            }
            None => (0, 0),
        };

        self.telemetry.publish(
            track_id,
            playhead_frame,
            self.is_playing,
            stem_peaks,
            master_peaks,
        );
    }

    fn render_metronome_linear(
        &mut self,
        sub_out: usize,
        prev_feed: f64,
        next_feed: f64,
        total_frames: usize,
        track_sr: u32,
        latency_in_frames: f64,
    ) {
        let inv_sr = 1.0 / f64::from(track_sr.max(1));
        let aud_prev = prev_feed - latency_in_frames;
        let aud_next = next_feed - latency_in_frames;
        let min_aud = self
            .seek_origin_frame
            .max(self.last_audible_frame.unwrap_or(self.seek_origin_frame));
        let total_f = total_frames as f64;

        if aud_next > min_aud && aud_prev < total_f {
            let clamped_next = aud_next.min(total_f);
            self.metronome.render_block_clamped(
                self.beat_grid.as_deref(),
                aud_prev * inv_sr,
                clamped_next * inv_sr,
                min_aud * inv_sr,
                &mut self.mix_l[..sub_out],
                &mut self.mix_r[..sub_out],
            );
            self.last_audible_frame = Some(clamped_next);
        } else {
            // Drain any ringing click tail without triggering premature negative-time beats.
            self.metronome.render_block(
                None,
                0.0,
                0.0,
                &mut self.mix_l[..sub_out],
                &mut self.mix_r[..sub_out],
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_metronome_looped(
        &mut self,
        sub_out: usize,
        prev_fed: f64,
        next_fed: f64,
        loop_start: usize,
        loop_end: usize,
        track_sr: u32,
        latency_in_frames: f64,
    ) {
        let ls_f = loop_start as f64;
        let loop_len_f = (loop_end - loop_start) as f64;
        if loop_len_f <= 0.0 || sub_out == 0 {
            return;
        }
        let inv_sr = 1.0 / f64::from(track_sr.max(1));
        let anchor_off = self.loop_anchor_frame - ls_f;
        let u_prev = anchor_off + prev_fed - latency_in_frames;
        let u_next = anchor_off + next_fed - latency_in_frames;
        let min_u = anchor_off.max(self.last_loop_unwrapped.unwrap_or(anchor_off));

        if u_next <= min_u {
            self.metronome.render_block(
                None,
                0.0,
                0.0,
                &mut self.mix_l[..sub_out],
                &mut self.mix_r[..sub_out],
            );
            return;
        }

        let span_u = (u_next - u_prev).max(1e-12);
        let active_start_u = u_prev.max(min_u);
        let k_start = (active_start_u / loop_len_f).floor() as i64;
        let k_end = ((u_next - 1e-9) / loop_len_f).floor() as i64;

        // Guard against degenerate 1-frame loops spanning many wraps in one sub-block.
        if k_end < k_start || (k_end - k_start) > 8 {
            self.metronome.render_block(
                None,
                0.0,
                0.0,
                &mut self.mix_l[..sub_out],
                &mut self.mix_r[..sub_out],
            );
            self.last_loop_unwrapped = Some(u_next);
            return;
        }

        for k in k_start..=k_end {
            let seg_base = (k as f64) * loop_len_f;
            let seg_end = seg_base + loop_len_f;

            let (s0, seg_t0) = if k == k_start {
                (0usize, (ls_f + (u_prev - seg_base)) * inv_sr)
            } else {
                let s = (((seg_base - u_prev) / span_u) * (sub_out as f64))
                    .round()
                    .clamp(0.0, sub_out as f64) as usize;
                (s, ls_f * inv_sr)
            };

            let (s1, seg_t1) = if k == k_end {
                (sub_out, (ls_f + (u_next - seg_base)) * inv_sr)
            } else {
                let s = (((seg_end - u_prev) / span_u) * (sub_out as f64))
                    .round()
                    .clamp(0.0, sub_out as f64) as usize;
                (s, (ls_f + loop_len_f) * inv_sr)
            };

            if s1 > s0 {
                let min_t = (ls_f + (min_u.max(seg_base) - seg_base)) * inv_sr;
                self.metronome.render_block_clamped(
                    self.beat_grid.as_deref(),
                    seg_t0,
                    seg_t1,
                    min_t,
                    &mut self.mix_l[s0..s1],
                    &mut self.mix_r[s0..s1],
                );
            }
        }

        self.last_loop_unwrapped = Some(u_next);
    }

    #[allow(clippy::too_many_arguments)]
    fn process_active_sub_block(
        &mut self,
        sub_out: usize,
        bound_end_f: f64,
        total_frames: usize,
        loop_bounds: Option<(usize, usize)>,
        track_sr: u32,
        effective_rate: f64,
        stem_peaks: &mut [[f32; 2]; 4],
        master_peaks: &mut [f32; 2],
    ) {
        let prev_feed = self.feed_frame;
        let next_feed = (prev_feed + (sub_out as f64) * effective_rate).min(bound_end_f);
        let delta_fed = (next_feed - prev_feed).max(0.0);
        let prev_fed = self.fed_since_seek;
        let next_fed = prev_fed + delta_fed;

        let bound_int = bound_end_f.ceil().max(0.0) as usize;
        let target_i = (next_feed.round().max(0.0) as usize).min(bound_int);
        let src_start = self.src_cursor.min(bound_int);
        let src_end = target_i.max(src_start);
        let chunk_in = src_end
            .saturating_sub(src_start)
            .min(self.zero_preroll.len());

        if let Some(track) = self.track.as_ref() {
            for kind in StemKind::ALL {
                let s = kind.index();
                let stem = track.stem(kind);
                let dst_l = &mut self.stem_out_l[s][..sub_out];
                let dst_r = &mut self.stem_out_r[s][..sub_out];
                dst_l.fill(0.0);
                dst_r.fill(0.0);

                if src_start + chunk_in <= total_frames {
                    let (in_l, in_r) = match (
                        stem.left().get(src_start..src_start + chunk_in),
                        stem.right().get(src_start..src_start + chunk_in),
                    ) {
                        (Some(l), Some(r)) => (l, r),
                        _ => (&[][..], &[][..]),
                    };
                    let _ = self.stretchers[s].process_stereo_planar(in_l, in_r, dst_l, dst_r);
                } else if src_start >= total_frames {
                    // Pure EOF latency tail drain: feed zeros without resetting STFT.
                    let zeros = &self.zero_preroll[..chunk_in];
                    let _ = self.stretchers[s].process_stereo_planar(zeros, zeros, dst_l, dst_r);
                } else {
                    // Straddling `total_frames`: copy remaining track tail + trailing zeros into
                    // pre-allocated scratch (zero RT allocations).
                    let avail = total_frames.saturating_sub(src_start).min(chunk_in);
                    let buf_l = &mut self.tail_in_l[..chunk_in];
                    let buf_r = &mut self.tail_in_r[..chunk_in];
                    if let (Some(sl), Some(sr_ch)) = (
                        stem.left().get(src_start..src_start + avail),
                        stem.right().get(src_start..src_start + avail),
                    ) {
                        buf_l[..avail].copy_from_slice(sl);
                        buf_r[..avail].copy_from_slice(sr_ch);
                    } else {
                        buf_l[..avail].fill(0.0);
                        buf_r[..avail].fill(0.0);
                    }
                    buf_l[avail..chunk_in].fill(0.0);
                    buf_r[avail..chunk_in].fill(0.0);
                    let _ = self.stretchers[s].process_stereo_planar(buf_l, buf_r, dst_l, dst_r);
                }
            }
        }

        self.mix_l[..sub_out].fill(0.0);
        self.mix_r[..sub_out].fill(0.0);

        for s in 0..4 {
            let smoother = &mut self.stem_gains[s];
            let sl = &self.stem_out_l[s][..sub_out];
            let sr = &self.stem_out_r[s][..sub_out];
            let mut pk_l = stem_peaks[s][0];
            let mut pk_r = stem_peaks[s][1];
            for i in 0..sub_out {
                let g = smoother.next();
                let l = sanitize_rt(sl[i]) * g;
                let r = sanitize_rt(sr[i]) * g;
                self.mix_l[i] += l;
                self.mix_r[i] += r;
                pk_l = pk_l.max(l.abs());
                pk_r = pk_r.max(r.abs());
            }
            stem_peaks[s][0] = pk_l;
            stem_peaks[s][1] = pk_r;
        }

        // Apply raised-cosine crossfade after loop wrap or live seek.
        if self.xfade_pos < self.xfade_len {
            let xfade_len_f = self.xfade_len.max(1) as f32;
            let count = (self.xfade_len - self.xfade_pos).min(sub_out);
            for i in 0..count {
                let pos = self.xfade_pos + i;
                let t = (pos as f32 + 1.0) / xfade_len_f;
                let fade_in = 0.5 * (1.0 - (PI * t).cos());
                let fade_out = 1.0 - fade_in;
                let tl = self.xfade_tail_l.get(pos).copied().unwrap_or(0.0);
                let tr = self.xfade_tail_r.get(pos).copied().unwrap_or(0.0);
                self.mix_l[i] = tl * fade_out + self.mix_l[i] * fade_in;
                self.mix_r[i] = tr * fade_out + self.mix_r[i] * fade_in;
            }
            self.xfade_pos += count;
        }

        // Mix latency-compensated metronome clicks aligned to audible stretched audio.
        let latency_in = self.latency_in_frames(effective_rate);
        if let Some((ls, le)) = loop_bounds {
            self.render_metronome_looped(sub_out, prev_fed, next_fed, ls, le, track_sr, latency_in);
        } else {
            self.render_metronome_linear(
                sub_out,
                prev_feed,
                next_feed,
                total_frames,
                track_sr,
                latency_in,
            );
        }

        // Apply smoothed master gain and record post-master peaks.
        let mut mpk_l = master_peaks[0];
        let mut mpk_r = master_peaks[1];
        for i in 0..sub_out {
            let mg = self.master_gain.next();
            let l = sanitize_rt(self.mix_l[i] * mg);
            let r = sanitize_rt(self.mix_r[i] * mg);
            mpk_l = mpk_l.max(l.abs());
            mpk_r = mpk_r.max(r.abs());
            self.mix_l[i] = l.clamp(-1.0, 1.0);
            self.mix_r[i] = r.clamp(-1.0, 1.0);
        }
        master_peaks[0] = mpk_l;
        master_peaks[1] = mpk_r;

        self.src_cursor = src_start.saturating_add(chunk_in);
        self.feed_frame = next_feed;
        self.fed_since_seek = next_fed;
    }

    fn render_frames_with<F>(
        &mut self,
        total_out: usize,
        stem_peaks: &mut [[f32; 2]; 4],
        master_peaks: &mut [f32; 2],
        publish: bool,
        mut write_sub_block: F,
    ) where
        F: FnMut(usize, &[f32], &[f32]),
    {
        self.drain_commands();

        if total_out == 0 {
            if publish {
                self.publish_telemetry(*stem_peaks, *master_peaks);
            }
            return;
        }

        let (total_frames, track_sr) = match self.track.as_ref() {
            Some(track) => (track.frames(), track.sample_rate()),
            None => (0, self.output_sample_rate),
        };

        if !self.is_playing || self.track.is_none() || total_frames == 0 {
            if total_frames == 0 && self.track.is_some() {
                self.is_playing = false;
            }
            let mut done = 0usize;
            while done < total_out {
                let sub = (total_out - done).min(MAX_SUB_BLOCK);
                self.mix_l[..sub].fill(0.0);
                self.mix_r[..sub].fill(0.0);
                write_sub_block(done, &self.mix_l[..sub], &self.mix_r[..sub]);
                done += sub;
            }
            if publish {
                self.publish_telemetry(*stem_peaks, *master_peaks);
            }
            return;
        }

        let effective_rate = self.effective_rate();
        let loop_bounds = self.active_loop_bounds(total_frames);
        let drain_end = (total_frames as f64) + self.latency_in_frames(effective_rate);

        let mut done = 0usize;
        while done < total_out {
            if !self.is_playing {
                let sub = (total_out - done).min(MAX_SUB_BLOCK);
                self.mix_l[..sub].fill(0.0);
                self.mix_r[..sub].fill(0.0);
                write_sub_block(done, &self.mix_l[..sub], &self.mix_r[..sub]);
                done += sub;
                continue;
            }

            if let Some((loop_start, loop_end)) = loop_bounds {
                if self.feed_frame >= loop_end as f64 || self.feed_frame < loop_start as f64 {
                    self.perform_loop_wrap(loop_start, effective_rate);
                }
                let remaining_in = (loop_end as f64 - self.feed_frame).max(0.0);
                let out_until_wrap = (remaining_in / effective_rate).ceil().max(1.0) as usize;
                let sub_out = (total_out - done).min(MAX_SUB_BLOCK).min(out_until_wrap);

                self.process_active_sub_block(
                    sub_out,
                    loop_end as f64,
                    total_frames,
                    Some((loop_start, loop_end)),
                    track_sr,
                    effective_rate,
                    stem_peaks,
                    master_peaks,
                );
                write_sub_block(done, &self.mix_l[..sub_out], &self.mix_r[..sub_out]);
                done += sub_out;

                if self.feed_frame >= loop_end as f64 {
                    self.perform_loop_wrap(loop_start, effective_rate);
                }
            } else {
                if self.feed_frame >= drain_end {
                    self.is_playing = false;
                    self.feed_frame = drain_end;
                    self.src_cursor = total_frames;
                    self.metronome.reset();
                    continue;
                }
                let remaining_in = (drain_end - self.feed_frame).max(0.0);
                let out_until_end = (remaining_in / effective_rate).ceil().max(1.0) as usize;
                let sub_out = (total_out - done).min(MAX_SUB_BLOCK).min(out_until_end);

                self.process_active_sub_block(
                    sub_out,
                    drain_end,
                    total_frames,
                    None,
                    track_sr,
                    effective_rate,
                    stem_peaks,
                    master_peaks,
                );
                write_sub_block(done, &self.mix_l[..sub_out], &self.mix_r[..sub_out]);
                done += sub_out;

                if self.feed_frame >= drain_end {
                    self.is_playing = false;
                    self.feed_frame = drain_end;
                    self.src_cursor = total_frames;
                    self.metronome.reset();
                }
            }
        }

        if publish {
            self.publish_telemetry(*stem_peaks, *master_peaks);
        }
    }

    /// Render interleaved stereo `f32` audio into `output`, accumulating peaks into caller
    /// accumulators without publishing telemetry (used by multi-chunk device adapters).
    pub(crate) fn render_interleaved_accumulating(
        &mut self,
        output: &mut [f32],
        stem_peaks: &mut [[f32; 2]; 4],
        master_peaks: &mut [f32; 2],
    ) {
        let total_frames = output.len() / 2;
        if let Some(trailing) = output.get_mut(total_frames * 2) {
            *trailing = 0.0;
        }
        self.render_frames_with(
            total_frames,
            stem_peaks,
            master_peaks,
            false,
            |frame_offset, sub_l, sub_r| {
                let base = frame_offset * 2;
                for (i, (&l, &r)) in sub_l.iter().zip(sub_r.iter()).enumerate() {
                    if let Some(dst_l) = output.get_mut(base + i * 2) {
                        *dst_l = l;
                    }
                    if let Some(dst_r) = output.get_mut(base + i * 2 + 1) {
                        *dst_r = r;
                    }
                }
            },
        );
    }

    /// Render interleaved stereo `f32` audio (`[L0, R0, L1, R1, ...]`) of ANY length
    /// using internal sub-blocks `<= 512` frames with **zero heap allocations, zero
    /// deallocations, zero locks, and zero panics**.
    pub fn render_interleaved(&mut self, output: &mut [f32]) {
        let mut stem_peaks = [[0.0_f32; 2]; 4];
        let mut master_peaks = [0.0_f32; 2];
        self.render_interleaved_accumulating(output, &mut stem_peaks, &mut master_peaks);
        self.publish_telemetry(stem_peaks, master_peaks);
    }

    /// Render planar stereo `f32` audio of ANY length using internal sub-blocks `<= 512`
    /// frames with **zero heap allocations, zero deallocations, zero locks, and zero panics**.
    pub fn render_planar(&mut self, out_left: &mut [f32], out_right: &mut [f32]) {
        let total_frames = out_left.len().min(out_right.len());
        let mut stem_peaks = [[0.0_f32; 2]; 4];
        let mut master_peaks = [0.0_f32; 2];
        self.render_frames_with(
            total_frames,
            &mut stem_peaks,
            &mut master_peaks,
            true,
            |frame_offset, sub_l, sub_r| {
                let len = sub_l.len().min(sub_r.len());
                if let Some(dst_l) = out_left.get_mut(frame_offset..frame_offset + len) {
                    dst_l.copy_from_slice(&sub_l[..len]);
                }
                if let Some(dst_r) = out_right.get_mut(frame_offset..frame_offset + len) {
                    dst_r.copy_from_slice(&sub_r[..len]);
                }
            },
        );
    }
}
