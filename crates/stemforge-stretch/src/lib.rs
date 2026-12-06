//! Real-time safe, zero-allocation Rust wrapper around Signalsmith Stretch (MIT).
//!
//! All internal STFT and phase-vocoder buffers are allocated once during construction
//! (`preset_default`, `preset_cheaper`, or `configure`). Subsequent parameter updates
//! and audio processing (`process_*`, `seek_*`, `flush_*`, `reset`) perform zero heap
//! allocations and are safe for real-time audio callbacks.

use std::ffi::c_int;
use std::ptr::NonNull;
use thiserror::Error;

/// Maximum supported channels per stretcher instance.
pub const MAX_CHANNELS: usize = 16;
/// Minimum STFT block length required by Signalsmith Stretch to guarantee pre-allocated peak buffers.
pub const MIN_BLOCK_SAMPLES: usize = 4;
/// Maximum STFT block length per stretcher instance.
pub const MAX_BLOCK_SAMPLES: usize = 131_072;
/// Maximum frames processed in a single call (`< 2^24` exact `f32` integer precision limit).
pub const MAX_CALL_FRAMES: usize = 1 << 20;
/// Supported preset sample rate range (Hz).
pub const MIN_SAMPLE_RATE: f32 = 1_000.0;
pub const MAX_SAMPLE_RATE: f32 = 768_000.0;
/// Safe clamp bounds for transpose/formant controls (prevents `INF * 0 = NaN` in C++).
pub const MAX_SEMITONES: f32 = 48.0;
pub const MIN_MULTIPLIER: f32 = 0.0625;
pub const MAX_MULTIPLIER: f32 = 16.0;
pub const MAX_PLAYBACK_RATE: f64 = 16.0;

mod ffi {
    use std::ffi::c_int;

    #[repr(C)]
    pub(super) struct StemforgeStretch {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        pub(super) fn stemforge_stretch_new(has_seed: bool, seed: u32) -> *mut StemforgeStretch;
        pub(super) fn stemforge_stretch_free(handle: *mut StemforgeStretch);
        pub(super) fn stemforge_stretch_preset_default(
            handle: *mut StemforgeStretch,
            channels: c_int,
            sample_rate: f32,
            split_computation: bool,
        ) -> bool;
        pub(super) fn stemforge_stretch_preset_cheaper(
            handle: *mut StemforgeStretch,
            channels: c_int,
            sample_rate: f32,
            split_computation: bool,
        ) -> bool;
        pub(super) fn stemforge_stretch_configure(
            handle: *mut StemforgeStretch,
            channels: c_int,
            block_samples: c_int,
            interval_samples: c_int,
            split_computation: bool,
        ) -> bool;
        pub(super) fn stemforge_stretch_reset(handle: *mut StemforgeStretch);
        pub(super) fn stemforge_stretch_input_latency(handle: *const StemforgeStretch) -> c_int;
        pub(super) fn stemforge_stretch_output_latency(handle: *const StemforgeStretch) -> c_int;
        pub(super) fn stemforge_stretch_seek_length(handle: *const StemforgeStretch) -> c_int;
        pub(super) fn stemforge_stretch_block_samples(handle: *const StemforgeStretch) -> c_int;
        pub(super) fn stemforge_stretch_interval_samples(handle: *const StemforgeStretch) -> c_int;
        pub(super) fn stemforge_stretch_set_transpose_factor(
            handle: *mut StemforgeStretch,
            multiplier: f32,
            tonality_limit: f32,
        );
        pub(super) fn stemforge_stretch_set_transpose_semitones(
            handle: *mut StemforgeStretch,
            semitones: f32,
            tonality_limit: f32,
        );
        pub(super) fn stemforge_stretch_set_formant_factor(
            handle: *mut StemforgeStretch,
            multiplier: f32,
            compensate_pitch: bool,
        );
        pub(super) fn stemforge_stretch_set_formant_semitones(
            handle: *mut StemforgeStretch,
            semitones: f32,
            compensate_pitch: bool,
        );
        pub(super) fn stemforge_stretch_set_formant_base_ratio(
            handle: *mut StemforgeStretch,
            normalized_freq: f32,
        );
        pub(super) fn stemforge_stretch_seek_planar(
            handle: *mut StemforgeStretch,
            inputs: *const *const f32,
            input_samples: c_int,
            playback_rate: f64,
        );
        pub(super) fn stemforge_stretch_process_planar(
            handle: *mut StemforgeStretch,
            inputs: *const *const f32,
            input_samples: c_int,
            outputs: *const *mut f32,
            output_samples: c_int,
        );
        pub(super) fn stemforge_stretch_process_interleaved(
            handle: *mut StemforgeStretch,
            input: *const f32,
            input_samples: c_int,
            output: *mut f32,
            output_samples: c_int,
        );
        pub(super) fn stemforge_stretch_flush_planar(
            handle: *mut StemforgeStretch,
            outputs: *const *mut f32,
            output_samples: c_int,
            playback_rate: f32,
        );
        pub(super) fn stemforge_stretch_flush_interleaved(
            handle: *mut StemforgeStretch,
            output: *mut f32,
            output_samples: c_int,
            playback_rate: f32,
        );

        #[cfg(feature = "audit-cpp-allocs")]
        pub(super) fn stemforge_stretch_cpp_alloc_reset(enabled: bool);
        #[cfg(feature = "audit-cpp-allocs")]
        pub(super) fn stemforge_stretch_cpp_alloc_count() -> u64;
        #[cfg(feature = "audit-cpp-allocs")]
        pub(super) fn stemforge_stretch_cpp_dealloc_count() -> u64;
        #[cfg(feature = "audit-cpp-allocs")]
        pub(super) fn stemforge_stretch_cpp_alloc_canary();
    }
}

/// Test-only hooks for mechanically proving zero C++ heap allocations during RT processing.
#[cfg(feature = "audit-cpp-allocs")]
pub mod cpp_alloc_audit {
    use super::ffi;

    pub fn start_tracking() {
        // SAFETY: thread-local flag/counter reset in wrapper.cpp.
        unsafe { ffi::stemforge_stretch_cpp_alloc_reset(true) };
    }

    pub fn stop_and_read() -> (u64, u64) {
        // SAFETY: reads thread-local counters and disables tracking.
        unsafe {
            let allocs = ffi::stemforge_stretch_cpp_alloc_count();
            let deallocs = ffi::stemforge_stretch_cpp_dealloc_count();
            ffi::stemforge_stretch_cpp_alloc_reset(false);
            (allocs, deallocs)
        }
    }

    /// Deliberately performs one C++ `new` + `delete` to verify the audit hook is live.
    pub fn trigger_canary_alloc() {
        // SAFETY: allocates and immediately frees a single `int` in C++.
        unsafe { ffi::stemforge_stretch_cpp_alloc_canary() };
    }
}

/// Allocation-free error enum returned by [`Stretcher`] configuration and RT operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum StretchError {
    #[error("failed to allocate Signalsmith Stretch instance")]
    AllocationFailed,
    #[error("invalid stretcher configuration parameters")]
    InvalidConfig,
    #[error("invalid runtime parameter (e.g. non-finite or out-of-range playback rate)")]
    InvalidParameter,
    #[error("channel count mismatch: expected {expected}, got {actual}")]
    ChannelMismatch { expected: usize, actual: usize },
    #[error("input buffer length is not divisible by channel count or mismatched across channels")]
    InvalidInputBuffer,
    #[error("output buffer length is not divisible by channel count or mismatched across channels")]
    InvalidOutputBuffer,
    #[error("frame count exceeds MAX_CALL_FRAMES ({MAX_CALL_FRAMES})")]
    FrameCountOverflow,
}

/// Real-time polyphonic time-stretcher and pitch-shifter backed by Signalsmith Stretch.
pub struct Stretcher {
    ptr: NonNull<ffi::StemforgeStretch>,
    channels: usize,
}

// SAFETY: `SignalsmithStretch<float>` owns all its buffers exclusively and has no
// thread-local state; moving exclusive ownership (`Send`) to an audio callback thread is safe.
unsafe impl Send for Stretcher {}

impl Drop for Stretcher {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was created by `stemforge_stretch_new` and is freed exactly once.
        unsafe {
            ffi::stemforge_stretch_free(self.ptr.as_ptr());
        }
    }
}

impl Stretcher {
    fn allocate(seed: Option<u32>) -> Result<NonNull<ffi::StemforgeStretch>, StretchError> {
        let (has_seed, raw_seed) = match seed {
            Some(s) => (true, s),
            None => (false, 0),
        };
        // SAFETY: FFI constructor catches all C++ exceptions and returns valid pointer or null.
        let raw = unsafe { ffi::stemforge_stretch_new(has_seed, raw_seed) };
        NonNull::new(raw).ok_or(StretchError::AllocationFailed)
    }

    fn validate_preset_args(channels: usize, sample_rate: f32) -> Result<c_int, StretchError> {
        if channels == 0
            || channels > MAX_CHANNELS
            || !sample_rate.is_finite()
            || !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&sample_rate)
        {
            return Err(StretchError::InvalidConfig);
        }
        c_int::try_from(channels).map_err(|_| StretchError::InvalidConfig)
    }

    /// Create and configure a stretcher using Signalsmith's default music preset
    /// (120 ms block, 30 ms interval).
    ///
    /// Set `split_computation = true` in real-time audio callbacks to amortize STFT work
    /// evenly across blocks and prevent callback CPU spikes.
    pub fn preset_default(
        channels: usize,
        sample_rate: f32,
        split_computation: bool,
        seed: Option<u32>,
    ) -> Result<Self, StretchError> {
        let ch = Self::validate_preset_args(channels, sample_rate)?;
        let ptr = Self::allocate(seed)?;
        // SAFETY: `ptr` is valid and non-null, parameters validated.
        let ok = unsafe {
            ffi::stemforge_stretch_preset_default(ptr.as_ptr(), ch, sample_rate, split_computation)
        };
        if !ok {
            // SAFETY: free the freshly allocated pointer on failure.
            unsafe { ffi::stemforge_stretch_free(ptr.as_ptr()) };
            return Err(StretchError::InvalidConfig);
        }
        Ok(Self { ptr, channels })
    }

    /// Create and configure a stretcher using Signalsmith's lower-CPU preset
    /// (100 ms block, 40 ms interval).
    pub fn preset_cheaper(
        channels: usize,
        sample_rate: f32,
        split_computation: bool,
        seed: Option<u32>,
    ) -> Result<Self, StretchError> {
        let ch = Self::validate_preset_args(channels, sample_rate)?;
        let ptr = Self::allocate(seed)?;
        // SAFETY: `ptr` is valid and non-null, parameters validated.
        let ok = unsafe {
            ffi::stemforge_stretch_preset_cheaper(ptr.as_ptr(), ch, sample_rate, split_computation)
        };
        if !ok {
            // SAFETY: free the freshly allocated pointer on failure.
            unsafe { ffi::stemforge_stretch_free(ptr.as_ptr()) };
            return Err(StretchError::InvalidConfig);
        }
        Ok(Self { ptr, channels })
    }

    /// Create a stretcher with explicit block and interval sizes in samples.
    ///
    /// Enforces `MIN_BLOCK_SAMPLES <= block_samples <= MAX_BLOCK_SAMPLES` and
    /// `1 <= interval_samples <= block_samples` to uphold C++ STFT buffer invariants.
    pub fn configure(
        channels: usize,
        block_samples: usize,
        interval_samples: usize,
        split_computation: bool,
        seed: Option<u32>,
    ) -> Result<Self, StretchError> {
        if channels == 0
            || channels > MAX_CHANNELS
            || !(MIN_BLOCK_SAMPLES..=MAX_BLOCK_SAMPLES).contains(&block_samples)
            || interval_samples == 0
            || interval_samples > block_samples
        {
            return Err(StretchError::InvalidConfig);
        }
        let ch = c_int::try_from(channels).map_err(|_| StretchError::InvalidConfig)?;
        let blk = c_int::try_from(block_samples).map_err(|_| StretchError::InvalidConfig)?;
        let ivl = c_int::try_from(interval_samples).map_err(|_| StretchError::InvalidConfig)?;
        let ptr = Self::allocate(seed)?;
        // SAFETY: `ptr` is valid and non-null, bounds prevent OOB/overflow inside STFT.
        let ok = unsafe {
            ffi::stemforge_stretch_configure(ptr.as_ptr(), ch, blk, ivl, split_computation)
        };
        if !ok {
            // SAFETY: free the freshly allocated pointer on failure.
            unsafe { ffi::stemforge_stretch_free(ptr.as_ptr()) };
            return Err(StretchError::InvalidConfig);
        }
        Ok(Self { ptr, channels })
    }

    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[must_use]
    pub fn input_latency(&self) -> usize {
        // SAFETY: `self.ptr` is valid for the lifetime of `self`.
        unsafe { ffi::stemforge_stretch_input_latency(self.ptr.as_ptr()).max(0) as usize }
    }

    #[must_use]
    pub fn output_latency(&self) -> usize {
        // SAFETY: `self.ptr` is valid for the lifetime of `self`.
        unsafe { ffi::stemforge_stretch_output_latency(self.ptr.as_ptr()).max(0) as usize }
    }

    #[must_use]
    pub fn seek_length(&self) -> usize {
        // SAFETY: `self.ptr` is valid for the lifetime of `self`.
        unsafe { ffi::stemforge_stretch_seek_length(self.ptr.as_ptr()).max(0) as usize }
    }

    #[must_use]
    pub fn block_samples(&self) -> usize {
        // SAFETY: `self.ptr` is valid for the lifetime of `self`.
        unsafe { ffi::stemforge_stretch_block_samples(self.ptr.as_ptr()).max(0) as usize }
    }

    #[must_use]
    pub fn interval_samples(&self) -> usize {
        // SAFETY: `self.ptr` is valid for the lifetime of `self`.
        unsafe { ffi::stemforge_stretch_interval_samples(self.ptr.as_ptr()).max(0) as usize }
    }

    /// Clear internal analysis/synthesis buffers without reallocating.
    pub fn reset(&mut self) {
        // SAFETY: `self.ptr` is valid and exclusively borrowed.
        unsafe { ffi::stemforge_stretch_reset(self.ptr.as_ptr()) };
    }

    /// Set pitch transpose as a frequency multiplier (clamped to `0.0625..=16.0`).
    ///
    /// `tonality_limit` is normalized to the sample rate (`hz / sample_rate`, clamped to `0.0..=0.5`),
    /// or `0.0` to disable the upper tonality limit.
    pub fn set_transpose_factor(&mut self, multiplier: f32, tonality_limit: f32) {
        if multiplier.is_finite() && multiplier > 0.0 && tonality_limit.is_finite() {
            // SAFETY: `self.ptr` is valid and exclusively borrowed; C++ also clamps safely.
            unsafe {
                ffi::stemforge_stretch_set_transpose_factor(
                    self.ptr.as_ptr(),
                    multiplier.clamp(MIN_MULTIPLIER, MAX_MULTIPLIER),
                    tonality_limit.clamp(0.0, 0.5),
                );
            }
        }
    }

    /// Set pitch transpose in semitones (clamped to `-48.0..=+48.0`).
    ///
    /// `tonality_limit` is normalized to the sample rate (`hz / sample_rate`, e.g. `8000.0 / 44100.0`),
    /// or `0.0` to disable the upper tonality limit.
    pub fn set_transpose_semitones(&mut self, semitones: f32, tonality_limit: f32) {
        if semitones.is_finite() && tonality_limit.is_finite() {
            // SAFETY: `self.ptr` is valid and exclusively borrowed; clamped against INF/0 NaN.
            unsafe {
                ffi::stemforge_stretch_set_transpose_semitones(
                    self.ptr.as_ptr(),
                    semitones.clamp(-MAX_SEMITONES, MAX_SEMITONES),
                    tonality_limit.clamp(0.0, 0.5),
                );
            }
        }
    }

    /// Set formant shift as a multiplier (clamped to `0.0625..=16.0`). Pass `compensate_pitch = true`
    /// to preserve natural vocal formants when pitch-shifting.
    pub fn set_formant_factor(&mut self, multiplier: f32, compensate_pitch: bool) {
        if multiplier.is_finite() && multiplier > 0.0 {
            // SAFETY: `self.ptr` is valid and exclusively borrowed.
            unsafe {
                ffi::stemforge_stretch_set_formant_factor(
                    self.ptr.as_ptr(),
                    multiplier.clamp(MIN_MULTIPLIER, MAX_MULTIPLIER),
                    compensate_pitch,
                );
            }
        }
    }

    /// Set formant shift in semitones (clamped to `-48.0..=+48.0`).
    pub fn set_formant_semitones(&mut self, semitones: f32, compensate_pitch: bool) {
        if semitones.is_finite() {
            // SAFETY: `self.ptr` is valid and exclusively borrowed.
            unsafe {
                ffi::stemforge_stretch_set_formant_semitones(
                    self.ptr.as_ptr(),
                    semitones.clamp(-MAX_SEMITONES, MAX_SEMITONES),
                    compensate_pitch,
                );
            }
        }
    }

    /// Set base fundamental frequency estimate for formant analysis as a **normalized ratio**
    /// (`base_freq_hz / sample_rate`, clamped to `0.0..=0.49`; `0.0` = automatic pitch tracking).
    ///
    /// Note: upstream `SignalsmithStretch::setFormantBase` expects normalized frequency, NOT Hz.
    pub fn set_formant_base_ratio(&mut self, normalized_freq: f32) {
        if normalized_freq.is_finite() && normalized_freq >= 0.0 {
            // SAFETY: `self.ptr` is valid and exclusively borrowed.
            unsafe {
                ffi::stemforge_stretch_set_formant_base_ratio(
                    self.ptr.as_ptr(),
                    normalized_freq.clamp(0.0, 0.49),
                );
            }
        }
    }

    /// Convenience helper: set base fundamental frequency estimate in **Hz** given `sample_rate`.
    /// Converts `base_freq_hz / sample_rate` into the normalized frequency required by Signalsmith.
    pub fn set_formant_base_hz(&mut self, base_freq_hz: f32, sample_rate: f32) {
        if base_freq_hz.is_finite()
            && base_freq_hz >= 0.0
            && sample_rate.is_finite()
            && sample_rate > 0.0
        {
            self.set_formant_base_ratio(base_freq_hz / sample_rate);
        }
    }

    /// Supply stereo planar pre-roll samples when seeking or wrapping an A-B loop.
    pub fn seek_stereo_planar(
        &mut self,
        in_left: &[f32],
        in_right: &[f32],
        playback_rate: f64,
    ) -> Result<(), StretchError> {
        if self.channels != 2 {
            return Err(StretchError::ChannelMismatch {
                expected: self.channels,
                actual: 2,
            });
        }
        if in_left.len() != in_right.len() {
            return Err(StretchError::InvalidInputBuffer);
        }
        if !playback_rate.is_finite() || playback_rate <= 0.0 || playback_rate > MAX_PLAYBACK_RATE {
            return Err(StretchError::InvalidParameter);
        }
        if in_left.is_empty() {
            return Ok(());
        }
        if in_left.len() > MAX_CALL_FRAMES {
            return Err(StretchError::FrameCountOverflow);
        }
        let frames = in_left.len() as c_int;
        let ptrs = [in_left.as_ptr(), in_right.as_ptr()];
        // SAFETY: `ptrs` holds two valid slices of `frames` f32 elements and `self.channels == 2`.
        unsafe {
            ffi::stemforge_stretch_seek_planar(
                self.ptr.as_ptr(),
                ptrs.as_ptr(),
                frames,
                playback_rate,
            );
        }
        Ok(())
    }

    /// Process stereo planar audio (`in_left/in_right` -> `out_left/out_right`).
    ///
    /// Time-stretching occurs naturally when `in_left.len() != out_left.len()`.
    pub fn process_stereo_planar(
        &mut self,
        in_left: &[f32],
        in_right: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> Result<(), StretchError> {
        if self.channels != 2 {
            return Err(StretchError::ChannelMismatch {
                expected: self.channels,
                actual: 2,
            });
        }
        if in_left.len() != in_right.len() {
            return Err(StretchError::InvalidInputBuffer);
        }
        if out_left.len() != out_right.len() {
            return Err(StretchError::InvalidOutputBuffer);
        }
        if out_left.is_empty() {
            return Ok(());
        }
        if in_left.len() > MAX_CALL_FRAMES || out_left.len() > MAX_CALL_FRAMES {
            return Err(StretchError::FrameCountOverflow);
        }
        let in_frames = in_left.len() as c_int;
        let out_frames = out_left.len() as c_int;
        let in_ptrs = [in_left.as_ptr(), in_right.as_ptr()];
        let out_ptrs = [out_left.as_mut_ptr(), out_right.as_mut_ptr()];
        // SAFETY: pointers remain valid for `in_frames`/`out_frames` across the FFI call.
        unsafe {
            ffi::stemforge_stretch_process_planar(
                self.ptr.as_ptr(),
                in_ptrs.as_ptr(),
                in_frames,
                out_ptrs.as_ptr(),
                out_frames,
            );
        }
        Ok(())
    }

    /// Process interleaved audio slices (`frames * channels` samples each).
    pub fn process_interleaved(
        &mut self,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), StretchError> {
        if !input.len().is_multiple_of(self.channels) {
            return Err(StretchError::InvalidInputBuffer);
        }
        if !output.len().is_multiple_of(self.channels) {
            return Err(StretchError::InvalidOutputBuffer);
        }
        let in_len = input.len() / self.channels;
        let out_len = output.len() / self.channels;
        if out_len == 0 {
            return Ok(());
        }
        if in_len > MAX_CALL_FRAMES || out_len > MAX_CALL_FRAMES {
            return Err(StretchError::FrameCountOverflow);
        }
        let in_frames = in_len as c_int;
        let out_frames = out_len as c_int;
        // SAFETY: `input` and `output` have exact lengths `in_frames * channels` and `out_frames * channels`.
        unsafe {
            ffi::stemforge_stretch_process_interleaved(
                self.ptr.as_ptr(),
                input.as_ptr(),
                in_frames,
                output.as_mut_ptr(),
                out_frames,
            );
        }
        Ok(())
    }

    /// Flush remaining buffered stereo planar output tail at end-of-stream.
    pub fn flush_stereo_planar(
        &mut self,
        out_left: &mut [f32],
        out_right: &mut [f32],
        playback_rate: f32,
    ) -> Result<(), StretchError> {
        if self.channels != 2 {
            return Err(StretchError::ChannelMismatch {
                expected: self.channels,
                actual: 2,
            });
        }
        if out_left.len() != out_right.len() {
            return Err(StretchError::InvalidOutputBuffer);
        }
        if !playback_rate.is_finite()
            || playback_rate < 0.0
            || f64::from(playback_rate) > MAX_PLAYBACK_RATE
        {
            return Err(StretchError::InvalidParameter);
        }
        if out_left.is_empty() {
            return Ok(());
        }
        if out_left.len() > MAX_CALL_FRAMES {
            return Err(StretchError::FrameCountOverflow);
        }
        let out_frames = out_left.len() as c_int;
        let out_ptrs = [out_left.as_mut_ptr(), out_right.as_mut_ptr()];
        // SAFETY: `out_ptrs` holds two valid mutable slices of `out_frames` f32 elements.
        unsafe {
            ffi::stemforge_stretch_flush_planar(
                self.ptr.as_ptr(),
                out_ptrs.as_ptr(),
                out_frames,
                playback_rate,
            );
        }
        Ok(())
    }

    /// Flush remaining buffered interleaved output tail at end-of-stream.
    pub fn flush_interleaved(
        &mut self,
        output: &mut [f32],
        playback_rate: f32,
    ) -> Result<(), StretchError> {
        if !output.len().is_multiple_of(self.channels) {
            return Err(StretchError::InvalidOutputBuffer);
        }
        if !playback_rate.is_finite()
            || playback_rate < 0.0
            || f64::from(playback_rate) > MAX_PLAYBACK_RATE
        {
            return Err(StretchError::InvalidParameter);
        }
        let out_len = output.len() / self.channels;
        if out_len == 0 {
            return Ok(());
        }
        if out_len > MAX_CALL_FRAMES {
            return Err(StretchError::FrameCountOverflow);
        }
        let out_frames = out_len as c_int;
        // SAFETY: `output` has exact length `out_frames * channels`.
        unsafe {
            ffi::stemforge_stretch_flush_interleaved(
                self.ptr.as_ptr(),
                output.as_mut_ptr(),
                out_frames,
                playback_rate,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_configs_and_ffi_soundness_edge_cases() {
        // Invalid channel counts
        assert_eq!(
            Stretcher::preset_default(0, 44_100.0, true, Some(1)).err(),
            Some(StretchError::InvalidConfig)
        );
        assert_eq!(
            Stretcher::preset_default(MAX_CHANNELS + 1, 44_100.0, true, Some(1)).err(),
            Some(StretchError::InvalidConfig)
        );

        // Invalid sample rates (would truncate interval=0 SIGFPE or float-to-int overflow UB)
        for bad_sr in [0.0, -44_100.0, 10.0, 999.0, 1e20, f32::NAN, f32::INFINITY] {
            assert_eq!(
                Stretcher::preset_default(2, bad_sr, true, Some(1)).err(),
                Some(StretchError::InvalidConfig)
            );
            assert_eq!(
                Stretcher::preset_cheaper(2, bad_sr, true, Some(1)).err(),
                Some(StretchError::InvalidConfig)
            );
        }

        // Invalid explicit block / interval bounds (interval > block would OOB write in stft.h)
        assert_eq!(
            Stretcher::configure(2, 2, 1, false, Some(1)).err(),
            Some(StretchError::InvalidConfig)
        );
        assert_eq!(
            Stretcher::configure(2, 256, 512, false, Some(1)).err(),
            Some(StretchError::InvalidConfig)
        );
        assert_eq!(
            Stretcher::configure(2, 256, 0, false, Some(1)).err(),
            Some(StretchError::InvalidConfig)
        );
        assert_eq!(
            Stretcher::configure(2, MAX_BLOCK_SAMPLES + 1, 128, false, Some(1)).err(),
            Some(StretchError::InvalidConfig)
        );

        // Valid preset_cheaper & configure
        let cheap = Stretcher::preset_cheaper(2, 44_100.0, true, Some(u32::MAX)).unwrap();
        assert_eq!(cheap.channels(), 2);
        assert!(cheap.block_samples() > 0 && cheap.interval_samples() > 0);
        let custom = Stretcher::configure(1, 512, 128, false, Some(7)).unwrap();
        assert_eq!(custom.channels(), 1);
        assert_eq!(custom.block_samples(), 512);
        assert_eq!(custom.interval_samples(), 128);
    }

    #[test]
    fn rejects_invalid_buffers_and_playback_rates_and_survives_extreme_semitones() {
        let mut mono = Stretcher::preset_default(1, 44_100.0, false, Some(1)).unwrap();
        let mut out = [0.0_f32; 64];
        let mut out2 = [0.0_f32; 64];
        assert_eq!(
            mono.process_stereo_planar(&[0.0; 64], &[0.0; 64], &mut out, &mut out2),
            Err(StretchError::ChannelMismatch {
                expected: 1,
                actual: 2
            })
        );

        let mut stereo = Stretcher::preset_default(2, 44_100.0, true, Some(2)).unwrap();
        assert_eq!(
            stereo.process_stereo_planar(&[0.0; 64], &[0.0; 32], &mut out, &mut out2),
            Err(StretchError::InvalidInputBuffer)
        );
        assert_eq!(
            stereo.process_stereo_planar(&[0.0; 64], &[0.0; 64], &mut out, &mut out2[..32]),
            Err(StretchError::InvalidOutputBuffer)
        );
        assert_eq!(
            stereo.process_interleaved(&[0.0; 3], &mut [0.0; 4]),
            Err(StretchError::InvalidInputBuffer)
        );
        assert_eq!(
            stereo.process_interleaved(&[0.0; 4], &mut [0.0; 3]),
            Err(StretchError::InvalidOutputBuffer)
        );

        // Negative / NaN / Inf playback rates must return Err, never abort C++
        for bad_rate in [-1.0_f32, f32::NAN, f32::INFINITY, 100.0] {
            assert_eq!(
                stereo.flush_stereo_planar(&mut out, &mut out2, bad_rate),
                Err(StretchError::InvalidParameter)
            );
            assert_eq!(
                stereo.flush_interleaved(&mut [0.0; 128], bad_rate),
                Err(StretchError::InvalidParameter)
            );
        }
        for bad_seek_rate in [0.0_f64, -0.5, f64::NAN, f64::INFINITY, 100.0] {
            assert_eq!(
                stereo.seek_stereo_planar(&[0.0; 64], &[0.0; 64], bad_seek_rate),
                Err(StretchError::InvalidParameter)
            );
        }

        // Regression test for CRITICAL-2 (#4): extreme finite semitones (2000 / -2000)
        // must clamp safely instead of computing (+INF * 0.0 = NaN) -> OOB segfault.
        stereo.set_transpose_semitones(2000.0, 0.25);
        stereo.set_formant_semitones(-2000.0, true);
        stereo.set_formant_base_hz(220.0, 44_100.0);
        let input = [0.25_f32; 512];
        let mut o_l = [0.0_f32; 512];
        let mut o_r = [0.0_f32; 512];
        for _ in 0..16 {
            stereo
                .process_stereo_planar(&input, &input, &mut o_l, &mut o_r)
                .unwrap();
            assert!(o_l.iter().all(|v| v.is_finite()));
            assert!(o_r.iter().all(|v| v.is_finite()));
        }
        stereo.flush_stereo_planar(&mut o_l, &mut o_r, 1.0).unwrap();
        assert!(o_l.iter().all(|v| v.is_finite()));
    }
}
