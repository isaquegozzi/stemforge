//! Zero-allocation real-time metronome click synthesizer driven by a [`BeatGrid`].

use std::f64::consts::TAU;
use stemforge_core::BeatGrid;

/// Accented measure downbeat click frequency (Hz).
pub const DOWNBEAT_FREQ_HZ: f64 = 1200.0;
/// Regular beat click frequency (Hz).
pub const REGULAR_BEAT_FREQ_HZ: f64 = 800.0;
/// Accented downbeat click duration (seconds, ~22 ms).
pub const DOWNBEAT_DURATION_SEC: f64 = 0.022;
/// Regular beat click duration (seconds, ~18 ms).
pub const REGULAR_BEAT_DURATION_SEC: f64 = 0.018;

const MAX_VOICES: usize = 2;

#[derive(Debug, Clone, Copy, Default)]
struct ClickVoice {
    active: bool,
    sample_idx: usize,
    total_samples: usize,
    attack_samples: usize,
    phase: f64,
    phase_inc: f64,
    amplitude: f32,
    env: f32,
    decay_mul: f32,
}

impl ClickVoice {
    fn trigger(&mut self, sample_rate: f64, is_downbeat: bool) {
        let (freq_hz, duration_sec, amplitude, tau_sec) = if is_downbeat {
            (DOWNBEAT_FREQ_HZ, DOWNBEAT_DURATION_SEC, 0.90_f32, 0.0055)
        } else {
            (
                REGULAR_BEAT_FREQ_HZ,
                REGULAR_BEAT_DURATION_SEC,
                0.65_f32,
                0.0045,
            )
        };
        let total_samples = (duration_sec * sample_rate).round().max(1.0) as usize;
        let attack_samples = (0.0005 * sample_rate).round().max(1.0) as usize;
        let decay_mul = (-1.0 / (tau_sec * sample_rate)).exp() as f32;

        self.active = true;
        self.sample_idx = 0;
        self.total_samples = total_samples;
        self.attack_samples = attack_samples.min(total_samples);
        self.phase = 0.0;
        self.phase_inc = TAU * freq_hz / sample_rate;
        self.amplitude = amplitude;
        self.env = 1.0;
        self.decay_mul = decay_mul;
    }

    #[inline]
    fn next_sample(&mut self) -> f32 {
        if !self.active {
            return 0.0;
        }
        let attack = if self.sample_idx < self.attack_samples {
            (self.sample_idx as f32 + 1.0) / (self.attack_samples as f32)
        } else {
            1.0
        };
        // Smooth short taper over the last 10% of the click so it terminates at exact 0.0.
        let remaining = self.total_samples.saturating_sub(self.sample_idx);
        let tail_len = (self.total_samples / 10).max(1);
        let tail = if remaining <= tail_len {
            (remaining as f32) / (tail_len as f32)
        } else {
            1.0
        };

        let sample = (self.phase.sin() as f32) * self.amplitude * self.env * attack * tail;

        self.phase += self.phase_inc;
        if self.phase >= TAU {
            self.phase -= TAU;
        }
        self.env *= self.decay_mul;
        self.sample_idx += 1;
        if self.sample_idx >= self.total_samples {
            self.active = false;
        }
        sample
    }
}

/// Real-time, zero-allocation synthesized metronome click generator.
///
/// Produces distinct accented downbeat (~1200 Hz, ~22 ms) and regular beat
/// (~800 Hz, ~18 ms) decaying sine bursts at exact sub-block sample offsets
/// whenever playback advances across beat timestamps in an `Option<&BeatGrid>`.
#[derive(Debug, Clone)]
pub struct MetronomeSynth {
    sample_rate: f64,
    enabled: bool,
    gain: f32,
    voices: [ClickVoice; MAX_VOICES],
    next_voice: usize,
}

impl MetronomeSynth {
    #[must_use]
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate: f64::from(sample_rate.max(1)),
            enabled: false,
            gain: 0.8,
            voices: [ClickVoice::default(); MAX_VOICES],
            next_voice: 0,
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.reset();
        }
    }

    pub fn set_gain(&mut self, gain: f32) {
        self.gain = if gain.is_finite() {
            gain.clamp(0.0, 2.0)
        } else {
            0.0
        };
    }

    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[must_use]
    pub const fn gain(&self) -> f32 {
        self.gain
    }

    /// Silence all active click voices immediately with zero allocations.
    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.active = false;
        }
    }

    /// Trigger a single click immediately on an available voice.
    pub fn trigger(&mut self, is_downbeat: bool) {
        let slot = self
            .voices
            .iter()
            .position(|v| !v.active)
            .unwrap_or_else(|| {
                let s = self.next_voice % MAX_VOICES;
                self.next_voice = (s + 1) % MAX_VOICES;
                s
            });
        self.voices[slot].trigger(self.sample_rate, is_downbeat);
    }

    #[inline]
    fn render_sample(&mut self) -> f32 {
        let mut sum = 0.0_f32;
        for voice in &mut self.voices {
            if voice.active {
                sum += voice.next_sample();
            }
        }
        sum * self.gain
    }

    /// Render a stereo sub-block additively into `out_l` and `out_r`, triggering any beats
    /// from `grid` falling in the half-open timeline interval `[t_start_sec, t_end_sec)` at
    /// their exact sample offset inside the block.
    ///
    /// Performs zero heap allocations, zero locks, and zero panics.
    pub fn render_block(
        &mut self,
        grid: Option<&BeatGrid>,
        t_start_sec: f64,
        t_end_sec: f64,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        self.render_block_clamped(grid, t_start_sec, t_end_sec, t_start_sec, out_l, out_r);
    }

    /// Like [`Self::render_block`], but ignores any beats earlier than `min_beat_sec` while
    /// preserving exact sub-block sample timing relative to `[t_start_sec, t_end_sec)`.
    ///
    /// Used when latency-compensated audible playhead crosses a track/seek origin mid-block.
    pub fn render_block_clamped(
        &mut self,
        grid: Option<&BeatGrid>,
        t_start_sec: f64,
        t_end_sec: f64,
        min_beat_sec: f64,
        out_l: &mut [f32],
        out_r: &mut [f32],
    ) {
        let frames = out_l.len().min(out_r.len());
        if frames == 0 || !self.enabled || self.gain <= 0.0 {
            return;
        }

        let span = t_end_sec - t_start_sec;
        let has_valid_span =
            t_start_sec.is_finite() && t_end_sec.is_finite() && span > 0.0 && grid.is_some();

        if !has_valid_span {
            // Drain any currently ringing click tail without triggering new beats.
            if !self.voices.iter().any(|v| v.active) {
                return;
            }
            for i in 0..frames {
                let s = self.render_sample();
                out_l[i] += s;
                out_r[i] += s;
            }
            return;
        }

        let Some(grid) = grid else {
            return;
        };

        let search_start = if min_beat_sec.is_finite() {
            t_start_sec.max(min_beat_sec)
        } else {
            t_start_sec
        };

        let beats = grid.beat_times_sec.as_slice();
        let mut beat_idx = beats.partition_point(|&t| t < search_start);

        // Find the next beat inside [search_start, t_end_sec) and map to its exact frame index.
        let mut next_trigger: Option<(usize, bool)> = None;
        while let Some(&beat_t) = beats.get(beat_idx) {
            if beat_t >= t_end_sec {
                break;
            }
            if beat_t.is_finite() && beat_t >= search_start {
                let rel = ((beat_t - t_start_sec) / span).clamp(0.0, 1.0);
                let frame_offset = ((rel * (frames as f64)).round() as usize).min(frames - 1);
                next_trigger = Some((frame_offset, grid.is_downbeat(beat_idx)));
                beat_idx += 1;
                break;
            }
            beat_idx += 1;
        }

        for i in 0..frames {
            while let Some((trigger_offset, is_downbeat)) = next_trigger {
                if trigger_offset > i {
                    break;
                }
                self.trigger(is_downbeat);

                // Advance to any subsequent beat also inside [search_start, t_end_sec).
                next_trigger = None;
                while let Some(&beat_t) = beats.get(beat_idx) {
                    if beat_t >= t_end_sec {
                        break;
                    }
                    if beat_t.is_finite() && beat_t >= search_start {
                        let rel = ((beat_t - t_start_sec) / span).clamp(0.0, 1.0);
                        let frame_offset =
                            ((rel * (frames as f64)).round() as usize).min(frames - 1);
                        next_trigger = Some((frame_offset, grid.is_downbeat(beat_idx)));
                        beat_idx += 1;
                        break;
                    }
                    beat_idx += 1;
                }
            }

            let s = self.render_sample();
            out_l[i] += s;
            out_r[i] += s;
        }
    }
}
