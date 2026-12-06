//! Beat-synchronous bass fundamental (`F0`) pitch detector extracted exclusively from
//! `stems[Bass]` using zero-phase bass band-limiting (`32..=280 Hz`) and YIN with
//! parabolic lag interpolation and optional global tuning-offset compensation.

use crate::{beat_spans, check_cancelled, parabolic_peak_offset, sanitize_sample, validate_buffer};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};
use std::sync::atomic::AtomicBool;
use stemforge_core::{CoreError, PitchClass, StereoBuffer};

const MIN_BASS_HZ: f64 = 32.0; // ~C1
const MAX_BASS_HZ: f64 = 280.0; // ~C#4
const LPF_CUTOFF_HZ: f64 = 320.0;
const HPF_CUTOFF_HZ: f64 = 28.0;
const TARGET_DECIMATED_SR: u32 = 4_410;
const YIN_THRESHOLD: f64 = 0.25;
const BASS_SILENCE_RMS: f64 = 0.005;
const MIN_EMIT_CONFIDENCE: f64 = 0.30;
const FILTER_CANCEL_STRIDE: usize = 16_384;

#[derive(Debug, Clone, Copy)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoeffs {
    fn lowpass(sample_rate: f64, cutoff_hz: f64) -> Self {
        let fc = cutoff_hz.clamp(1.0, 0.45 * sample_rate);
        let w0 = TAU * fc / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: (0.5 * (1.0 - cos_w0)) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: (0.5 * (1.0 - cos_w0)) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn highpass(sample_rate: f64, cutoff_hz: f64) -> Self {
        let fc = cutoff_hz.clamp(1.0, 0.45 * sample_rate);
        let w0 = TAU * fc / sample_rate;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: (0.5 * (1.0 + cos_w0)) / a0,
            b1: (-(1.0 + cos_w0)) / a0,
            b2: (0.5 * (1.0 + cos_w0)) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn filter_zero_phase(&self, data: &mut [f64], cancel: &AtomicBool) -> Result<(), CoreError> {
        if data.is_empty() {
            return Ok(());
        }
        // Forward pass
        let mut x1 = 0.0_f64;
        let mut x2 = 0.0_f64;
        let mut y1 = 0.0_f64;
        let mut y2 = 0.0_f64;
        for (idx, sample) in data.iter_mut().enumerate() {
            if idx.is_multiple_of(FILTER_CANCEL_STRIDE) {
                check_cancelled(cancel)?;
            }
            let x0 = *sample;
            let y0 = self.b0 * x0 + self.b1 * x1 + self.b2 * x2 - self.a1 * y1 - self.a2 * y2;
            let y0 = if y0.is_finite() { y0 } else { 0.0 };
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = y0;
            *sample = y0;
        }

        // Backward pass (cancels phase delay and doubles rolloff slope)
        x1 = 0.0;
        x2 = 0.0;
        y1 = 0.0;
        y2 = 0.0;
        for (idx, sample) in data.iter_mut().rev().enumerate() {
            if idx.is_multiple_of(FILTER_CANCEL_STRIDE) {
                check_cancelled(cancel)?;
            }
            let x0 = *sample;
            let y0 = self.b0 * x0 + self.b1 * x1 + self.b2 * x2 - self.a1 * y1 - self.a2 * y2;
            let y0 = if y0.is_finite() { y0 } else { 0.0 };
            x2 = x1;
            x1 = x0;
            y2 = y1;
            y1 = y0;
            *sample = y0;
        }

        Ok(())
    }
}

/// Extract per-beat bass pitch class and periodicity confidence from `stems[Bass]`
/// using standard A4 = 440 Hz tuning (`tuning_offset_semitones = 0.0`).
pub fn extract_beat_bass_f0(
    bass: &StereoBuffer,
    beat_times_sec: &[f64],
    cancel: &AtomicBool,
) -> Result<Vec<Option<(PitchClass, f32)>>, CoreError> {
    extract_beat_bass_f0_with_tuning(bass, beat_times_sec, 0.0, cancel)
}

/// Extract per-beat bass pitch class and periodicity confidence from `stems[Bass]`,
/// compensating for a global `tuning_offset_semitones` in `[-0.5, +0.5]` (propagated from
/// `chroma::extract_beat_chroma_with_tuning` so detuned tracks stay pitch-locked across stems).
pub fn extract_beat_bass_f0_with_tuning(
    bass: &StereoBuffer,
    beat_times_sec: &[f64],
    tuning_offset_semitones: f64,
    cancel: &AtomicBool,
) -> Result<Vec<Option<(PitchClass, f32)>>, CoreError> {
    check_cancelled(cancel)?;
    let sample_rate = validate_buffer(bass, "bass")?;
    let sr = f64::from(sample_rate);
    let frames = bass.frames();
    let duration_secs = frames as f64 / sr;

    let spans = beat_spans(beat_times_sec, duration_secs);
    if spans.is_empty() || frames == 0 {
        return Ok(Vec::new());
    }

    let tuning = if tuning_offset_semitones.is_finite() {
        tuning_offset_semitones.clamp(-0.5, 0.5)
    } else {
        0.0
    };

    let mut mono: Vec<f64> = bass
        .left()
        .iter()
        .zip(bass.right())
        .map(|(&l, &r)| 0.5 * (f64::from(sanitize_sample(l)) + f64::from(sanitize_sample(r))))
        .collect();

    check_cancelled(cancel)?;

    // Zero-phase anti-alias LPF at 320 Hz before decimation.
    let lpf = BiquadCoeffs::lowpass(sr, LPF_CUTOFF_HZ);
    lpf.filter_zero_phase(&mut mono, cancel)?;

    let decimation = (sample_rate / TARGET_DECIMATED_SR).max(1) as usize;
    let sr_dec = sr / decimation as f64;
    let mut decimated: Vec<f64> = mono.iter().step_by(decimation).copied().collect();

    // Zero-phase HPF at 28 Hz to eliminate DC offset and sub-audible rumble.
    let hpf = BiquadCoeffs::highpass(sr_dec, HPF_CUTOFF_HZ);
    hpf.filter_zero_phase(&mut decimated, cancel)?;

    let tau_min = ((sr_dec / MAX_BASS_HZ).floor() as usize).max(2);
    let tau_max = ((sr_dec / MIN_BASS_HZ).ceil() as usize).max(tau_min + 2);
    let win_len = ((sr_dec / 22.0).round() as usize).max(tau_max);
    let frame_len = win_len + tau_max + 1;
    let hop_len = (win_len / 2).max(1);
    let edge_margin = (0.015 * sr_dec).round() as usize;

    let mut diff_buf = vec![0.0_f64; tau_max + 1];
    let mut cmndf_buf = vec![0.0_f64; tau_max + 1];
    let mut out = Vec::with_capacity(spans.len());

    if decimated.len() < frame_len {
        return Ok(vec![None; spans.len()]);
    }

    for (beat_idx, &(start_sec, end_sec)) in spans.iter().enumerate() {
        if beat_idx.is_multiple_of(16) {
            check_cancelled(cancel)?;
        }

        let start_idx = ((start_sec * sr_dec).round().max(0.0) as usize).min(decimated.len());
        let end_idx = ((end_sec * sr_dec).round().max(0.0) as usize).min(decimated.len());
        if end_idx <= start_idx {
            out.push(None);
            continue;
        }

        let beat_slice = decimated.get(start_idx..end_idx).unwrap_or(&[]);
        let beat_rms = slice_rms_f64(beat_slice);
        if beat_rms < BASS_SILENCE_RMS {
            out.push(None);
            continue;
        }

        let beat_len = end_idx - start_idx;
        let mut votes = [0.0_f64; 12];
        let mut conf_sums = [0.0_f64; 12];
        let mut conf_counts = [0usize; 12];
        let mut active_windows = 0usize;
        let mut voiced_windows = 0usize;

        if beat_len >= frame_len {
            let (inner_start, inner_end) = if beat_len >= frame_len + 2 * edge_margin {
                (start_idx + edge_margin, end_idx - edge_margin)
            } else {
                (start_idx, end_idx)
            };

            let mut pos = inner_start;
            while pos + frame_len <= inner_end {
                if let Some(window) = decimated.get(pos..pos + frame_len) {
                    evaluate_yin_window(
                        window,
                        win_len,
                        tau_min,
                        tau_max,
                        sr_dec,
                        tuning,
                        &mut diff_buf,
                        &mut cmndf_buf,
                        &mut votes,
                        &mut conf_sums,
                        &mut conf_counts,
                        &mut active_windows,
                        &mut voiced_windows,
                    );
                }
                pos += hop_len;
            }
        } else {
            // Short beat span: center one full YIN window on the beat midpoint.
            let mid = start_idx + beat_len / 2;
            let half = frame_len / 2;
            let w_start = mid
                .saturating_sub(half)
                .min(decimated.len().saturating_sub(frame_len));
            if let Some(window) = decimated.get(w_start..w_start + frame_len) {
                evaluate_yin_window(
                    window,
                    win_len,
                    tau_min,
                    tau_max,
                    sr_dec,
                    tuning,
                    &mut diff_buf,
                    &mut cmndf_buf,
                    &mut votes,
                    &mut conf_sums,
                    &mut conf_counts,
                    &mut active_windows,
                    &mut voiced_windows,
                );
            }
        }

        if active_windows == 0 || voiced_windows == 0 {
            out.push(None);
            continue;
        }

        let total_weight: f64 = votes.iter().sum();
        if total_weight <= 1e-12 {
            out.push(None);
            continue;
        }

        let mut best_pc = 0usize;
        let mut best_weight = -1.0_f64;
        for (pc, &w) in votes.iter().enumerate() {
            if w > best_weight {
                best_weight = w;
                best_pc = pc;
            }
        }

        let best_count = conf_counts.get(best_pc).copied().unwrap_or(0);
        if best_count == 0 {
            out.push(None);
            continue;
        }

        let consistency = (best_weight / total_weight).clamp(0.0, 1.0);
        let mean_yin_conf =
            (conf_sums.get(best_pc).copied().unwrap_or(0.0) / best_count as f64).clamp(0.0, 1.0);
        let voiced_ratio = (voiced_windows as f64 / active_windows as f64).clamp(0.0, 1.0);
        let final_conf = (mean_yin_conf * consistency * voiced_ratio.sqrt()).clamp(0.0, 1.0);

        if final_conf >= MIN_EMIT_CONFIDENCE {
            out.push(Some((
                PitchClass::from_u8(best_pc as u8),
                final_conf as f32,
            )));
        } else {
            out.push(None);
        }
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_yin_window(
    window: &[f64],
    win_len: usize,
    tau_min: usize,
    tau_max: usize,
    sr_dec: f64,
    tuning_offset_semitones: f64,
    diff_buf: &mut [f64],
    cmndf_buf: &mut [f64],
    votes: &mut [f64; 12],
    conf_sums: &mut [f64; 12],
    conf_counts: &mut [usize; 12],
    active_windows: &mut usize,
    voiced_windows: &mut usize,
) {
    let base_slice = window.get(..win_len).unwrap_or(&[]);
    let local_rms = slice_rms_f64(base_slice);
    if local_rms < BASS_SILENCE_RMS {
        return;
    }
    *active_windows += 1;

    if let Some((f0_hz, conf)) = yin_detect_f0(
        window, win_len, tau_min, tau_max, sr_dec, diff_buf, cmndf_buf,
    ) {
        let midi = 69.0 + 12.0 * (f0_hz / 440.0).log2() - tuning_offset_semitones;
        if midi.is_finite() {
            let pc = (midi.round() as i32).rem_euclid(12) as usize;
            *voiced_windows += 1;
            if let Some(v) = votes.get_mut(pc) {
                *v += conf * local_rms;
            }
            if let Some(cs) = conf_sums.get_mut(pc) {
                *cs += conf;
            }
            if let Some(cc) = conf_counts.get_mut(pc) {
                *cc += 1;
            }
        }
    }
}

/// Core YIN estimator returning `(f0_hz, periodicity_confidence)` for one analysis window.
fn yin_detect_f0(
    window: &[f64],
    win_len: usize,
    tau_min: usize,
    tau_max: usize,
    sr_dec: f64,
    diff: &mut [f64],
    cmndf: &mut [f64],
) -> Option<(f64, f64)> {
    if window.len() <= win_len + tau_max || diff.len() <= tau_max || cmndf.len() <= tau_max {
        return None;
    }

    let base = window.get(..win_len)?;
    if let Some(d0) = diff.first_mut() {
        *d0 = 0.0;
    }
    if let Some(c0) = cmndf.first_mut() {
        *c0 = 1.0;
    }

    let mut running_sum = 0.0_f64;
    for tau in 1..=tau_max {
        let shifted = window.get(tau..tau + win_len)?;
        let mut sum_sq = 0.0_f64;
        for (&a, &b) in base.iter().zip(shifted) {
            let delta = a - b;
            sum_sq += delta * delta;
        }
        if let Some(d_slot) = diff.get_mut(tau) {
            *d_slot = sum_sq;
        }
        running_sum += sum_sq;
        let val = if running_sum > 1e-18 {
            sum_sq * (tau as f64) / running_sum
        } else {
            1.0
        };
        if let Some(c_slot) = cmndf.get_mut(tau) {
            *c_slot = val;
        }
    }

    // Pick the lowest-lag valley below YIN_THRESHOLD to avoid sub-harmonic octave errors.
    let mut best_tau: Option<usize> = None;
    let mut tau = tau_min;
    while tau <= tau_max {
        let val = cmndf.get(tau).copied().unwrap_or(1.0);
        if val <= YIN_THRESHOLD {
            while tau < tau_max
                && cmndf.get(tau + 1).copied().unwrap_or(1.0)
                    < cmndf.get(tau).copied().unwrap_or(1.0)
            {
                tau += 1;
            }
            best_tau = Some(tau);
            break;
        }
        tau += 1;
    }

    let tau = best_tau?;
    let y_curr = cmndf.get(tau).copied().unwrap_or(1.0);
    let (refined_tau, valley_val) = if tau > tau_min && tau < tau_max {
        let y_prev = cmndf.get(tau - 1).copied().unwrap_or(y_curr);
        let y_next = cmndf.get(tau + 1).copied().unwrap_or(y_curr);
        let delta = parabolic_peak_offset(y_prev, y_curr, y_next);
        let vertex = (y_curr - 0.25 * (y_prev - y_next) * delta).clamp(0.0, 1.0);
        (tau as f64 + delta, vertex)
    } else {
        (tau as f64, y_curr.clamp(0.0, 1.0))
    };

    if !refined_tau.is_finite() || refined_tau <= 0.0 {
        return None;
    }

    let f0_hz = sr_dec / refined_tau;
    if !(MIN_BASS_HZ..=MAX_BASS_HZ).contains(&f0_hz) {
        return None;
    }

    let confidence = (1.0 - valley_val).clamp(0.0, 1.0);
    Some((f0_hz, confidence))
}

fn slice_rms_f64(slice: &[f64]) -> f64 {
    if slice.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = slice.iter().map(|&v| v * v).sum();
    (sum_sq / slice.len() as f64).sqrt()
}
