//! Beat-synchronous harmonic chromagram extracted exclusively from `stems[Other]`.
//!
//! Excludes `drums` transient noise and `vocals` vibrato/melisma, refines spectral peaks
//! via log-magnitude parabolic interpolation, estimates global tuning offset (±50 cents around
//! A4 = 440 Hz), maps peak magnitudes with Gaussian pitch-class weighting, and median-pools
//! per beat in `f64` precision before L2 normalization.

use crate::{beat_spans, check_cancelled, parabolic_peak_offset, sanitize_sample, validate_buffer};
use realfft::RealFftPlanner;
use std::f64::consts::TAU;
use std::sync::atomic::AtomicBool;
use stemforge_core::{CoreError, StereoBuffer};

const MIN_FREQ_HZ: f64 = 65.0; // ~C2
const MAX_FREQ_HZ: f64 = 1200.0; // ~D6
const PITCH_SIGMA_SEMITONES: f64 = 0.25;
const SILENCE_RMS_THRESHOLD: f32 = 0.002;
const TUNING_BINS: usize = 100; // 1 cent per bin across [-50, +50) cents

#[derive(Debug, Clone, Copy)]
struct SpectralPeak {
    freq_hz: f64,
    magnitude: f64,
}

/// Beat-synchronized `(l2_normalized_chroma, rms_energy)` tuple.
pub type BeatChroma = ([f32; 12], f32);

/// Extract beat-synchronized `(normalized_chroma, rms_energy)` pairs from `stems[Other]`.
///
/// Each element corresponds 1-to-1 with the beat intervals derived from `beat_times_sec`
/// and `other.duration_secs()`. Beats below the silence threshold return an all-zero chroma.
pub fn extract_beat_chroma(
    other: &StereoBuffer,
    beat_times_sec: &[f64],
    cancel: &AtomicBool,
) -> Result<Vec<BeatChroma>, CoreError> {
    extract_beat_chroma_with_tuning(other, beat_times_sec, cancel).map(|(chroma, _)| chroma)
}

/// Extract beat-synchronized `(normalized_chroma, rms_energy)` pairs AND the estimated global
/// tuning offset in `[-0.5, +0.5]` semitones relative to A4 = 440 Hz (for propagation into
/// `bass::extract_beat_bass_f0_with_tuning`).
pub fn extract_beat_chroma_with_tuning(
    other: &StereoBuffer,
    beat_times_sec: &[f64],
    cancel: &AtomicBool,
) -> Result<(Vec<BeatChroma>, f64), CoreError> {
    check_cancelled(cancel)?;
    let sample_rate = validate_buffer(other, "other")?;
    let sr = f64::from(sample_rate);
    let frames = other.frames();
    let duration_secs = frames as f64 / sr;

    let spans = beat_spans(beat_times_sec, duration_secs);
    if spans.is_empty() || frames == 0 {
        return Ok((Vec::new(), 0.0));
    }

    let mono: Vec<f32> = other
        .left()
        .iter()
        .zip(other.right())
        .map(|(&l, &r)| {
            let m = 0.5 * (f64::from(sanitize_sample(l)) + f64::from(sanitize_sample(r)));
            m as f32
        })
        .collect();

    let (fft_size, hop_size) = choose_fft_params(sample_rate);
    let (frame_times, frame_peaks) = extract_spectral_peaks(&mono, sr, fft_size, hop_size, cancel)?;

    check_cancelled(cancel)?;

    let tuning_offset_semitones = estimate_tuning_offset(&frame_peaks);
    let frame_chromas = project_peaks_to_chroma(&frame_peaks, tuning_offset_semitones);

    let mut result = Vec::with_capacity(spans.len());
    for (idx, &(start_sec, end_sec)) in spans.iter().enumerate() {
        if idx.is_multiple_of(32) {
            check_cancelled(cancel)?;
        }

        let start_sample = ((start_sec * sr).round().max(0.0) as usize).min(frames);
        let end_sample = ((end_sec * sr).round().max(0.0) as usize).min(frames);
        let rms = slice_rms(mono.get(start_sample..end_sample).unwrap_or(&[]));

        if rms < SILENCE_RMS_THRESHOLD {
            result.push(([0.0_f32; 12], rms));
            continue;
        }

        let first_frame = frame_times.partition_point(|&t| t < start_sec);
        let last_frame = frame_times.partition_point(|&t| t < end_sec);

        let pooled = if first_frame < last_frame {
            let slice = frame_chromas.get(first_frame..last_frame).unwrap_or(&[]);
            median_pool_chroma(slice)
        } else {
            let mid = 0.5 * (start_sec + end_sec);
            let nearest = nearest_frame_index(&frame_times, mid);
            frame_chromas.get(nearest).copied().unwrap_or([0.0_f64; 12])
        };

        let normalized = l2_normalize_chroma(pooled);
        result.push((normalized, rms));
    }

    Ok((result, tuning_offset_semitones))
}

/// Choose rate-aware power-of-two FFT size (`N = 8192`, `hop = 2048` @ 44.1 kHz).
fn choose_fft_params(sample_rate: u32) -> (usize, usize) {
    let ratio = f64::from(sample_rate) / 44_100.0;
    let target = (8192.0 * ratio).clamp(1024.0, 16384.0);
    let exp = target.log2().round() as u32;
    let fft_size = (1usize << exp).clamp(1024, 16384);
    let hop_size = (fft_size / 4).max(256);
    (fft_size, hop_size)
}

fn extract_spectral_peaks(
    mono: &[f32],
    sr: f64,
    fft_size: usize,
    hop_size: usize,
    cancel: &AtomicBool,
) -> Result<(Vec<f64>, Vec<Vec<SpectralPeak>>), CoreError> {
    let num_frames = mono.len().div_ceil(hop_size);
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(fft_size);

    let hann: Vec<f32> = (0..fft_size)
        .map(|n| (0.5 * (1.0 - (TAU * n as f64 / fft_size as f64).cos())) as f32)
        .collect();

    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut powers = vec![0.0_f64; spectrum.len()];

    let bin_hz = sr / fft_size as f64;
    let max_bin = spectrum.len().saturating_sub(2);
    let k_min = ((MIN_FREQ_HZ / bin_hz).floor() as usize).clamp(1, max_bin);
    let k_max = ((MAX_FREQ_HZ / bin_hz).ceil() as usize).clamp(k_min, max_bin);

    let half_n = (fft_size / 2) as isize;
    let len_isize = mono.len() as isize;

    let mut frame_times = Vec::with_capacity(num_frames);
    let mut frame_peaks = Vec::with_capacity(num_frames);

    for frame_idx in 0..num_frames {
        if frame_idx.is_multiple_of(32) {
            check_cancelled(cancel)?;
        }

        let center = (frame_idx * hop_size) as isize;
        let start = center - half_n;
        frame_times.push((frame_idx * hop_size) as f64 / sr);

        for (n, (dst, &w)) in input.iter_mut().zip(&hann).enumerate() {
            let src_idx = start + n as isize;
            let sample = if src_idx >= 0 && src_idx < len_isize {
                mono.get(src_idx as usize).copied().unwrap_or(0.0)
            } else {
                0.0
            };
            *dst = sample * w;
        }

        r2c.process_with_scratch(&mut input, &mut spectrum, &mut scratch)
            .map_err(|e| CoreError::Dsp(format!("chromagram FFT failed: {e}")))?;

        let mut max_power = 0.0_f64;
        for (bin, p_slot) in spectrum.iter().zip(&mut powers) {
            let re = f64::from(bin.re);
            let im = f64::from(bin.im);
            let p = re * re + im * im;
            let safe_p = if p.is_finite() { p } else { 0.0 };
            *p_slot = safe_p;
            if safe_p > max_power {
                max_power = safe_p;
            }
        }

        let mut peaks = Vec::new();
        if max_power <= 1e-18 {
            frame_peaks.push(peaks);
            continue;
        }

        let noise_floor = max_power * 1e-5;
        for k in k_min..=k_max {
            let p_prev = powers.get(k - 1).copied().unwrap_or(0.0);
            let p_curr = powers.get(k).copied().unwrap_or(0.0);
            let p_next = powers.get(k + 1).copied().unwrap_or(0.0);

            if p_curr > noise_floor && p_curr >= p_prev && p_curr >= p_next {
                // Parabolic interpolation on log-power (equivalent to 2x log-magnitude for Hann lobes).
                let y_prev = (p_prev + 1e-24).ln();
                let y_curr = (p_curr + 1e-24).ln();
                let y_next = (p_next + 1e-24).ln();
                let delta = parabolic_peak_offset(y_prev, y_curr, y_next);
                let freq_hz = (k as f64 + delta) * bin_hz;
                if (MIN_FREQ_HZ..=MAX_FREQ_HZ).contains(&freq_hz) {
                    // Magnitude (RMS across main lobe triplet) preserves -3..-4.5 dB chord tones
                    // such as 7ths without collapsing 7th chords into plain triads.
                    let lobe_power = p_prev + p_curr + p_next;
                    let magnitude = lobe_power.sqrt();
                    if magnitude.is_finite() && magnitude > 0.0 {
                        peaks.push(SpectralPeak { freq_hz, magnitude });
                    }
                }
            }
        }

        frame_peaks.push(peaks);
    }

    Ok((frame_times, frame_peaks))
}

/// Estimate global tuning deviation in `[-0.5, +0.5]` semitones relative to A4 = 440 Hz.
fn estimate_tuning_offset(frame_peaks: &[Vec<SpectralPeak>]) -> f64 {
    let mut hist = [0.0_f64; TUNING_BINS];
    let mut total_weight = 0.0_f64;

    for peaks in frame_peaks {
        for peak in peaks {
            if peak.freq_hz <= 0.0 || !peak.magnitude.is_finite() || peak.magnitude <= 0.0 {
                continue;
            }
            let midi = 69.0 + 12.0 * (peak.freq_hz / 440.0).log2();
            if !midi.is_finite() {
                continue;
            }
            let dev = midi - midi.round(); // [-0.5, +0.5] semitones
            let shifted = (dev + 0.5).rem_euclid(1.0);
            let bin = ((shifted * TUNING_BINS as f64).floor() as usize).min(TUNING_BINS - 1);
            if let Some(slot) = hist.get_mut(bin) {
                *slot += peak.magnitude;
            }
            total_weight += peak.magnitude;
        }
    }

    if total_weight <= 1e-18 {
        return 0.0;
    }

    // Circularly smooth histogram with a 5-cent triangular kernel before peak selection.
    let mut best_bin = TUNING_BINS / 2;
    let mut best_val = -1.0_f64;
    let weights = [1.0_f64, 2.0, 3.0, 2.0, 1.0];

    for b in 0..TUNING_BINS {
        let mut smoothed = 0.0_f64;
        for (offset_idx, &w) in weights.iter().enumerate() {
            let signed = offset_idx as isize - 2;
            let idx = (b as isize + signed).rem_euclid(TUNING_BINS as isize) as usize;
            smoothed += w * hist.get(idx).copied().unwrap_or(0.0);
        }
        if smoothed > best_val {
            best_val = smoothed;
            best_bin = b;
        }
    }

    // Center of bin `best_bin` mapped back to [-0.5, +0.5] semitones.
    let offset = ((best_bin as f64 + 0.5) / TUNING_BINS as f64) - 0.5;
    // Ignore tiny noise drift within ±2 cents of standard A440.
    if offset.abs() < 0.02 {
        0.0
    } else {
        offset.clamp(-0.5, 0.5)
    }
}

/// Map tuning-compensated spectral peaks onto 12 pitch classes with Gaussian weighting in `f64`.
fn project_peaks_to_chroma(
    frame_peaks: &[Vec<SpectralPeak>],
    tuning_offset_semitones: f64,
) -> Vec<[f64; 12]> {
    let inv_two_sigma_sq = 0.5 / (PITCH_SIGMA_SEMITONES * PITCH_SIGMA_SEMITONES);
    let mut chromas = Vec::with_capacity(frame_peaks.len());

    for peaks in frame_peaks {
        let mut bins = [0.0_f64; 12];
        for peak in peaks {
            if peak.freq_hz <= 0.0 || !peak.magnitude.is_finite() || peak.magnitude <= 0.0 {
                continue;
            }
            let midi_adj = 69.0 + 12.0 * (peak.freq_hz / 440.0).log2() - tuning_offset_semitones;
            if !midi_adj.is_finite() {
                continue;
            }
            let pc_cont = midi_adj.rem_euclid(12.0);
            for (pc, slot) in bins.iter_mut().enumerate() {
                let mut diff = pc_cont - pc as f64;
                if diff > 6.0 {
                    diff -= 12.0;
                } else if diff < -6.0 {
                    diff += 12.0;
                }
                if diff.abs() <= 1.5 {
                    let weight = (-diff * diff * inv_two_sigma_sq).exp();
                    *slot += peak.magnitude * weight;
                }
            }
        }
        chromas.push(bins);
    }

    chromas
}

fn median_pool_chroma(frames: &[[f64; 12]]) -> [f64; 12] {
    if frames.is_empty() {
        return [0.0_f64; 12];
    }
    let mut out = [0.0_f64; 12];
    let mut scratch = Vec::with_capacity(frames.len());
    let mid = frames.len() / 2;

    for (pc, dst) in out.iter_mut().enumerate() {
        scratch.clear();
        for frame in frames {
            let v = frame.get(pc).copied().unwrap_or(0.0);
            scratch.push(if v.is_finite() && v > 0.0 { v } else { 0.0 });
        }
        scratch.sort_by(f64::total_cmp);
        *dst = if scratch.len().is_multiple_of(2) {
            let lo = scratch.get(mid.saturating_sub(1)).copied().unwrap_or(0.0);
            let hi = scratch.get(mid).copied().unwrap_or(0.0);
            0.5 * (lo + hi)
        } else {
            scratch.get(mid).copied().unwrap_or(0.0)
        };
    }

    out
}

fn l2_normalize_chroma(chroma: [f64; 12]) -> [f32; 12] {
    let mut sanitized = [0.0_f64; 12];
    let mut max_val = 0.0_f64;
    for (dst, &src) in sanitized.iter_mut().zip(&chroma) {
        let v = if src.is_finite() && src > 0.0 {
            src
        } else {
            0.0
        };
        *dst = v;
        if v > max_val {
            max_val = v;
        }
    }
    if max_val <= 1e-18 {
        return [0.0_f32; 12];
    }

    // Scale by max_val before squaring so extreme finite amplitudes cannot overflow f64.
    let norm_sq: f64 = sanitized
        .iter()
        .map(|&v| {
            let s = v / max_val;
            s * s
        })
        .sum();
    let norm = norm_sq.sqrt() * max_val;
    if !norm.is_finite() || norm <= 1e-18 {
        return [0.0_f32; 12];
    }

    let mut out = [0.0_f32; 12];
    for (dst, &src) in out.iter_mut().zip(&sanitized) {
        let ratio = (src / norm).clamp(0.0, 1.0);
        *dst = if ratio.is_finite() { ratio as f32 } else { 0.0 };
    }
    out
}

fn slice_rms(slice: &[f32]) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = slice
        .iter()
        .map(|&s| {
            let v = f64::from(sanitize_sample(s));
            v * v
        })
        .sum();
    let rms = (sum_sq / slice.len() as f64).sqrt();
    if rms.is_finite() {
        rms.min(f64::from(f32::MAX)) as f32
    } else {
        0.0
    }
}

fn nearest_frame_index(frame_times: &[f64], target_sec: f64) -> usize {
    if frame_times.is_empty() {
        return 0;
    }
    let idx = frame_times.partition_point(|&t| t < target_sec);
    if idx == 0 {
        0
    } else if idx >= frame_times.len() {
        frame_times.len() - 1
    } else {
        let prev = frame_times.get(idx - 1).copied().unwrap_or(0.0);
        let curr = frame_times.get(idx).copied().unwrap_or(0.0);
        if (target_sec - prev).abs() <= (curr - target_sec).abs() {
            idx - 1
        } else {
            idx
        }
    }
}
