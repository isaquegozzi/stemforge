//! Stem-aware beat grid extraction primarily from `stems[Drums]`,
//! with automatic fallback to `drums + bass + other` for drumless tracks.

use crate::{check_cancelled, parabolic_peak_offset, sanitize_sample, validate_stems};
use realfft::RealFftPlanner;
use std::f64::consts::TAU;
use std::sync::atomic::AtomicBool;
use stemforge_core::{BeatGrid, CoreError, StemKind, StereoBuffer};

const DRUMS_SILENCE_RMS: f64 = 0.005;
const TRACK_SILENCE_RMS: f64 = 0.001;
const MIN_BPM: f64 = 60.0;
const MAX_BPM: f64 = 200.0;
const DEFAULT_BPM: f64 = 120.0;
const PRIOR_CENTER_BPM: f64 = 118.0;
const PRIOR_SIGMA_OCTAVES: f64 = 0.85;
const DP_TIGHTNESS: f64 = 100.0;
const HALF_LAG_ACF_PROMOTE_RATIO: f64 = 0.55;
const HALF_BEAT_ENERGY_PROMOTE_RATIO: f64 = 0.50;

/// Extract a strictly monotonic beat grid and 4/4 downbeat phase from 4 separated stems.
///
/// Primarily analyzes `stems[StemKind::Drums]`. If the drums stem is near-silent (`rms < 0.005`),
/// falls back to the mono sum of `drums + bass + other`. If the track is silent or shorter than
/// `1.0 s`, returns a safe default 120 BPM beat grid covering the track duration.
pub fn extract_beat_grid(
    stems: &[StereoBuffer; 4],
    cancel: &AtomicBool,
) -> Result<BeatGrid, CoreError> {
    check_cancelled(cancel)?;
    let (sample_rate, frames) = validate_stems(stems)?;
    let sr = f64::from(sample_rate);
    let duration_secs = frames as f64 / sr;

    if frames == 0 || duration_secs < 1.0 {
        return Ok(default_beat_grid(duration_secs));
    }

    let drums = &stems[StemKind::Drums.index()];
    let drums_rms = sanitized_stereo_rms(drums);

    let mono = if drums_rms >= DRUMS_SILENCE_RMS {
        stereo_to_mono(drums)
    } else {
        let bass = &stems[StemKind::Bass.index()];
        let other = &stems[StemKind::Other.index()];
        sum_three_stems_mono(drums, bass, other)
    };

    check_cancelled(cancel)?;

    if mono_rms(&mono) < TRACK_SILENCE_RMS {
        return Ok(default_beat_grid(duration_secs));
    }

    let (fft_size, hop_size) = choose_beat_fft_params(sample_rate);
    let onset_raw = compute_spectral_flux(&mono, fft_size, hop_size, cancel)?;
    if onset_raw.len() < 4 {
        return Ok(default_beat_grid(duration_secs));
    }

    let fps = sr / hop_size as f64;
    let onset_norm = normalize_onset_envelope(&onset_raw, fps);
    let peak_norm = onset_norm
        .iter()
        .copied()
        .fold(0.0_f64, |acc, v| if v > acc { v } else { acc });
    if peak_norm <= 1e-12 {
        return Ok(default_beat_grid(duration_secs));
    }

    check_cancelled(cancel)?;

    let (bpm, beat_period_frames) = estimate_tempo(&onset_norm, fps, cancel)?;
    let beat_frames = track_beats_dp(&onset_norm, beat_period_frames, cancel)?;

    if beat_frames.is_empty() {
        return Ok(default_beat_grid(duration_secs));
    }

    let (surviving_frames, beat_times_sec) =
        refine_beat_times(&beat_frames, &onset_raw, fps, duration_secs);
    if beat_times_sec.is_empty() {
        return Ok(default_beat_grid(duration_secs));
    }

    let downbeat_indices = select_downbeats(&surviving_frames, &onset_raw, fps);

    Ok(BeatGrid {
        bpm,
        time_signature_num: 4,
        beat_times_sec,
        downbeat_indices,
    })
}

/// Choose rate-aware `(fft_size, hop_size)` targeting ~46 ms window / ~11.6 ms hop.
fn choose_beat_fft_params(sample_rate: u32) -> (usize, usize) {
    if sample_rate <= 16_000 {
        (512, 128)
    } else if sample_rate <= 32_000 {
        (1024, 256)
    } else if sample_rate <= 64_000 {
        (2048, 512)
    } else if sample_rate <= 128_000 {
        (4096, 1024)
    } else {
        (8192, 2048)
    }
}

fn default_beat_grid(duration_secs: f64) -> BeatGrid {
    if !duration_secs.is_finite() || duration_secs <= 0.0 {
        return BeatGrid {
            bpm: DEFAULT_BPM,
            time_signature_num: 4,
            beat_times_sec: Vec::new(),
            downbeat_indices: Vec::new(),
        };
    }

    let period = 60.0 / DEFAULT_BPM;
    let mut beat_times_sec = Vec::new();
    let mut idx = 0usize;
    loop {
        let t = idx as f64 * period;
        if t >= duration_secs {
            break;
        }
        beat_times_sec.push(t);
        idx += 1;
    }
    if beat_times_sec.is_empty() {
        beat_times_sec.push(0.0);
    }

    let downbeat_indices: Vec<usize> = (0..beat_times_sec.len()).step_by(4).collect();
    BeatGrid {
        bpm: DEFAULT_BPM,
        time_signature_num: 4,
        beat_times_sec,
        downbeat_indices,
    }
}

fn sanitized_stereo_rms(buf: &StereoBuffer) -> f64 {
    let frames = buf.frames();
    if frames == 0 {
        return 0.0;
    }
    let sum_sq: f64 = buf
        .left()
        .iter()
        .zip(buf.right())
        .map(|(&l, &r)| {
            let ls = f64::from(sanitize_sample(l));
            let rs = f64::from(sanitize_sample(r));
            ls * ls + rs * rs
        })
        .sum();
    (sum_sq / (2.0 * frames as f64)).sqrt()
}

fn stereo_to_mono(buf: &StereoBuffer) -> Vec<f32> {
    buf.left()
        .iter()
        .zip(buf.right())
        .map(|(&l, &r)| {
            let m = 0.5 * (f64::from(sanitize_sample(l)) + f64::from(sanitize_sample(r)));
            m as f32
        })
        .collect()
}

fn sum_three_stems_mono(a: &StereoBuffer, b: &StereoBuffer, c: &StereoBuffer) -> Vec<f32> {
    let frames = a.frames();
    let mut out = Vec::with_capacity(frames);
    let al = a.left();
    let ar = a.right();
    let bl = b.left();
    let br = b.right();
    let cl = c.left();
    let cr = c.right();
    let max_f32 = f64::from(f32::MAX);

    for i in 0..frames {
        let ma = 0.5
            * (f64::from(sanitize_sample(al.get(i).copied().unwrap_or(0.0)))
                + f64::from(sanitize_sample(ar.get(i).copied().unwrap_or(0.0))));
        let mb = 0.5
            * (f64::from(sanitize_sample(bl.get(i).copied().unwrap_or(0.0)))
                + f64::from(sanitize_sample(br.get(i).copied().unwrap_or(0.0))));
        let mc = 0.5
            * (f64::from(sanitize_sample(cl.get(i).copied().unwrap_or(0.0)))
                + f64::from(sanitize_sample(cr.get(i).copied().unwrap_or(0.0))));
        out.push((ma + mb + mc).clamp(-max_f32, max_f32) as f32);
    }
    out
}

fn mono_rms(mono: &[f32]) -> f64 {
    if mono.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = mono
        .iter()
        .map(|&s| {
            let v = f64::from(sanitize_sample(s));
            v * v
        })
        .sum();
    (sum_sq / mono.len() as f64).sqrt()
}

/// Compute half-wave rectified Parseval-energy spectral flux using centered Hann-windowed `realfft`.
fn compute_spectral_flux(
    mono: &[f32],
    fft_size: usize,
    hop_size: usize,
    cancel: &AtomicBool,
) -> Result<Vec<f64>, CoreError> {
    let num_frames = mono.len().div_ceil(hop_size);
    let mut planner = RealFftPlanner::<f32>::new();
    let r2c = planner.plan_fft_forward(fft_size);

    let hann: Vec<f32> = (0..fft_size)
        .map(|n| (0.5 * (1.0 - (TAU * n as f64 / fft_size as f64).cos())) as f32)
        .collect();

    let mut input = r2c.make_input_vec();
    let mut spectrum = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut prev_power = vec![0.0_f64; spectrum.len()];
    let mut flux = Vec::with_capacity(num_frames);

    let half_n = (fft_size / 2) as isize;
    let len_isize = mono.len() as isize;

    for frame_idx in 0..num_frames {
        if frame_idx.is_multiple_of(64) {
            check_cancelled(cancel)?;
        }

        let center = (frame_idx * hop_size) as isize;
        let start = center - half_n;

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
            .map_err(|e| CoreError::Dsp(format!("beat spectral flux FFT failed: {e}")))?;

        let mut pos_power_diff = 0.0_f64;
        for (bin, prev) in spectrum.iter().zip(&mut prev_power) {
            let re = f64::from(bin.re);
            let im = f64::from(bin.im);
            let power = re * re + im * im;
            if power.is_finite() {
                if power > *prev {
                    pos_power_diff += power - *prev;
                }
                *prev = power;
            }
        }

        let val = pos_power_diff.sqrt();
        flux.push(if val.is_finite() { val } else { 0.0 });
    }

    Ok(flux)
}

/// Remove local DC floor via moving-average subtraction, half-wave rectify, and peak-normalize.
fn normalize_onset_envelope(raw: &[f64], fps: f64) -> Vec<f64> {
    let n = raw.len();
    if n == 0 {
        return Vec::new();
    }

    let half_win = ((0.15 * fps).round() as usize).max(1);
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0_f64);
    let mut acc = 0.0_f64;
    for &v in raw {
        acc += if v.is_finite() { v } else { 0.0 };
        prefix.push(acc);
    }

    let mut out = Vec::with_capacity(n);
    let mut max_val = 0.0_f64;
    for (i, &v) in raw.iter().enumerate() {
        let lo = i.saturating_sub(half_win);
        let hi = (i + half_win + 1).min(n);
        let sum = prefix.get(hi).copied().unwrap_or(0.0) - prefix.get(lo).copied().unwrap_or(0.0);
        let local_mean = sum / (hi - lo).max(1) as f64;
        let rectified = (v - local_mean).max(0.0);
        if rectified > max_val {
            max_val = rectified;
        }
        out.push(rectified);
    }

    if max_val > 1e-12 {
        for v in &mut out {
            *v /= max_val;
        }
    }

    out
}

fn tempo_prior(bpm: f64) -> f64 {
    if !bpm.is_finite() || bpm <= 0.0 {
        return 0.0;
    }
    let oct_diff = (bpm / PRIOR_CENTER_BPM).log2();
    (-0.5 * (oct_diff / PRIOR_SIGMA_OCTAVES).powi(2)).exp()
}

/// Estimate exact tempo in `60..=200 BPM` via harmonic-weighted autocorrelation,
/// log-Gaussian tempo prior, genuine harmonic-octave disambiguation, and multi-harmonic
/// parabolic lag interpolation.
fn estimate_tempo(onset: &[f64], fps: f64, cancel: &AtomicBool) -> Result<(f64, f64), CoreError> {
    let n = onset.len();
    let lag_min = ((60.0 / MAX_BPM) * fps).floor().max(2.0) as usize;
    let lag_max_bpm = ((60.0 / MIN_BPM) * fps).ceil() as usize;

    if lag_min >= n || lag_max_bpm < lag_min {
        let period = (60.0 / DEFAULT_BPM) * fps;
        return Ok((DEFAULT_BPM, period));
    }

    let max_eval_lag = (lag_max_bpm.saturating_mul(4) + 4).min(n.saturating_sub(1));
    let mut acf = vec![0.0_f64; max_eval_lag + 1];
    let half_n = (0.5 * n as f64).max(1.0);

    for (lag, slot) in acf.iter_mut().enumerate().skip(1) {
        if lag.is_multiple_of(64) {
            check_cancelled(cancel)?;
        }
        let overlap = n.saturating_sub(lag);
        if overlap < 4 {
            continue;
        }
        let mut sum = 0.0_f64;
        let left_slice = onset.get(..overlap).unwrap_or(&[]);
        let right_slice = onset.get(lag..lag + overlap).unwrap_or(&[]);
        for (&a, &b) in left_slice.iter().zip(right_slice) {
            sum += a * b;
        }
        let overlap_conf = (overlap as f64 / half_n).min(1.0);
        *slot = (sum / overlap as f64) * overlap_conf;
    }

    let search_max = lag_max_bpm.min(max_eval_lag);
    let mut best_lag = lag_min;
    let mut best_score = -1.0_f64;

    for lag in lag_min..=search_max {
        let bpm = 60.0 * fps / lag as f64;
        if !(MIN_BPM..=MAX_BPM).contains(&bpm) {
            continue;
        }
        let r1 = acf.get(lag).copied().unwrap_or(0.0);
        let r2 = acf.get(lag.saturating_mul(2)).copied().unwrap_or(0.0);
        let r3 = acf.get(lag.saturating_mul(3)).copied().unwrap_or(0.0);
        let r4 = acf.get(lag.saturating_mul(4)).copied().unwrap_or(0.0);

        let comb = r1 + 0.5 * r2 + 0.25 * r3 + 0.25 * r4;
        let score = tempo_prior(bpm) * comb;
        if score > best_score {
            best_score = score;
            best_lag = lag;
        }
    }

    if best_score <= 1e-12 {
        let period = (60.0 / DEFAULT_BPM) * fps;
        return Ok((DEFAULT_BPM, period));
    }

    // Harmonic-octave disambiguation: if `best_lag` landed on a half-time subharmonic (e.g.
    // 87.5 BPM on a 175 BPM track or 95 BPM on a 190 BPM track) because of the log-Gaussian
    // prior, check whether `best_lag / 2` has BOTH a strong distinct ACF peak AND comparable
    // onset flux energy at half-beat midpoints (unlike 90 BPM with silent/weak subdivisions).
    best_lag = disambiguate_double_tempo(best_lag, lag_min, search_max, &acf, onset, fps);

    // Sub-frame parabolic refinement across fundamental and strong multiples (1x..=4x).
    let mut weighted_lag_sum = 0.0_f64;
    let mut total_weight = 0.0_f64;
    let ref_acf = acf
        .get(best_lag)
        .copied()
        .unwrap_or(0.0)
        .max(acf.get(best_lag.saturating_mul(2)).copied().unwrap_or(0.0))
        .max(acf.get(best_lag.saturating_mul(4)).copied().unwrap_or(0.0));
    let peak_floor = ref_acf * 0.10;

    for mult in 1usize..=4 {
        let target = best_lag.saturating_mul(mult);
        if target < 2 || target + 2 > max_eval_lag {
            continue;
        }
        let lo = target.saturating_sub(2).max(1);
        let hi = (target + 2).min(max_eval_lag.saturating_sub(1));
        let mut local_idx = target;
        let mut local_val = -1.0_f64;
        for idx in lo..=hi {
            let v = acf.get(idx).copied().unwrap_or(0.0);
            if v > local_val {
                local_val = v;
                local_idx = idx;
            }
        }
        if local_val <= peak_floor {
            continue;
        }
        let y_prev = acf.get(local_idx.saturating_sub(1)).copied().unwrap_or(0.0);
        let y_curr = local_val;
        let y_next = acf.get(local_idx + 1).copied().unwrap_or(0.0);
        if y_curr >= y_prev && y_curr >= y_next {
            let refined_k = local_idx as f64 + parabolic_peak_offset(y_prev, y_curr, y_next);
            let est_lag = refined_k / mult as f64;
            let weight = local_val * mult as f64;
            weighted_lag_sum += est_lag * weight;
            total_weight += weight;
        }
    }

    let refined_lag = if total_weight > 1e-12 {
        weighted_lag_sum / total_weight
    } else {
        best_lag as f64
    };

    let bpm = (60.0 * fps / refined_lag).clamp(MIN_BPM, MAX_BPM);
    let period_frames = 60.0 * fps / bpm;
    Ok((bpm, period_frames))
}

/// Inspect `best_lag / 2` (within `±1` lag) and promote to double-tempo when `2 * bpm <= MAX_BPM`
/// and both autocorrelation and onset-envelope midpoint energy confirm genuine beats at every
/// half-lag rather than empty or weak subdivisions.
fn disambiguate_double_tempo(
    best_lag: usize,
    lag_min: usize,
    search_max: usize,
    acf: &[f64],
    onset: &[f64],
    fps: f64,
) -> usize {
    let acf_best = acf.get(best_lag).copied().unwrap_or(0.0);
    if acf_best <= 1e-9 {
        return best_lag;
    }

    let half_target = (best_lag as f64 * 0.5).round() as usize;
    if half_target < lag_min {
        return best_lag;
    }

    let lo = half_target.saturating_sub(1).max(lag_min);
    let hi = (half_target + 1).min(search_max);
    let mut half_lag = half_target;
    let mut acf_half = -1.0_f64;

    for lag in lo..=hi {
        let bpm = 60.0 * fps / lag as f64;
        if bpm > MAX_BPM + 1.0 {
            continue;
        }
        let v = acf.get(lag).copied().unwrap_or(0.0);
        if v > acf_half {
            acf_half = v;
            half_lag = lag;
        }
    }

    if acf_half < HALF_LAG_ACF_PROMOTE_RATIO * acf_best {
        return best_lag;
    }

    // Confirm `half_lag` is a distinct periodic peak separated from `best_lag` by a clear valley
    // around 0.75 * best_lag (rules out smooth/monotonic ACF tails).
    let valley_lo = (half_lag + 2).min(best_lag);
    let valley_hi = best_lag.saturating_sub(2);
    if valley_lo <= valley_hi {
        let mut valley_min = f64::INFINITY;
        for lag in valley_lo..=valley_hi {
            let v = acf.get(lag).copied().unwrap_or(0.0);
            if v < valley_min {
                valley_min = v;
            }
        }
        if valley_min > 0.75 * acf_half {
            return best_lag;
        }
    }

    // Verify onset flux energy at half-beat midpoints is comparable to main-beat onsets.
    let (main_energy, mid_energy) = main_vs_midpoint_onset_energy(onset, best_lag, half_lag);
    if main_energy > 1e-9 && mid_energy >= HALF_BEAT_ENERGY_PROMOTE_RATIO * main_energy {
        half_lag
    } else {
        best_lag
    }
}

/// Find the strongest grid phase for `period` and compare mean onset peak energy at main grid
/// points versus half-beat midpoints (`+ half_period`).
fn main_vs_midpoint_onset_energy(onset: &[f64], period: usize, half_period: usize) -> (f64, f64) {
    if onset.is_empty() || period == 0 {
        return (0.0, 0.0);
    }

    let n = onset.len();
    let max_phase = period.min(n);
    let mut best_phase = 0usize;
    let mut best_main_mean = -1.0_f64;

    for phase in 0..max_phase {
        let mut sum = 0.0_f64;
        let mut count = 0usize;
        let mut pos = phase;
        while pos < n {
            sum += local_peak_radius1(onset, pos);
            count += 1;
            pos += period;
        }
        if count > 0 {
            let mean = sum / count as f64;
            if mean > best_main_mean {
                best_main_mean = mean;
                best_phase = phase;
            }
        }
    }

    let mut mid_sum = 0.0_f64;
    let mut mid_count = 0usize;
    let mut pos = best_phase + half_period;
    while pos < n {
        mid_sum += local_peak_radius1(onset, pos);
        mid_count += 1;
        pos += period;
    }

    let mid_mean = if mid_count > 0 {
        mid_sum / mid_count as f64
    } else {
        0.0
    };
    (best_main_mean.max(0.0), mid_mean)
}

#[inline]
fn local_peak_radius1(onset: &[f64], pos: usize) -> f64 {
    let lo = pos.saturating_sub(1);
    let hi = (pos + 1).min(onset.len().saturating_sub(1));
    let mut best = 0.0_f64;
    for i in lo..=hi {
        let v = onset.get(i).copied().unwrap_or(0.0);
        if v > best {
            best = v;
        }
    }
    best
}

/// Ellis-style dynamic programming beat tracker aligning beats to onset peaks with smooth
/// log-period transition penalty.
fn track_beats_dp(
    onset: &[f64],
    period_frames: f64,
    cancel: &AtomicBool,
) -> Result<Vec<usize>, CoreError> {
    let n = onset.len();
    if n == 0 || !period_frames.is_finite() || period_frames <= 1.0 {
        return Ok(Vec::new());
    }

    let min_step = ((0.55 * period_frames).round() as usize).max(1);
    let max_step = ((1.75 * period_frames).round() as usize).max(min_step + 1);
    let start_window = ((1.5 * period_frames).round() as usize).max(1);

    let mut cum_score = vec![0.0_f64; n];
    let mut backlink: Vec<Option<usize>> = vec![None; n];

    for t in 0..n {
        if t.is_multiple_of(256) {
            check_cancelled(cancel)?;
        }
        let o_t = onset.get(t).copied().unwrap_or(0.0);

        if t < min_step {
            if let Some(slot) = cum_score.get_mut(t) {
                *slot = o_t;
            }
            continue;
        }

        let p_lo = t.saturating_sub(max_step);
        let p_hi = t.saturating_sub(min_step);

        let mut best_prev_score = f64::NEG_INFINITY;
        let mut best_prev_idx: Option<usize> = None;

        for p in p_lo..=p_hi {
            let delta = (t - p) as f64;
            let ratio_ln = (delta / period_frames).ln();
            let trans_penalty = -DP_TIGHTNESS * ratio_ln * ratio_ln;
            let prev_score = cum_score.get(p).copied().unwrap_or(0.0);
            let cand = prev_score + trans_penalty;
            if cand > best_prev_score {
                best_prev_score = cand;
                best_prev_idx = Some(p);
            }
        }

        if t <= start_window && best_prev_score <= 0.0 {
            if let Some(slot) = cum_score.get_mut(t) {
                *slot = o_t;
            }
            if let Some(link) = backlink.get_mut(t) {
                *link = None;
            }
        } else {
            if let Some(slot) = cum_score.get_mut(t) {
                *slot = o_t + best_prev_score;
            }
            if let Some(link) = backlink.get_mut(t) {
                *link = best_prev_idx;
            }
        }
    }

    let end_search_start = n.saturating_sub(start_window);
    let mut cur = end_search_start;
    let mut best_end_score = f64::NEG_INFINITY;
    for t in end_search_start..n {
        let s = cum_score.get(t).copied().unwrap_or(f64::NEG_INFINITY);
        if s > best_end_score {
            best_end_score = s;
            cur = t;
        }
    }

    let mut path = Vec::new();
    let mut cursor = Some(cur);
    let mut guard = 0usize;
    while let Some(idx) = cursor {
        if guard > n {
            break;
        }
        guard += 1;
        path.push(idx);
        cursor = backlink.get(idx).copied().flatten();
    }
    path.reverse();

    Ok(path)
}

/// Refine frame indices to sub-frame beat times (in seconds) and enforce strict monotonicity,
/// returning synchronized `(surviving_frames, beat_times_sec)` so downstream downbeat indices
/// remain 100% aligned with `beat_times_sec`.
fn refine_beat_times(
    beat_frames: &[usize],
    onset_raw: &[f64],
    fps: f64,
    duration_secs: f64,
) -> (Vec<usize>, Vec<f64>) {
    let mut surviving_frames = Vec::with_capacity(beat_frames.len());
    let mut times = Vec::with_capacity(beat_frames.len());
    let mut prev_t = -1.0_f64;

    for &frame in beat_frames {
        let refined_frame = if frame > 0 && frame + 1 < onset_raw.len() {
            let y_prev = onset_raw.get(frame - 1).copied().unwrap_or(0.0);
            let y_curr = onset_raw.get(frame).copied().unwrap_or(0.0);
            let y_next = onset_raw.get(frame + 1).copied().unwrap_or(0.0);
            if y_curr >= y_prev && y_curr >= y_next && y_curr > 1e-12 {
                frame as f64 + parabolic_peak_offset(y_prev, y_curr, y_next)
            } else {
                frame as f64
            }
        } else {
            frame as f64
        };

        let t = (refined_frame / fps).clamp(0.0, duration_secs);
        if t.is_finite() && t > prev_t + 1e-4 {
            surviving_frames.push(frame);
            times.push(t);
            prev_t = t;
        }
    }

    (surviving_frames, times)
}

/// Select the strongest 4/4 downbeat phase `0..4` by comparing mean local onset energy across
/// surviving beats, using a rate-aware `~25 ms` peak search radius.
fn select_downbeats(beat_frames: &[usize], onset_raw: &[f64], fps: f64) -> Vec<usize> {
    if beat_frames.is_empty() {
        return Vec::new();
    }

    let radius = ((0.025 * fps).round() as usize).max(1);
    let mut phase_sums = [0.0_f64; 4];
    let mut phase_counts = [0usize; 4];

    for (beat_idx, &frame) in beat_frames.iter().enumerate() {
        let phase = beat_idx % 4;
        let lo = frame.saturating_sub(radius);
        let hi = (frame + radius).min(onset_raw.len().saturating_sub(1));
        let mut local_peak = 0.0_f64;
        for idx in lo..=hi {
            let v = onset_raw.get(idx).copied().unwrap_or(0.0);
            if v > local_peak {
                local_peak = v;
            }
        }
        if let Some(sum_slot) = phase_sums.get_mut(phase) {
            *sum_slot += local_peak;
        }
        if let Some(cnt_slot) = phase_counts.get_mut(phase) {
            *cnt_slot += 1;
        }
    }

    let mut best_phase = 0usize;
    let mut best_mean = -1.0_f64;
    for phase in 0..4 {
        let count = phase_counts.get(phase).copied().unwrap_or(0);
        if count == 0 {
            continue;
        }
        let mean = phase_sums.get(phase).copied().unwrap_or(0.0) / count as f64;
        if mean > best_mean + 1e-6 {
            best_mean = mean;
            best_phase = phase;
        }
    }

    (best_phase..beat_frames.len()).step_by(4).collect()
}
