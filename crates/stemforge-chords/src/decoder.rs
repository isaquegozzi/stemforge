//! Global key estimation (Krumhansl-Schmuckler), 121-state Viterbi chord decoder,
//! and stem-aware slash-bass inversion resolver.

use crate::{beat_spans, check_cancelled};
use std::sync::atomic::AtomicBool;
use stemforge_core::{BeatGrid, ChordEvent, ChordQuality, CoreError, PitchClass};

/// Active pitched chord qualities (10 qualities × 12 roots = 120 states + 1 `NoChord` = 121).
const ACTIVE_QUALITIES: [ChordQuality; 10] = [
    ChordQuality::Major,
    ChordQuality::Minor,
    ChordQuality::Dominant7,
    ChordQuality::Major7,
    ChordQuality::Minor7,
    ChordQuality::Diminished,
    ChordQuality::Augmented,
    ChordQuality::Sus2,
    ChordQuality::Sus4,
    ChordQuality::Power5,
];

const NUM_QUALITIES: usize = ACTIVE_QUALITIES.len();
const NUM_CHORD_STATES: usize = 12 * NUM_QUALITIES; // 120
const NO_CHORD_STATE: usize = NUM_CHORD_STATES; // 120
const NUM_STATES: usize = NUM_CHORD_STATES + 1; // 121

const OTHER_SILENCE_RMS: f32 = 0.003;
const SLASH_BASS_CONF_THRESHOLD: f32 = 0.50;
const OUT_OF_CHORD_PENALTY: f64 = 0.15;
const SWITCH_PENALTY: f64 = 0.25;
const NO_CHORD_SWITCH_PENALTY: f64 = 0.15;
const NO_CHORD_BASE_SCORE: f64 = 0.62;
const ENTROPY_GATE_START: f64 = 0.85;
const ENTROPY_GATE_BOOST: f64 = 0.45;

// Krumhansl-Kessler (1982) major & minor tonal hierarchy profiles.
const KS_MAJOR_PROFILE: [f64; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
const KS_MINOR_PROFILE: [f64; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

const MAJOR_SCALE_MASK: u16 =
    (1 << 0) | (1 << 2) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 11);
const MINOR_SCALE_MASK: u16 =
    (1 << 0) | (1 << 2) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 8) | (1 << 10);

#[derive(Debug, Clone, Copy)]
struct ChordTemplate {
    root: PitchClass,
    quality: ChordQuality,
    weights: [f64; 12], // L2-normalized template
    tone_mask: u16,     // bitmask of chord tones in pitch-class space
}

fn quality_intervals(quality: ChordQuality) -> &'static [u8] {
    match quality {
        ChordQuality::Major => &[0, 4, 7],
        ChordQuality::Minor => &[0, 3, 7],
        ChordQuality::Dominant7 => &[0, 4, 7, 10],
        ChordQuality::Major7 => &[0, 4, 7, 11],
        ChordQuality::Minor7 => &[0, 3, 7, 10],
        ChordQuality::Diminished => &[0, 3, 6],
        ChordQuality::Augmented => &[0, 4, 8],
        ChordQuality::Sus2 => &[0, 2, 7],
        ChordQuality::Sus4 => &[0, 5, 7],
        ChordQuality::Power5 => &[0, 7],
        ChordQuality::NoChord => &[],
    }
}

fn quality_prior(quality: ChordQuality) -> f64 {
    match quality {
        ChordQuality::Major | ChordQuality::Minor => 0.03,
        ChordQuality::Dominant7 | ChordQuality::Major7 | ChordQuality::Minor7 => 0.0,
        ChordQuality::Diminished
        | ChordQuality::Augmented
        | ChordQuality::Sus2
        | ChordQuality::Sus4 => -0.01,
        ChordQuality::Power5 => -0.03,
        ChordQuality::NoChord => 0.0,
    }
}

fn build_templates() -> Vec<ChordTemplate> {
    let mut templates = Vec::with_capacity(NUM_CHORD_STATES);
    for root in PitchClass::ALL {
        let root_idx = root.index();
        for quality in ACTIVE_QUALITIES {
            let intervals = quality_intervals(quality);
            let mut weights = [0.0_f64; 12];
            let mut mask = 0u16;
            let norm = (intervals.len().max(1) as f64).sqrt();
            for &interval in intervals {
                let pc = (root_idx + usize::from(interval)) % 12;
                if let Some(slot) = weights.get_mut(pc) {
                    *slot = 1.0 / norm;
                }
                mask |= 1u16 << pc;
            }
            templates.push(ChordTemplate {
                root,
                quality,
                weights,
                tone_mask: mask,
            });
        }
    }
    templates
}

/// Defensively L2-normalize an arbitrary chroma vector in `f64`, returning `None` if empty/zero.
fn normalize_beat_chroma_f64(chroma: [f32; 12]) -> Option<[f64; 12]> {
    let mut sanitized = [0.0_f64; 12];
    let mut max_val = 0.0_f64;
    for (dst, &src) in sanitized.iter_mut().zip(&chroma) {
        let v = if src.is_finite() && src > 0.0 {
            f64::from(src)
        } else {
            0.0
        };
        *dst = v;
        if v > max_val {
            max_val = v;
        }
    }
    if max_val <= 1e-18 {
        return None;
    }

    let norm_sq: f64 = sanitized
        .iter()
        .map(|&v| {
            let s = v / max_val;
            s * s
        })
        .sum();
    let norm = norm_sq.sqrt() * max_val;
    if !norm.is_finite() || norm <= 1e-18 {
        return None;
    }

    let mut out = [0.0_f64; 12];
    for (dst, &src) in out.iter_mut().zip(&sanitized) {
        *dst = src / norm;
    }
    Some(out)
}

/// Normalized Shannon entropy of pitch-class energy distribution `p_i = c_i^2` in `[0.0, 1.0]`.
fn chroma_normalized_entropy(unit_chroma: &[f64; 12]) -> f64 {
    let ln_12 = 12.0_f64.ln();
    let mut entropy = 0.0_f64;
    for &c in unit_chroma {
        let p = c * c;
        if p > 1e-15 {
            entropy -= p * p.ln();
        }
    }
    (entropy / ln_12).clamp(0.0, 1.0)
}

/// Estimate global musical key `(key_root, key_is_minor)` using Krumhansl-Schmuckler
/// major & minor profiles across song-pooled `other` chroma and `bass` pitch-class histogram.
#[must_use]
pub fn estimate_key(
    beat_chroma: &[([f32; 12], f32)],
    beat_bass: &[Option<(PitchClass, f32)>],
) -> (PitchClass, bool) {
    let mut chroma_pool = [0.0_f64; 12];
    for &(chroma, rms) in beat_chroma {
        if !rms.is_finite() || rms < OTHER_SILENCE_RMS {
            continue;
        }
        let Some(unit) = normalize_beat_chroma_f64(chroma) else {
            continue;
        };
        let weight = f64::from(rms);
        for (dst, &val) in chroma_pool.iter_mut().zip(&unit) {
            *dst += val * weight;
        }
    }

    let mut bass_hist = [0.0_f64; 12];
    for entry in beat_bass {
        if let Some((pc, conf)) = *entry
            && conf.is_finite()
            && conf > 0.0
            && let Some(slot) = bass_hist.get_mut(pc.index())
        {
            *slot += f64::from(conf);
        }
    }

    let chroma_sum: f64 = chroma_pool.iter().sum();
    let bass_sum: f64 = bass_hist.iter().sum();

    if chroma_sum <= 1e-12 && bass_sum <= 1e-12 {
        return (PitchClass::C, false);
    }

    let mut combined = [0.0_f64; 12];
    for pc in 0..12 {
        let c_norm = if chroma_sum > 1e-12 {
            chroma_pool.get(pc).copied().unwrap_or(0.0) / chroma_sum
        } else {
            0.0
        };
        let b_norm = if bass_sum > 1e-12 {
            bass_hist.get(pc).copied().unwrap_or(0.0) / bass_sum
        } else {
            0.0
        };
        let blended = if chroma_sum > 1e-12 && bass_sum > 1e-12 {
            0.70 * c_norm + 0.30 * b_norm
        } else if chroma_sum > 1e-12 {
            c_norm
        } else {
            b_norm
        };
        if let Some(slot) = combined.get_mut(pc) {
            *slot = blended;
        }
    }

    let mut best_root = PitchClass::C;
    let mut best_is_minor = false;
    let mut best_corr = f64::NEG_INFINITY;

    for root in PitchClass::ALL {
        let shift = root.index();
        let maj_corr = rotated_pearson(&combined, &KS_MAJOR_PROFILE, shift);
        if maj_corr > best_corr {
            best_corr = maj_corr;
            best_root = root;
            best_is_minor = false;
        }
        let min_corr = rotated_pearson(&combined, &KS_MINOR_PROFILE, shift);
        if min_corr > best_corr {
            best_corr = min_corr;
            best_root = root;
            best_is_minor = true;
        }
    }

    (best_root, best_is_minor)
}

fn rotated_pearson(observed: &[f64; 12], profile: &[f64; 12], root_shift: usize) -> f64 {
    let mean_x = observed.iter().sum::<f64>() / 12.0;
    let mean_y = profile.iter().sum::<f64>() / 12.0;

    let mut cov = 0.0_f64;
    let mut var_x = 0.0_f64;
    let mut var_y = 0.0_f64;

    for pc in 0..12 {
        let x = observed.get(pc).copied().unwrap_or(0.0) - mean_x;
        let prof_idx = (pc + 12 - (root_shift % 12)) % 12;
        let y = profile.get(prof_idx).copied().unwrap_or(0.0) - mean_y;
        cov += x * y;
        var_x += x * x;
        var_y += y * y;
    }

    let denom = (var_x * var_y).sqrt();
    if denom > 1e-12 && denom.is_finite() {
        cov / denom
    } else {
        0.0
    }
}

/// Decode global key and beat-synchronized, coalesced chord events (with slash-bass resolution)
/// via a 121-state Viterbi HMM.
pub fn decode_chords(
    beat_grid: &BeatGrid,
    duration_secs: f64,
    beat_chroma: &[([f32; 12], f32)],
    beat_bass: &[Option<(PitchClass, f32)>],
    cancel: &AtomicBool,
) -> Result<(PitchClass, bool, Vec<ChordEvent>), CoreError> {
    check_cancelled(cancel)?;

    let spans = beat_spans(&beat_grid.beat_times_sec, duration_secs);
    let num_beats = spans.len().min(beat_chroma.len());
    if num_beats == 0 {
        return Ok((PitchClass::C, false, Vec::new()));
    }

    let (key_root, key_is_minor) = estimate_key(beat_chroma, beat_bass);
    let key_scale_mask = rotated_scale_mask(key_root, key_is_minor);
    let templates = build_templates();

    let mut emissions = vec![[0.0_f64; NUM_STATES]; num_beats];
    let mut beat_confidences = vec![[0.0_f32; NUM_STATES]; num_beats];

    for b in 0..num_beats {
        if b.is_multiple_of(64) {
            check_cancelled(cancel)?;
        }

        let (chroma, rms) = beat_chroma
            .get(b)
            .copied()
            .unwrap_or(([0.0_f32; 12], 0.0_f32));
        let bass_obs = beat_bass.get(b).copied().flatten();
        let unit_chroma = if !rms.is_finite() || rms < OTHER_SILENCE_RMS {
            None
        } else {
            normalize_beat_chroma_f64(chroma)
        };

        let mut row = [0.0_f64; NUM_STATES];
        let mut conf_row = [0.0_f32; NUM_STATES];

        let Some(chroma_f64) = unit_chroma else {
            if let Some(nc) = row.get_mut(NO_CHORD_STATE) {
                *nc = 1.0;
            }
            if let Some(nc_conf) = conf_row.get_mut(NO_CHORD_STATE) {
                *nc_conf = 1.0;
            }
            for s in 0..NUM_CHORD_STATES {
                if let Some(slot) = row.get_mut(s) {
                    *slot = -0.5;
                }
            }
            if let Some(e_row) = emissions.get_mut(b) {
                *e_row = row;
            }
            if let Some(c_row) = beat_confidences.get_mut(b) {
                *c_row = conf_row;
            }
            continue;
        };

        let mut best_cosine = 0.0_f64;

        for (s, tpl) in templates.iter().enumerate() {
            let mut dot = 0.0_f64;
            let mut in_energy = 0.0_f64;
            for (pc, (&c_val, &t_val)) in chroma_f64.iter().zip(&tpl.weights).enumerate() {
                dot += c_val * t_val;
                if (tpl.tone_mask & (1u16 << pc)) != 0 {
                    in_energy += c_val * c_val;
                }
            }
            // `chroma_f64` is unit L2-norm (`sum c^2 == 1.0`).
            let out_energy = (1.0 - in_energy).max(0.0);
            let chroma_match = dot - OUT_OF_CHORD_PENALTY * out_energy;

            if dot > best_cosine {
                best_cosine = dot;
            }

            let bass_bonus = bass_compatibility_score(tpl, bass_obs);
            let key_bonus = diatonic_key_prior(tpl, key_scale_mask);
            let q_prior = quality_prior(tpl.quality);

            if let Some(slot) = row.get_mut(s) {
                *slot = chroma_match + bass_bonus + key_bonus + q_prior;
            }

            let conf = match bass_obs {
                Some((b_pc, b_conf)) if bass_agrees_with_template(tpl, b_pc) => {
                    (0.85 * dot + 0.15 * f64::from(b_conf.clamp(0.0, 1.0))).clamp(0.0, 1.0)
                }
                _ => dot.clamp(0.0, 1.0),
            };
            if let Some(c_slot) = conf_row.get_mut(s) {
                *c_slot = conf as f32;
            }
        }

        // Gate NoChord above the uniform-chroma noise floor (~0.5024) and smoothly boost
        // NoChord when pitch-class entropy approaches flat white noise (H > 0.85).
        let norm_entropy = chroma_normalized_entropy(&chroma_f64);
        let entropy_boost = if norm_entropy > ENTROPY_GATE_START {
            ENTROPY_GATE_BOOST
                * ((norm_entropy - ENTROPY_GATE_START) / (1.0 - ENTROPY_GATE_START)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if let Some(nc) = row.get_mut(NO_CHORD_STATE) {
            *nc = NO_CHORD_BASE_SCORE + entropy_boost;
        }
        if let Some(nc_conf) = conf_row.get_mut(NO_CHORD_STATE) {
            *nc_conf = (1.0 - best_cosine).max(norm_entropy).clamp(0.0, 1.0) as f32;
        }

        if let Some(e_row) = emissions.get_mut(b) {
            *e_row = row;
        }
        if let Some(c_row) = beat_confidences.get_mut(b) {
            *c_row = conf_row;
        }
    }

    check_cancelled(cancel)?;

    let decoded_states = run_viterbi(&emissions, cancel)?;
    let resolved_basses = resolve_slash_basses(&decoded_states, &templates, beat_bass);

    let events = coalesce_chord_events(
        spans.get(..num_beats).unwrap_or(&[]),
        duration_secs,
        &decoded_states,
        &resolved_basses,
        &beat_confidences,
        &templates,
    );

    Ok((key_root, key_is_minor, events))
}

fn rotated_scale_mask(key_root: PitchClass, key_is_minor: bool) -> u16 {
    let base = if key_is_minor {
        MINOR_SCALE_MASK
    } else {
        MAJOR_SCALE_MASK
    };
    let shift = key_root.index();
    let mut rotated = 0u16;
    for pc in 0..12 {
        if (base & (1u16 << pc)) != 0 {
            rotated |= 1u16 << ((pc + shift) % 12);
        }
    }
    rotated
}

fn diatonic_key_prior(tpl: &ChordTemplate, key_scale_mask: u16) -> f64 {
    if (tpl.tone_mask & !key_scale_mask) == 0 {
        0.025
    } else if (key_scale_mask & (1u16 << tpl.root.index())) != 0 {
        0.01
    } else {
        0.0
    }
}

fn bass_compatibility_score(tpl: &ChordTemplate, bass_obs: Option<(PitchClass, f32)>) -> f64 {
    let Some((bass_pc, bass_conf)) = bass_obs else {
        return 0.0;
    };
    if !bass_conf.is_finite() || bass_conf <= 0.0 {
        return 0.0;
    }
    let conf = f64::from(bass_conf.clamp(0.0, 1.0));
    let bass_bit = 1u16 << bass_pc.index();

    if bass_pc == tpl.root {
        0.18 * conf
    } else if (tpl.tone_mask & bass_bit) != 0 {
        0.10 * conf
    } else if matches!(tpl.quality, ChordQuality::Major | ChordQuality::Minor) {
        let interval = (bass_pc.index() + 12 - tpl.root.index()) % 12;
        if interval == 10 || interval == 11 {
            // Common walking-bass slash chord (e.g., Am/G, C/B, D/C)
            0.06 * conf
        } else {
            0.0
        }
    } else {
        0.0
    }
}

fn bass_agrees_with_template(tpl: &ChordTemplate, bass_pc: PitchClass) -> bool {
    if bass_pc == tpl.root || (tpl.tone_mask & (1u16 << bass_pc.index())) != 0 {
        return true;
    }
    if matches!(tpl.quality, ChordQuality::Major | ChordQuality::Minor) {
        let interval = (bass_pc.index() + 12 - tpl.root.index()) % 12;
        return interval == 10 || interval == 11;
    }
    false
}

/// 121-state Viterbi decoder with self-transition stay bonus (switch penalty) in O(T * S),
/// subtracting `max(curr_dp)` each beat step for long-song numerical stability.
fn run_viterbi(
    emissions: &[[f64; NUM_STATES]],
    cancel: &AtomicBool,
) -> Result<Vec<usize>, CoreError> {
    let t_len = emissions.len();
    if t_len == 0 {
        return Ok(Vec::new());
    }

    let mut prev_dp = emissions.first().copied().unwrap_or([0.0_f64; NUM_STATES]);
    renormalize_dp_row(&mut prev_dp);
    let mut backptrs = vec![[0u8; NUM_STATES]; t_len];

    for t in 1..t_len {
        if t.is_multiple_of(64) {
            check_cancelled(cancel)?;
        }

        // Find top-2 scoring states among pitched chord states (0..NO_CHORD_STATE)
        // plus the NoChord state score, enabling exact O(S) Viterbi transitions.
        let mut best1_idx = 0usize;
        let mut best1_val = f64::NEG_INFINITY;
        let mut best2_idx = 0usize;
        let mut best2_val = f64::NEG_INFINITY;

        for s in 0..NUM_CHORD_STATES {
            let v = prev_dp.get(s).copied().unwrap_or(f64::NEG_INFINITY);
            if v > best1_val {
                best2_val = best1_val;
                best2_idx = best1_idx;
                best1_val = v;
                best1_idx = s;
            } else if v > best2_val {
                best2_val = v;
                best2_idx = s;
            }
        }
        let nc_prev_val = prev_dp
            .get(NO_CHORD_STATE)
            .copied()
            .unwrap_or(f64::NEG_INFINITY);

        let emit_row = emissions.get(t).copied().unwrap_or([0.0_f64; NUM_STATES]);
        let mut curr_dp = [f64::NEG_INFINITY; NUM_STATES];
        let mut bp_row = [0u8; NUM_STATES];

        // Transitions into pitched chord states `s in 0..NUM_CHORD_STATES`
        for s in 0..NUM_CHORD_STATES {
            let stay_score = prev_dp.get(s).copied().unwrap_or(f64::NEG_INFINITY);
            let (other_idx, other_val) = if s == best1_idx {
                (best2_idx, best2_val)
            } else {
                (best1_idx, best1_val)
            };
            let switch_chord_score = other_val - SWITCH_PENALTY;
            let from_nc_score = nc_prev_val - NO_CHORD_SWITCH_PENALTY;

            let (best_prev_score, best_prev_state) =
                if stay_score >= switch_chord_score && stay_score >= from_nc_score {
                    (stay_score, s)
                } else if switch_chord_score >= from_nc_score {
                    (switch_chord_score, other_idx)
                } else {
                    (from_nc_score, NO_CHORD_STATE)
                };

            let emit = emit_row.get(s).copied().unwrap_or(0.0);
            if let Some(slot) = curr_dp.get_mut(s) {
                *slot = best_prev_score + emit;
            }
            if let Some(bp) = bp_row.get_mut(s) {
                *bp = best_prev_state as u8;
            }
        }

        // Transitions into `NO_CHORD_STATE`
        let stay_nc = nc_prev_val;
        let from_chord_nc = best1_val - NO_CHORD_SWITCH_PENALTY;
        let (nc_best_score, nc_best_prev) = if stay_nc >= from_chord_nc {
            (stay_nc, NO_CHORD_STATE)
        } else {
            (from_chord_nc, best1_idx)
        };
        let nc_emit = emit_row.get(NO_CHORD_STATE).copied().unwrap_or(0.0);
        if let Some(slot) = curr_dp.get_mut(NO_CHORD_STATE) {
            *slot = nc_best_score + nc_emit;
        }
        if let Some(bp) = bp_row.get_mut(NO_CHORD_STATE) {
            *bp = nc_best_prev as u8;
        }

        renormalize_dp_row(&mut curr_dp);
        if let Some(row_dst) = backptrs.get_mut(t) {
            *row_dst = bp_row;
        }
        prev_dp = curr_dp;
    }

    let mut best_final_state = NO_CHORD_STATE;
    let mut best_final_score = f64::NEG_INFINITY;
    for (s, &score) in prev_dp.iter().enumerate() {
        if score > best_final_score {
            best_final_score = score;
            best_final_state = s;
        }
    }

    let mut path = vec![NO_CHORD_STATE; t_len];
    let mut cur = best_final_state;
    for t in (0..t_len).rev() {
        if let Some(slot) = path.get_mut(t) {
            *slot = cur;
        }
        if t > 0 {
            cur = usize::from(
                backptrs
                    .get(t)
                    .and_then(|row| row.get(cur))
                    .copied()
                    .unwrap_or(NO_CHORD_STATE as u8),
            );
        }
    }

    Ok(path)
}

#[inline]
fn renormalize_dp_row(row: &mut [f64; NUM_STATES]) {
    let max_val = row
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if max_val.is_finite() {
        for v in row.iter_mut() {
            if v.is_finite() {
                *v -= max_val;
            }
        }
    }
}

/// Resolve explicit slash bass per beat using the isolated `bass` stem `F0` detections.
///
/// Emits `Some(bass_pc)` when `bass_conf >= 0.50`, `bass_pc != root`, and `bass_pc` is
/// harmonically consistent (chord tone, common walking bass, or persistent pedal bass across
/// >= 2 consecutive beats). Emits `None` for root-position chords (`bass_pc == root`).
fn resolve_slash_basses(
    states: &[usize],
    templates: &[ChordTemplate],
    beat_bass: &[Option<(PitchClass, f32)>],
) -> Vec<Option<PitchClass>> {
    let n = states.len();
    let mut resolved = vec![None; n];

    let mut run_start = 0usize;
    while run_start < n {
        let state = states.get(run_start).copied().unwrap_or(NO_CHORD_STATE);
        let mut run_end = run_start + 1;
        while run_end < n && states.get(run_end).copied().unwrap_or(NO_CHORD_STATE) == state {
            run_end += 1;
        }

        if let Some(tpl) = templates.get(state) {
            // Collect confident bass observations in this chord run.
            let run_len = run_end - run_start;
            let mut raw_bass: Vec<Option<PitchClass>> = Vec::with_capacity(run_len);
            for b in run_start..run_end {
                let candidate = beat_bass.get(b).copied().flatten().and_then(|(pc, conf)| {
                    if conf.is_finite() && conf >= SLASH_BASS_CONF_THRESHOLD {
                        Some(pc)
                    } else {
                        None
                    }
                });
                raw_bass.push(candidate);
            }

            // Determine consecutive persistence length for each beat in the run.
            let mut run_resolved: Vec<Option<PitchClass>> = vec![None; run_len];
            let mut idx = 0usize;
            while idx < run_len {
                let cur = raw_bass.get(idx).copied().flatten();
                let mut seg_end = idx + 1;
                while seg_end < run_len && raw_bass.get(seg_end).copied().flatten() == cur {
                    seg_end += 1;
                }
                let consec = seg_end - idx;

                if let Some(bass_pc) = cur
                    && bass_pc != tpl.root
                    && (is_harmonically_consistent_slash(tpl, bass_pc) || consec >= 2)
                {
                    for slot in run_resolved.get_mut(idx..seg_end).unwrap_or(&mut []) {
                        *slot = Some(bass_pc);
                    }
                }
                idx = seg_end;
            }

            // Bridge isolated 1-beat missing-bass gaps flanked by identical confident slash bass,
            // strictly ONLY when `raw_bass[i]` is `None` (never overwriting a confident 1-beat root bass!).
            if run_len >= 3 {
                for i in 1..(run_len - 1) {
                    let prev = run_resolved.get(i - 1).copied().flatten();
                    let curr = run_resolved.get(i).copied().flatten();
                    let next = run_resolved.get(i + 1).copied().flatten();
                    let raw_is_absent = raw_bass.get(i).copied().flatten().is_none();
                    if raw_is_absent
                        && curr.is_none()
                        && prev.is_some()
                        && prev == next
                        && let Some(slot) = run_resolved.get_mut(i)
                    {
                        *slot = prev;
                    }
                }
            }

            for (offset, val) in run_resolved.into_iter().enumerate() {
                if let Some(dst) = resolved.get_mut(run_start + offset) {
                    *dst = val;
                }
            }
        }

        run_start = run_end;
    }

    resolved
}

fn is_harmonically_consistent_slash(tpl: &ChordTemplate, bass_pc: PitchClass) -> bool {
    // Any chord tone (3rd, 5th, 7th, sus2, sus4) is a direct inversion.
    if (tpl.tone_mask & (1u16 << bass_pc.index())) != 0 {
        return true;
    }
    // Common musical slash/passing basses (minor 7th, major 7th, 2nd, 4th: e.g., Am/G, C/B, F/G, G/C).
    let interval = (bass_pc.index() + 12 - tpl.root.index()) % 12;
    matches!(interval, 2 | 5 | 10 | 11)
}

fn coalesce_chord_events(
    spans: &[(f64, f64)],
    duration_secs: f64,
    states: &[usize],
    resolved_basses: &[Option<PitchClass>],
    beat_confidences: &[[f32; NUM_STATES]],
    templates: &[ChordTemplate],
) -> Vec<ChordEvent> {
    let n = spans.len().min(states.len()).min(resolved_basses.len());
    if n == 0 {
        return Vec::new();
    }

    let mut events = Vec::new();
    let mut i = 0usize;

    while i < n {
        let state = states.get(i).copied().unwrap_or(NO_CHORD_STATE);
        let (root, quality) = match templates.get(state) {
            Some(tpl) => (Some(tpl.root), tpl.quality),
            None => (None, ChordQuality::NoChord),
        };
        let bass = match (root, resolved_basses.get(i).copied().flatten()) {
            (Some(r), Some(b)) if b != r => Some(b),
            _ => None,
        };

        let mut j = i + 1;
        while j < n {
            let next_state = states.get(j).copied().unwrap_or(NO_CHORD_STATE);
            let (next_root, next_quality) = match templates.get(next_state) {
                Some(tpl) => (Some(tpl.root), tpl.quality),
                None => (None, ChordQuality::NoChord),
            };
            let next_bass = match (next_root, resolved_basses.get(j).copied().flatten()) {
                (Some(r), Some(b)) if b != r => Some(b),
                _ => None,
            };
            if next_root == root && next_quality == quality && next_bass == bass {
                j += 1;
            } else {
                break;
            }
        }

        let raw_start = spans.get(i).map(|s| s.0).unwrap_or(0.0);
        let raw_end = spans.get(j - 1).map(|s| s.1).unwrap_or(duration_secs);
        let start_sec = if i == 0 && raw_start <= 0.05 {
            0.0
        } else {
            raw_start
        };
        let end_sec = if j == n && (duration_secs - raw_end).abs() <= 0.05 {
            duration_secs
        } else {
            raw_end
        };

        let mut conf_sum = 0.0_f64;
        for b in i..j {
            let st = states.get(b).copied().unwrap_or(NO_CHORD_STATE);
            let c = beat_confidences
                .get(b)
                .and_then(|row| row.get(st))
                .copied()
                .unwrap_or(0.0);
            if c.is_finite() {
                conf_sum += f64::from(c);
            }
        }
        let confidence = (conf_sum / (j - i).max(1) as f64).clamp(0.0, 1.0) as f32;

        if end_sec > start_sec {
            events.push(ChordEvent {
                start_sec,
                end_sec,
                root,
                quality,
                bass,
                confidence,
                user_edited: false,
            });
        }

        i = j;
    }

    events
}
