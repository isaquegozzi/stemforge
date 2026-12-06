//! Stem-aware beat grid, harmonic chromagram, bass F0 inversion detection,
//! Viterbi chord decoding, key estimation, and manual override layer for StemForge.

pub mod analyzer;
pub mod bass;
pub mod beats;
pub mod chroma;
pub mod decoder;
pub mod override_layer;

pub use analyzer::StemAwareChordAnalyzer;
pub use bass::{extract_beat_bass_f0, extract_beat_bass_f0_with_tuning};
pub use beats::extract_beat_grid;
pub use chroma::{extract_beat_chroma, extract_beat_chroma_with_tuning};
pub use decoder::{decode_chords, estimate_key};
pub use override_layer::{ChordOverride, ChordSheet};

use std::sync::atomic::{AtomicBool, Ordering};
use stemforge_core::{CoreError, StemKind, StereoBuffer};

/// Minimum supported sample rate for harmonic and rhythmic analysis (Hz).
pub(crate) const MIN_SAMPLE_RATE: u32 = 8_000;

/// Replace non-finite samples (`NaN` / `±Inf`) with `0.0` so downstream DSP stays finite.
#[inline]
pub(crate) fn sanitize_sample(sample: f32) -> f32 {
    if sample.is_finite() { sample } else { 0.0 }
}

/// Check the cooperative cancellation flag and return `CoreError::Cancelled` if set.
#[inline]
pub(crate) fn check_cancelled(cancel: &AtomicBool) -> Result<(), CoreError> {
    if cancel.load(Ordering::Relaxed) {
        Err(CoreError::Cancelled)
    } else {
        Ok(())
    }
}

/// Validate that a single stereo buffer meets minimum sample rate requirements.
pub(crate) fn validate_buffer(buf: &StereoBuffer, label: &str) -> Result<u32, CoreError> {
    let sr = buf.sample_rate();
    if sr < MIN_SAMPLE_RATE {
        return Err(CoreError::InvalidAudio(format!(
            "{label} sample_rate {sr} Hz is below minimum supported rate {MIN_SAMPLE_RATE} Hz"
        )));
    }
    Ok(sr)
}

/// Validate that all 4 stems share an identical `sample_rate >= 8_000` and identical `frames`.
pub(crate) fn validate_stems(stems: &[StereoBuffer; 4]) -> Result<(u32, usize), CoreError> {
    let drums = &stems[StemKind::Drums.index()];
    let sample_rate = validate_buffer(drums, StemKind::Drums.as_str())?;
    let frames = drums.frames();

    for kind in StemKind::ALL {
        let stem = &stems[kind.index()];
        if stem.sample_rate() != sample_rate {
            return Err(CoreError::InvalidAudio(format!(
                "stem '{}' sample_rate {} does not match drums sample_rate {}",
                kind.as_str(),
                stem.sample_rate(),
                sample_rate
            )));
        }
        if stem.frames() != frames {
            return Err(CoreError::InvalidAudio(format!(
                "stem '{}' frames {} does not match drums frames {}",
                kind.as_str(),
                stem.frames(),
                frames
            )));
        }
    }

    Ok((sample_rate, frames))
}

/// Convert beat timestamps and total track duration into synchronized `(start_sec, end_sec)` spans.
///
/// Shared across `chroma`, `bass`, and `decoder` so beat-level feature vectors align 1-to-1.
pub(crate) fn beat_spans(beat_times_sec: &[f64], duration_secs: f64) -> Vec<(f64, f64)> {
    if !duration_secs.is_finite() || duration_secs <= 0.0 {
        return Vec::new();
    }

    let mut clean: Vec<f64> = beat_times_sec
        .iter()
        .copied()
        .filter(|t| t.is_finite() && *t >= 0.0 && *t <= duration_secs)
        .collect();
    clean.sort_by(f64::total_cmp);
    clean.dedup_by(|a, b| (*a - *b).abs() <= 1e-6);

    if clean.is_empty() {
        return vec![(0.0, duration_secs)];
    }

    let mut spans = Vec::with_capacity(clean.len() + 1);
    if let Some(&first) = clean.first()
        && first > 0.05
    {
        spans.push((0.0, first));
    }

    for pair in clean.windows(2) {
        if let (Some(&start), Some(&end)) = (pair.first(), pair.get(1))
            && end > start + 1e-6
        {
            spans.push((start, end));
        }
    }

    if let Some(&last) = clean.last()
        && duration_secs - last > 0.02
    {
        spans.push((last, duration_secs));
    }

    if spans.is_empty() {
        spans.push((0.0, duration_secs));
    }

    spans
}

/// Parabolic interpolation offset in `[-0.5, 0.5]` around a local extremum `(y_prev, y_curr, y_next)`.
#[inline]
pub(crate) fn parabolic_peak_offset(y_prev: f64, y_curr: f64, y_next: f64) -> f64 {
    let denom = y_prev - 2.0 * y_curr + y_next;
    if denom.abs() > 1e-12 && denom.is_finite() {
        (0.5 * (y_prev - y_next) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}
