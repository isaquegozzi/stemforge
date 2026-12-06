//! High-level stem-aware chord & beat analyzer implementing `stemforge_core::ChordAnalyzer`.

use crate::{bass, beats, check_cancelled, chroma, decoder, validate_stems};
use std::sync::atomic::AtomicBool;
use stemforge_core::{ChordAnalyzer, CoreError, HarmonicAnalysis, StemKind, StereoBuffer};

/// Stem-aware beat tracker, harmonic chromagram, bass F0 inversion detector,
/// and Viterbi chord analyzer operating directly on separated `[Drums, Bass, Other, Vocals]` stems.
#[derive(Debug, Default, Clone, Copy)]
pub struct StemAwareChordAnalyzer;

impl StemAwareChordAnalyzer {
    /// Create a new [`StemAwareChordAnalyzer`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ChordAnalyzer for StemAwareChordAnalyzer {
    fn analyze_stems(
        &self,
        stems: &[StereoBuffer; 4],
        cancel: &AtomicBool,
    ) -> Result<HarmonicAnalysis, CoreError> {
        check_cancelled(cancel)?;
        let (sample_rate, frames) = validate_stems(stems)?;
        let duration_secs = frames as f64 / f64::from(sample_rate);

        let beat_grid = beats::extract_beat_grid(stems, cancel)?;
        check_cancelled(cancel)?;

        let (beat_chroma, tuning_offset_semitones) = chroma::extract_beat_chroma_with_tuning(
            &stems[StemKind::Other.index()],
            &beat_grid.beat_times_sec,
            cancel,
        )?;
        check_cancelled(cancel)?;

        let beat_bass = bass::extract_beat_bass_f0_with_tuning(
            &stems[StemKind::Bass.index()],
            &beat_grid.beat_times_sec,
            tuning_offset_semitones,
            cancel,
        )?;
        check_cancelled(cancel)?;

        let (key_root, key_is_minor, chords) =
            decoder::decode_chords(&beat_grid, duration_secs, &beat_chroma, &beat_bass, cancel)?;

        Ok(HarmonicAnalysis {
            key_root,
            key_is_minor,
            beat_grid,
            chords,
        })
    }
}
