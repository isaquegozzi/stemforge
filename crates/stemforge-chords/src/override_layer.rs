//! Non-destructive manual chord override layer and live transposition view for M3 UI.

use serde::{Deserialize, Serialize};
use stemforge_core::{ChordEvent, ChordQuality, CoreError, HarmonicAnalysis, PitchClass};

/// A user-specified manual override for a single chord slot in a [`ChordSheet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChordOverride {
    pub root: Option<PitchClass>,
    pub quality: ChordQuality,
    pub bass: Option<PitchClass>,
}

/// Wraps a detected [`HarmonicAnalysis`] with non-destructive manual musician overrides
/// and zero-reanalysis transposition synchronized to live pitch-shift.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChordSheet {
    analysis: HarmonicAnalysis,
    overrides: Vec<Option<ChordOverride>>,
}

impl ChordSheet {
    /// Construct a new [`ChordSheet`] with zero manual overrides.
    #[must_use]
    pub fn new(analysis: HarmonicAnalysis) -> Self {
        let len = analysis.chords.len();
        Self {
            analysis,
            overrides: vec![None; len],
        }
    }

    /// Borrow the underlying immutable detected [`HarmonicAnalysis`].
    #[must_use]
    pub fn analysis(&self) -> &HarmonicAnalysis {
        &self.analysis
    }

    /// Total number of chord slots in the sheet.
    #[must_use]
    pub fn len(&self) -> usize {
        self.analysis.chords.len()
    }

    /// Returns `true` if the sheet contains no chord events.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.analysis.chords.is_empty()
    }

    /// Returns `true` if the chord at `index` currently has a manual override applied.
    #[must_use]
    pub fn has_override(&self, index: usize) -> bool {
        self.overrides.get(index).and_then(|o| *o).is_some()
    }

    /// Apply a non-destructive manual override at `index`, marking the effective chord
    /// with `user_edited = true`.
    pub fn apply_override(
        &mut self,
        index: usize,
        root: Option<PitchClass>,
        quality: ChordQuality,
        bass: Option<PitchClass>,
    ) -> Result<(), CoreError> {
        let len = self.overrides.len();
        let slot = self.overrides.get_mut(index).ok_or_else(|| {
            CoreError::InvalidAudio(format!(
                "chord override index {index} out of bounds (len={len})"
            ))
        })?;

        let normalized = match (root, quality) {
            (None, _) | (_, ChordQuality::NoChord) => ChordOverride {
                root: None,
                quality: ChordQuality::NoChord,
                bass: None,
            },
            (Some(r), q) => ChordOverride {
                root: Some(r),
                quality: q,
                bass: bass.filter(|&b| b != r),
            },
        };

        *slot = Some(normalized);
        Ok(())
    }

    /// Revert any manual override at `index`, restoring the original detected chord.
    pub fn revert_override(&mut self, index: usize) -> Result<(), CoreError> {
        let len = self.overrides.len();
        let slot = self.overrides.get_mut(index).ok_or_else(|| {
            CoreError::InvalidAudio(format!(
                "chord override index {index} out of bounds (len={len})"
            ))
        })?;
        *slot = None;
        Ok(())
    }

    /// Revert all manual overrides across the entire sheet.
    pub fn revert_all(&mut self) {
        self.overrides.fill(None);
    }

    /// Compute the effective chord sequence with overrides applied and transposed by
    /// `transpose_semitones` (zero re-analysis).
    #[must_use]
    pub fn effective_chords(&self, transpose_semitones: i8) -> Vec<ChordEvent> {
        self.analysis
            .chords
            .iter()
            .enumerate()
            .map(|(idx, base)| self.project_chord(idx, base, transpose_semitones))
            .collect()
    }

    /// Return the transposed song key `(root, is_minor)`.
    #[must_use]
    pub fn effective_key(&self, transpose_semitones: i8) -> (PitchClass, bool) {
        (
            self.analysis.key_root.transpose(transpose_semitones),
            self.analysis.key_is_minor,
        )
    }

    /// Look up the effective (overridden + transposed) chord active at `time_sec`.
    #[must_use]
    pub fn chord_at_time(&self, time_sec: f64, transpose_semitones: i8) -> Option<ChordEvent> {
        if !time_sec.is_finite() || self.analysis.chords.is_empty() {
            return None;
        }

        let pos = self
            .analysis
            .chords
            .partition_point(|c| c.start_sec <= time_sec);
        if pos == 0 {
            return None;
        }

        let idx = pos - 1;
        let base = self.analysis.chords.get(idx)?;
        let is_last = idx + 1 == self.analysis.chords.len();
        if time_sec < base.end_sec || (is_last && time_sec <= base.end_sec) {
            Some(self.project_chord(idx, base, transpose_semitones))
        } else {
            None
        }
    }

    fn project_chord(
        &self,
        index: usize,
        base: &ChordEvent,
        transpose_semitones: i8,
    ) -> ChordEvent {
        let mut chord = base.clone();
        if let Some(ov) = self.overrides.get(index).and_then(|o| *o) {
            chord.root = ov.root;
            chord.quality = ov.quality;
            chord.bass = ov.bass;
            chord.confidence = 1.0;
            chord.user_edited = true;
        }
        chord.transposed(transpose_semitones)
    }
}
