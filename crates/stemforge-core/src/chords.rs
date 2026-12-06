use serde::{Deserialize, Serialize};

/// 12-tone chromatic pitch class (`C = 0 .. B = 11`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum PitchClass {
    C = 0,
    Cs = 1,
    D = 2,
    Ds = 3,
    E = 4,
    F = 5,
    Fs = 6,
    G = 7,
    Gs = 8,
    A = 9,
    As = 10,
    B = 11,
}

impl PitchClass {
    pub const ALL: [Self; 12] = [
        Self::C,
        Self::Cs,
        Self::D,
        Self::Ds,
        Self::E,
        Self::F,
        Self::Fs,
        Self::G,
        Self::Gs,
        Self::A,
        Self::As,
        Self::B,
    ];

    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        Self::ALL[(v % 12) as usize]
    }

    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[must_use]
    pub const fn transpose(self, semitones: i8) -> Self {
        let shifted = (self as i16 + semitones as i16).rem_euclid(12) as usize;
        Self::ALL[shifted]
    }

    #[must_use]
    pub const fn name_sharp(self) -> &'static str {
        match self {
            Self::C => "C",
            Self::Cs => "C#",
            Self::D => "D",
            Self::Ds => "D#",
            Self::E => "E",
            Self::F => "F",
            Self::Fs => "F#",
            Self::G => "G",
            Self::Gs => "G#",
            Self::A => "A",
            Self::As => "A#",
            Self::B => "B",
        }
    }

    #[must_use]
    pub const fn name_flat(self) -> &'static str {
        match self {
            Self::C => "C",
            Self::Cs => "Db",
            Self::D => "D",
            Self::Ds => "Eb",
            Self::E => "E",
            Self::F => "F",
            Self::Fs => "Gb",
            Self::G => "G",
            Self::Gs => "Ab",
            Self::A => "A",
            Self::As => "Bb",
            Self::B => "B",
        }
    }

    #[must_use]
    pub const fn name(self, prefer_flats: bool) -> &'static str {
        if prefer_flats {
            self.name_flat()
        } else {
            self.name_sharp()
        }
    }
}

/// Chord quality vocabulary supported by StemForge v0.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChordQuality {
    Major,
    Minor,
    Dominant7,
    Major7,
    Minor7,
    Diminished,
    Augmented,
    Sus2,
    Sus4,
    Power5,
    NoChord,
}

impl ChordQuality {
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Major => "",
            Self::Minor => "m",
            Self::Dominant7 => "7",
            Self::Major7 => "maj7",
            Self::Minor7 => "m7",
            Self::Diminished => "dim",
            Self::Augmented => "aug",
            Self::Sus2 => "sus2",
            Self::Sus4 => "sus4",
            Self::Power5 => "5",
            Self::NoChord => "N",
        }
    }
}

/// A timed chord event with optional explicit slash bass (`C/E`, `G/B`) and user-edit flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChordEvent {
    pub start_sec: f64,
    pub end_sec: f64,
    pub root: Option<PitchClass>,
    pub quality: ChordQuality,
    /// Optional explicit bass pitch class when different from `root` (e.g., `C/E`, `G/B`).
    pub bass: Option<PitchClass>,
    pub confidence: f32,
    pub user_edited: bool,
}

impl ChordEvent {
    /// Return a transposed copy synchronized with live pitch-shift (zero re-analysis).
    #[must_use]
    pub fn transposed(&self, semitones: i8) -> Self {
        Self {
            start_sec: self.start_sec,
            end_sec: self.end_sec,
            root: self.root.map(|r| r.transpose(semitones)),
            quality: self.quality,
            bass: self.bass.map(|b| b.transpose(semitones)),
            confidence: self.confidence,
            user_edited: self.user_edited,
        }
    }

    /// Format standard musician chord symbol (e.g. `Am7`, `C/E`, `G/B`, `N`).
    #[must_use]
    pub fn display_symbol(&self, prefer_flats: bool) -> String {
        let Some(root) = self.root else {
            return "N".to_owned();
        };
        if self.quality == ChordQuality::NoChord {
            return "N".to_owned();
        }
        let mut s = String::with_capacity(10);
        s.push_str(root.name(prefer_flats));
        s.push_str(self.quality.suffix());
        if let Some(bass) = self.bass
            && bass != root
        {
            s.push('/');
            s.push_str(bass.name(prefer_flats));
        }
        s
    }
}

/// Beat grid extracted primarily from the separated `drums` stem.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeatGrid {
    pub bpm: f64,
    pub time_signature_num: u8,
    pub beat_times_sec: Vec<f64>,
    pub downbeat_indices: Vec<usize>,
}

impl BeatGrid {
    /// Returns `true` if `beat_idx` is marked as a measure downbeat.
    #[must_use]
    pub fn is_downbeat(&self, beat_idx: usize) -> bool {
        self.downbeat_indices.binary_search(&beat_idx).is_ok()
    }
}

/// Full stem-aware harmonic and rhythmic analysis result for a separated track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarmonicAnalysis {
    pub key_root: PitchClass,
    pub key_is_minor: bool,
    pub beat_grid: BeatGrid,
    pub chords: Vec<ChordEvent>,
}

impl HarmonicAnalysis {
    /// Return a transposed copy of key and all chords synchronized to pitch-shift.
    #[must_use]
    pub fn transposed(&self, semitones: i8) -> Self {
        Self {
            key_root: self.key_root.transpose(semitones),
            key_is_minor: self.key_is_minor,
            beat_grid: self.beat_grid.clone(),
            chords: self
                .chords
                .iter()
                .map(|c| c.transposed(semitones))
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pitch_class_and_slash_chord_transposition_work_across_negative_and_positive_semitones() {
        assert_eq!(PitchClass::C.transpose(-1), PitchClass::B);
        assert_eq!(PitchClass::C.transpose(12), PitchClass::C);
        assert_eq!(PitchClass::E.transpose(-4), PitchClass::C);

        let c_over_e = ChordEvent {
            start_sec: 0.0,
            end_sec: 2.0,
            root: Some(PitchClass::C),
            quality: ChordQuality::Major,
            bass: Some(PitchClass::E),
            confidence: 0.95,
            user_edited: false,
        };
        assert_eq!(c_over_e.display_symbol(false), "C/E");
        assert_eq!(c_over_e.transposed(2).display_symbol(false), "D/F#");
        assert_eq!(c_over_e.transposed(-2).display_symbol(true), "Bb/D");

        // Same root & bass omits redundant slash
        let g_root = ChordEvent {
            bass: Some(PitchClass::G),
            root: Some(PitchClass::G),
            quality: ChordQuality::Dominant7,
            ..c_over_e
        };
        assert_eq!(g_root.display_symbol(false), "G7");
    }
}
