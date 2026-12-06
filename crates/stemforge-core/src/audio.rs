use crate::CoreError;
use serde::{Deserialize, Serialize};

/// Canonical HTDemucs 4-stem ordering (matches ONNX output axis 1: `[1, 4, 2, N]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(usize)]
pub enum StemKind {
    Drums = 0,
    Bass = 1,
    Other = 2,
    Vocals = 3,
}

impl StemKind {
    pub const ALL: [Self; 4] = [Self::Drums, Self::Bass, Self::Other, Self::Vocals];

    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Drums => "drums",
            Self::Bass => "bass",
            Self::Other => "other",
            Self::Vocals => "vocals",
        }
    }

    #[must_use]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Drums),
            1 => Some(Self::Bass),
            2 => Some(Self::Other),
            3 => Some(Self::Vocals),
            _ => None,
        }
    }
}

/// Validated planar stereo `f32` PCM buffer (`left.len() == right.len()`, `sample_rate > 0`).
#[derive(Debug, Clone, PartialEq)]
pub struct StereoBuffer {
    sample_rate: u32,
    left: Vec<f32>,
    right: Vec<f32>,
}

impl StereoBuffer {
    /// Construct a validated stereo buffer, rejecting zero sample rates or mismatched channel lengths.
    pub fn new(sample_rate: u32, left: Vec<f32>, right: Vec<f32>) -> Result<Self, CoreError> {
        if sample_rate == 0 {
            return Err(CoreError::InvalidAudio(
                "sample_rate must be greater than zero".to_owned(),
            ));
        }
        if left.len() != right.len() {
            return Err(CoreError::InvalidAudio(format!(
                "stereo channel length mismatch: left={} vs right={}",
                left.len(),
                right.len()
            )));
        }
        Ok(Self {
            sample_rate,
            left,
            right,
        })
    }

    /// Construct a silent stereo buffer of `frames` samples at `sample_rate`.
    pub fn silence(sample_rate: u32, frames: usize) -> Result<Self, CoreError> {
        if sample_rate == 0 {
            return Err(CoreError::InvalidAudio(
                "sample_rate must be greater than zero".to_owned(),
            ));
        }
        Ok(Self {
            sample_rate,
            left: vec![0.0; frames],
            right: vec![0.0; frames],
        })
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[must_use]
    pub fn frames(&self) -> usize {
        self.left.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.left.is_empty()
    }

    #[must_use]
    pub fn duration_secs(&self) -> f64 {
        self.left.len() as f64 / f64::from(self.sample_rate)
    }

    #[must_use]
    pub fn left(&self) -> &[f32] {
        &self.left
    }

    #[must_use]
    pub fn right(&self) -> &[f32] {
        &self.right
    }

    #[must_use]
    pub fn rms(&self) -> f64 {
        if self.left.is_empty() {
            return 0.0;
        }
        let sum_sq: f64 = self
            .left
            .iter()
            .zip(&self.right)
            .map(|(&l, &r)| f64::from(l) * f64::from(l) + f64::from(r) * f64::from(r))
            .sum();
        (sum_sq / (2.0 * self.left.len() as f64)).sqrt()
    }

    #[must_use]
    pub fn into_channels(self) -> (Vec<f32>, Vec<f32>) {
        (self.left, self.right)
    }
}

/// Downsampled min/max peak envelope per stem for 60fps waveform rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaveformPeaks {
    pub frames_per_bucket: usize,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
}

impl WaveformPeaks {
    /// Compute downsampled mono-summed min/max peaks targeting approximately `target_buckets` bins.
    #[must_use]
    pub fn compute(audio: &StereoBuffer, target_buckets: usize) -> Self {
        let frames = audio.frames();
        if frames == 0 {
            return Self {
                frames_per_bucket: 1,
                min: Vec::new(),
                max: Vec::new(),
            };
        }
        let buckets = target_buckets.max(1).min(frames);
        let frames_per_bucket = frames.div_ceil(buckets).max(1);
        let actual_buckets = frames.div_ceil(frames_per_bucket);
        let mut min = Vec::with_capacity(actual_buckets);
        let mut max = Vec::with_capacity(actual_buckets);

        let left = audio.left();
        let right = audio.right();
        for start in (0..frames).step_by(frames_per_bucket) {
            let end = (start + frames_per_bucket).min(frames);
            let mut lo = f32::INFINITY;
            let mut hi = f32::NEG_INFINITY;
            for i in start..end {
                let m = 0.5 * (left[i] + right[i]);
                if m.is_finite() {
                    lo = lo.min(m);
                    hi = hi.max(m);
                }
            }
            if !lo.is_finite() || !hi.is_finite() {
                lo = 0.0;
                hi = 0.0;
            }
            min.push(lo);
            max.push(hi);
        }

        Self {
            frames_per_bucket,
            min,
            max,
        }
    }
}

/// Validated immutable separated track ready for lock-free RT playback & stem-aware analysis.
///
/// All 4 stems are guaranteed to share identical `sample_rate` and `frames`.
#[derive(Debug, Clone)]
pub struct SeparatedTrack {
    id: u64,
    title: String,
    sample_rate: u32,
    frames: usize,
    stems: [StereoBuffer; 4],
    peaks: [WaveformPeaks; 4],
}

impl SeparatedTrack {
    /// Construct a validated separated track from 4 stems and their precomputed peaks.
    pub fn new(
        id: u64,
        title: String,
        stems: [StereoBuffer; 4],
        peaks: [WaveformPeaks; 4],
    ) -> Result<Self, CoreError> {
        let sample_rate = stems[0].sample_rate();
        let frames = stems[0].frames();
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
            let pk = &peaks[kind.index()];
            if pk.frames_per_bucket == 0 {
                return Err(CoreError::InvalidAudio(format!(
                    "stem '{}' waveform peaks frames_per_bucket must be > 0",
                    kind.as_str()
                )));
            }
            if pk.min.len() != pk.max.len() {
                return Err(CoreError::InvalidAudio(format!(
                    "stem '{}' waveform peaks min/max length mismatch",
                    kind.as_str()
                )));
            }
        }
        Ok(Self {
            id,
            title,
            sample_rate,
            frames,
            stems,
            peaks,
        })
    }

    /// Construct a validated separated track and automatically compute waveform peaks.
    pub fn from_stems(
        id: u64,
        title: String,
        stems: [StereoBuffer; 4],
        waveform_buckets: usize,
    ) -> Result<Self, CoreError> {
        let peaks = [
            WaveformPeaks::compute(&stems[0], waveform_buckets),
            WaveformPeaks::compute(&stems[1], waveform_buckets),
            WaveformPeaks::compute(&stems[2], waveform_buckets),
            WaveformPeaks::compute(&stems[3], waveform_buckets),
        ];
        Self::new(id, title, stems, peaks)
    }

    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[must_use]
    pub fn frames(&self) -> usize {
        self.frames
    }

    #[must_use]
    pub fn duration_secs(&self) -> f64 {
        self.frames as f64 / f64::from(self.sample_rate)
    }

    #[must_use]
    pub fn stem(&self, kind: StemKind) -> &StereoBuffer {
        &self.stems[kind.index()]
    }

    #[must_use]
    pub fn stems(&self) -> &[StereoBuffer; 4] {
        &self.stems
    }

    #[must_use]
    pub fn peaks(&self, kind: StemKind) -> &WaveformPeaks {
        &self.peaks[kind.index()]
    }

    #[must_use]
    pub fn all_peaks(&self) -> &[WaveformPeaks; 4] {
        &self.peaks
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_buffer_and_separated_track_enforce_invariants() {
        assert!(StereoBuffer::new(0, vec![0.0], vec![0.0]).is_err());
        assert!(StereoBuffer::new(44_100, vec![0.0, 0.1], vec![0.0]).is_err());

        let a = StereoBuffer::new(44_100, vec![0.5; 100], vec![-0.5; 100]).unwrap();
        let b_wrong_len = StereoBuffer::new(44_100, vec![0.0; 99], vec![0.0; 99]).unwrap();
        let b_wrong_sr = StereoBuffer::new(48_000, vec![0.0; 100], vec![0.0; 100]).unwrap();

        assert!(
            SeparatedTrack::from_stems(
                1,
                "bad-len".into(),
                [a.clone(), b_wrong_len, a.clone(), a.clone()],
                16
            )
            .is_err()
        );
        assert!(
            SeparatedTrack::from_stems(
                2,
                "bad-sr".into(),
                [a.clone(), b_wrong_sr, a.clone(), a.clone()],
                16
            )
            .is_err()
        );

        let track =
            SeparatedTrack::from_stems(3, "ok".into(), [a.clone(), a.clone(), a.clone(), a], 20)
                .unwrap();
        assert_eq!(track.id(), 3);
        assert_eq!(track.frames(), 100);
        assert_eq!(track.peaks(StemKind::Drums).min.len(), 20);
        assert_eq!(track.peaks(StemKind::Drums).max.len(), 20);
    }

    #[test]
    fn waveform_peaks_captures_exact_min_max_envelope() {
        let left = vec![-0.8, 0.2, 0.6, -0.4, 0.1, 0.9, -0.3, 0.0];
        let right = left.clone();
        let buf = StereoBuffer::new(44_100, left, right).unwrap();
        let peaks = WaveformPeaks::compute(&buf, 2);
        assert_eq!(peaks.frames_per_bucket, 4);
        assert_eq!(peaks.min, vec![-0.8, -0.3]);
        assert_eq!(peaks.max, vec![0.6, 0.9]);
    }
}
