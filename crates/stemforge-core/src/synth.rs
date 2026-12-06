//! Deterministic synthetic audio fixtures shared by unit and integration tests across crates.
//! Zero external or copyrighted audio files are ever required.

use crate::{PitchClass, StereoBuffer};

/// Convert a MIDI note number (`A4 = 69 = 440 Hz`) to Hz.
#[must_use]
pub fn midi_to_hz(midi: f64) -> f64 {
    440.0 * 2.0_f64.powf((midi - 69.0) / 12.0)
}

/// Generate a deterministic stereo sine wave.
#[must_use]
pub fn sine_stereo(
    sample_rate: u32,
    duration_secs: f64,
    freq_hz: f64,
    amp_l: f32,
    amp_r: f32,
) -> StereoBuffer {
    let frames = (f64::from(sample_rate) * duration_secs).round() as usize;
    let sr = f64::from(sample_rate);
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for i in 0..frames {
        let s = (std::f64::consts::TAU * freq_hz * i as f64 / sr).sin() as f32;
        left.push(s * amp_l);
        right.push(s * amp_r);
    }
    StereoBuffer::new(sample_rate, left, right).expect("valid synthetic sine buffer")
}

/// Generate a crisp deterministic percussion click track (`drums` stem) at exact `bpm`.
#[must_use]
pub fn click_track_drums(sample_rate: u32, duration_secs: f64, bpm: f64) -> StereoBuffer {
    let frames = (f64::from(sample_rate) * duration_secs).round() as usize;
    let sr = f64::from(sample_rate);
    let beat_period = 60.0 / bpm;
    let mut left = vec![0.0_f32; frames];
    let mut right = vec![0.0_f32; frames];

    let mut rng_state: u64 = 0xD1CE_5EED_2026_u64;
    let mut next_noise = || -> f64 {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((rng_state >> 33) as u32) as f64 / (u32::MAX as f64 / 2.0)) - 1.0
    };

    for i in 0..frames {
        let t = i as f64 / sr;
        let beat_f = t / beat_period;
        let beat_idx = beat_f.floor() as usize;
        let phase = beat_f.fract() * beat_period;

        let accent = if beat_idx.is_multiple_of(4) {
            1.25
        } else {
            0.85
        };
        let kick_env = (-32.0 * phase).exp();
        let kick_freq = 50.0 + 110.0 * (-40.0 * phase).exp();
        let kick = 0.45 * accent * kick_env * (std::f64::consts::TAU * kick_freq * phase).sin();
        let click = if beat_idx % 2 == 1 {
            0.20 * (-45.0 * phase).exp() * next_noise()
        } else {
            0.0
        };
        let v = (kick + click).clamp(-0.98, 0.98) as f32;
        left[i] = v;
        right[i] = v;
    }

    StereoBuffer::new(sample_rate, left, right).expect("valid synthetic click track")
}

/// Segment descriptor for generating separated synthetic 4-stem musical chord progressions,
/// including slash/inverted chords (`bass_pc != chord_pcs[0]`).
#[derive(Debug, Clone)]
pub struct SynthChordSegment {
    pub beats: usize,
    pub chord_pcs: Vec<PitchClass>,
    pub bass_pc: PitchClass,
}

/// Synthesize cleanly separated `[Drums, Bass, Other, Vocals]` stems for a chord progression
/// at exact `bpm`, designed for testing stem-aware beat tracking, chord recognition, and slash bass.
#[must_use]
pub fn chord_progression_stems(
    sample_rate: u32,
    bpm: f64,
    segments: &[SynthChordSegment],
) -> [StereoBuffer; 4] {
    let beat_sec = 60.0 / bpm;
    let total_beats: usize = segments.iter().map(|s| s.beats).sum();
    let duration_secs = total_beats as f64 * beat_sec;
    let frames = (f64::from(sample_rate) * duration_secs).round() as usize;
    let sr = f64::from(sample_rate);

    let drums = click_track_drums(sample_rate, duration_secs, bpm);
    let mut bass_l = vec![0.0_f32; frames];
    let mut bass_r = vec![0.0_f32; frames];
    let mut other_l = vec![0.0_f32; frames];
    let mut other_r = vec![0.0_f32; frames];
    let mut vocals_l = vec![0.0_f32; frames];
    let mut vocals_r = vec![0.0_f32; frames];

    let mut cur_beat = 0usize;
    for seg in segments {
        let start_frame = ((cur_beat as f64 * beat_sec) * sr).round() as usize;
        let end_frame = (((cur_beat + seg.beats) as f64 * beat_sec) * sr)
            .round()
            .min(frames as f64) as usize;
        cur_beat += seg.beats;

        // Place bass in octave 2 (E2=40..D#3=51, ~65..130 Hz — right inside real electric bass range)
        let bass_midi = 36.0 + seg.bass_pc.index() as f64;
        let bass_hz = midi_to_hz(bass_midi);

        // Place chord tones cleanly around octave 4 (C4=60..B4=71) with gentle harmonics
        let chord_freqs: Vec<f64> = seg
            .chord_pcs
            .iter()
            .map(|pc| midi_to_hz(60.0 + pc.index() as f64))
            .collect();

        // Non-chord-tone vibrato vocal line in octave 5 to verify stem-aware analyzer ignores vocals
        let vocal_hz = midi_to_hz(74.0 + (cur_beat % 5) as f64);

        let seg_len = end_frame.saturating_sub(start_frame).max(1);
        for i in start_frame..end_frame {
            let local = i - start_frame;
            let t = i as f64 / sr;
            let fade_in = (local as f64 / (0.015 * sr)).min(1.0);
            let fade_out = ((seg_len - 1 - local) as f64 / (0.015 * sr)).min(1.0);
            let env = fade_in * fade_out;

            // Bass stem: strong fundamental + gentle 2nd harmonic
            let b = env
                * (0.45 * (std::f64::consts::TAU * bass_hz * t).sin()
                    + 0.14 * (std::f64::consts::TAU * 2.0 * bass_hz * t).sin());
            bass_l[i] = b as f32;
            bass_r[i] = b as f32;

            // Other stem: rich polyphonic chord voicing across 2 octaves (rootless or full triad/7th)
            let mut sum_o = 0.0_f64;
            let norm = 1.0 / (chord_freqs.len().max(1) as f64);
            for &f in &chord_freqs {
                sum_o += 0.42 * (std::f64::consts::TAU * f * t).sin()
                    + 0.14 * (std::f64::consts::TAU * 2.0 * f * t).sin();
            }
            let o = env * sum_o * norm;
            other_l[i] = o as f32;
            other_r[i] = o as f32;

            // Vocals stem: intentional pitch-modulated melody
            let vib = 1.0 + 0.012 * (std::f64::consts::TAU * 5.5 * t).sin();
            let v = env * 0.25 * (std::f64::consts::TAU * vocal_hz * vib * t).sin();
            vocals_l[i] = v as f32;
            vocals_r[i] = v as f32;
        }
    }

    let bass = StereoBuffer::new(sample_rate, bass_l, bass_r).expect("valid bass");
    let other = StereoBuffer::new(sample_rate, other_l, other_r).expect("valid other");
    let vocals = StereoBuffer::new(sample_rate, vocals_l, vocals_r).expect("valid vocals");

    // Ensure drums matches exact `frames` length
    let drums_l = drums.left()[..frames.min(drums.frames())].to_vec();
    let drums_r = drums.right()[..frames.min(drums.frames())].to_vec();
    let drums = StereoBuffer::new(sample_rate, drums_l, drums_r).expect("valid drums");

    [drums, bass, other, vocals]
}
