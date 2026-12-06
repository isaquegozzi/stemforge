use std::sync::atomic::AtomicBool;
use stemforge_chords::{
    ChordSheet, StemAwareChordAnalyzer, decode_chords, extract_beat_bass_f0, extract_beat_chroma,
    extract_beat_grid,
};
use stemforge_core::synth::{SynthChordSegment, chord_progression_stems, click_track_drums};
use stemforge_core::{
    BeatGrid, ChordAnalyzer, ChordEvent, ChordQuality, CoreError, PitchClass, StemKind,
    StereoBuffer,
};

fn chord_at(chords: &[ChordEvent], time_sec: f64) -> &ChordEvent {
    chords
        .iter()
        .find(|c| time_sec >= c.start_sec && time_sec < c.end_sec)
        .unwrap_or_else(|| {
            panic!("no chord event found at {time_sec:.3}s in {chords:#?}");
        })
}

fn assert_contiguous_chords(chords: &[ChordEvent], duration_secs: f64) {
    assert!(!chords.is_empty(), "expected non-empty chord list");
    assert!(
        chords[0].start_sec.abs() <= 1e-9,
        "expected first chord to start at 0.0, got {}",
        chords[0].start_sec
    );
    for pair in chords.windows(2) {
        assert!(
            pair[0].end_sec > pair[0].start_sec,
            "non-positive chord duration: {:?}",
            pair[0]
        );
        assert!(
            (pair[0].end_sec - pair[1].start_sec).abs() <= 1e-6,
            "gap/overlap between adjacent chords: {:.6} vs {:.6}",
            pair[0].end_sec,
            pair[1].start_sec
        );
    }
    let last = chords.last().unwrap();
    assert!(
        (last.end_sec - duration_secs).abs() <= 1e-6,
        "expected last chord to end at {duration_secs:.6}, got {:.6}",
        last.end_sec
    );
}

fn seg(beats: usize, chord_pcs: &[PitchClass], bass_pc: PitchClass) -> SynthChordSegment {
    SynthChordSegment {
        beats,
        chord_pcs: chord_pcs.to_vec(),
        bass_pc,
    }
}

#[test]
fn beat_tracker_detects_exact_bpm_and_beat_grid_from_drums_stem() {
    let cancel = AtomicBool::new(false);

    // Full 60..=200 BPM sweep at 44.1 kHz (tight ±0.5 BPM tolerance per ARCHITECTURE.md)
    for &true_bpm in &[70.0_f64, 90.0, 120.0, 144.0, 175.0, 190.0] {
        verify_click_track_tempo(44_100, 12.0, true_bpm, &cancel);
    }

    // Rate-aware verification at 8 kHz and 22.05 kHz
    verify_click_track_tempo(8_000, 12.0, 120.0, &cancel);
    verify_click_track_tempo(22_050, 12.0, 90.0, &cancel);
    verify_click_track_tempo(22_050, 12.0, 144.0, &cancel);

    // Alternating kick/snare with quiet 8th-note hi-hats at 90 BPM must stay at 90 BPM (not double to 180)
    let sample_rate = 44_100;
    let duration_secs = 12.0;
    let sr = f64::from(sample_rate);
    let frames = (sr * duration_secs).round() as usize;
    let beat_period = 60.0 / 90.0;
    let mut left = vec![0.0_f32; frames];
    let mut rng: u64 = 0xBEEF_CAFE_1234_5678;
    let mut next_noise = || -> f64 {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (((rng >> 33) as u32) as f64 / (u32::MAX as f64 / 2.0)) - 1.0
    };
    for (i, dst) in left.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let beat_f = t / beat_period;
        let beat_idx = beat_f.floor() as usize;
        let phase = beat_f.fract() * beat_period;

        // Kick on beats 0 & 2, snare on beats 1 & 3, quiet hi-hat on 8th-note offbeats
        let main_hit = if beat_idx.is_multiple_of(2) {
            let accent = if beat_idx.is_multiple_of(4) { 1.2 } else { 0.9 };
            0.55 * accent
                * (-32.0 * phase).exp()
                * (std::f64::consts::TAU * (55.0 + 95.0 * (-40.0 * phase).exp()) * phase).sin()
        } else {
            0.48 * (-36.0 * phase).exp() * next_noise()
        };
        let half_phase = (beat_f * 2.0).fract() * (0.5 * beat_period);
        let hat = if (beat_f * 2.0).floor() as usize % 2 == 1 {
            0.09 * (-80.0 * half_phase).exp() * next_noise()
        } else {
            0.0
        };
        *dst = (main_hit + hat).clamp(-0.98, 0.98) as f32;
    }
    let drums = StereoBuffer::new(sample_rate, left.clone(), left).unwrap();
    let silence = StereoBuffer::silence(sample_rate, frames).unwrap();
    let grid =
        extract_beat_grid(&[drums, silence.clone(), silence.clone(), silence], &cancel).unwrap();
    assert!(
        (grid.bpm - 90.0).abs() < 0.5,
        "alternating kick-snare 90 BPM track mis-detected as {:.2} BPM",
        grid.bpm
    );
}

fn verify_click_track_tempo(
    sample_rate: u32,
    duration_secs: f64,
    true_bpm: f64,
    cancel: &AtomicBool,
) {
    let drums = click_track_drums(sample_rate, duration_secs, true_bpm);
    let frames = drums.frames();
    let silence = StereoBuffer::silence(sample_rate, frames).unwrap();
    let stems = [drums, silence.clone(), silence.clone(), silence];

    let grid = extract_beat_grid(&stems, cancel).unwrap();
    let bpm_err = (grid.bpm - true_bpm).abs();
    assert!(
        bpm_err < 0.5,
        "sr={sample_rate}, true_bpm={true_bpm}: detected={:.3} (err={bpm_err:.3} BPM >= 0.5)",
        grid.bpm
    );
    assert_eq!(grid.time_signature_num, 4);
    assert!(
        grid.beat_times_sec.len() >= 12,
        "expected substantial beat grid for sr={sample_rate}, {true_bpm} BPM, got {}",
        grid.beat_times_sec.len()
    );

    // Strictly monotonic beat times
    for pair in grid.beat_times_sec.windows(2) {
        assert!(
            pair[1] > pair[0],
            "beat_times_sec not strictly monotonic at sr={sample_rate}, {true_bpm} BPM: {:?}",
            pair
        );
    }

    // Median distance from detected beats to nearest true beat < 25 ms
    let beat_period = 60.0 / true_bpm;
    let mut errors: Vec<f64> = grid
        .beat_times_sec
        .iter()
        .map(|&t| {
            let nearest_idx = (t / beat_period).round().max(0.0);
            (t - nearest_idx * beat_period).abs()
        })
        .collect();
    errors.sort_by(f64::total_cmp);
    let median_err = errors[errors.len() / 2];
    assert!(
        median_err < 0.025,
        "sr={sample_rate}, true_bpm={true_bpm}: median beat timing error {median_err:.4}s >= 0.025s (detected_bpm={:.2})",
        grid.bpm
    );

    // Downbeat indices non-empty, sorted ascending, strictly in-bounds, and aligned to 4/4 bars
    assert!(
        !grid.downbeat_indices.is_empty(),
        "downbeat_indices should be non-empty at sr={sample_rate}, {true_bpm} BPM"
    );
    for pair in grid.downbeat_indices.windows(2) {
        assert!(
            pair[1] > pair[0],
            "downbeat_indices must be strictly ascending"
        );
        assert_eq!(pair[1] - pair[0], 4, "4/4 downbeats should step by 4 beats");
    }
    for &idx in &grid.downbeat_indices {
        assert!(idx < grid.beat_times_sec.len());
        assert!(grid.is_downbeat(idx));
        let t = grid.beat_times_sec[idx];
        let bar_period = 4.0 * beat_period;
        let bar_err = (t - (t / bar_period).round() * bar_period).abs();
        assert!(
            bar_err < 0.05,
            "sr={sample_rate}, true_bpm={true_bpm}: downbeat at {t:.3}s misaligned with 4/4 bar (err={bar_err:.3}s)"
        );
    }
}

#[test]
fn drumless_track_falls_back_gracefully_and_still_detects_chords() {
    use PitchClass::*;

    let sample_rate = 44_100;
    let bpm = 120.0;
    let segments = [
        seg(4, &[C, E, G], C),
        seg(4, &[G, B, D], G),
        seg(4, &[A, C, E], A),
        seg(4, &[F, A, C], F),
    ];

    let mut stems = chord_progression_stems(sample_rate, bpm, &segments);
    let frames = stems[0].frames();
    let duration_secs = stems[0].duration_secs();
    stems[StemKind::Drums.index()] = StereoBuffer::silence(sample_rate, frames).unwrap();

    let analyzer = StemAwareChordAnalyzer::new();
    let cancel = AtomicBool::new(false);
    let analysis = analyzer.analyze_stems(&stems, &cancel).unwrap();

    assert!(
        (60.0..=200.0).contains(&analysis.beat_grid.bpm),
        "fallback BPM out of valid range: {}",
        analysis.beat_grid.bpm
    );
    assert!(!analysis.beat_grid.beat_times_sec.is_empty());
    assert_contiguous_chords(&analysis.chords, duration_secs);

    let expected = [
        (1.0, Some(C), ChordQuality::Major, "C"),
        (3.0, Some(G), ChordQuality::Major, "G"),
        (5.0, Some(A), ChordQuality::Minor, "Am"),
        (7.0, Some(F), ChordQuality::Major, "F"),
    ];

    for &(mid_sec, exp_root, exp_quality, exp_sym) in &expected {
        let ev = chord_at(&analysis.chords, mid_sec);
        assert_eq!(ev.root, exp_root, "root mismatch at {mid_sec}s: {ev:?}");
        assert_eq!(
            ev.quality, exp_quality,
            "quality mismatch at {mid_sec}s: {ev:?}"
        );
        assert_eq!(ev.display_symbol(false), exp_sym);
    }
}

#[test]
fn recognizes_triads_and_sevenths_while_ignoring_non_chord_vibrato_vocals() {
    use PitchClass::*;

    let sample_rate = 44_100;
    let bpm = 120.0;
    let segments = [
        seg(4, &[C, E, G], C),    // 0.0..2.0   -> C
        seg(4, &[G, B, D], G),    // 2.0..4.0   -> G
        seg(4, &[A, C, E], A),    // 4.0..6.0   -> Am
        seg(4, &[F, A, C], F),    // 6.0..8.0   -> F
        seg(4, &[D, F, A, C], D), // 8.0..10.0  -> Dm7
        seg(4, &[G, B, D, F], G), // 10.0..12.0 -> G7
        seg(4, &[C, E, G], C),    // 12.0..14.0 -> C
    ];

    let mut stems = chord_progression_stems(sample_rate, bpm, &segments);
    let frames = stems[0].frames();
    let duration_secs = stems[0].duration_secs();
    let sr = f64::from(sample_rate);

    // Replace vocals with a loud clashing non-chord-tone (F#4 / C#5) vibrato melody
    // to prove stem-aware chord recognition completely ignores `stems[Vocals]`.
    let mut v_l = Vec::with_capacity(frames);
    let mut v_r = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = i as f64 / sr;
        let base_hz = if ((t * 2.0) as usize).is_multiple_of(2) {
            369.994 // F#4 (tritone clash against C)
        } else {
            554.365 // C#5 (minor 2nd clash against C)
        };
        let vib = 1.0 + 0.025 * (std::f64::consts::TAU * 6.0 * t).sin();
        let s = (0.85 * (std::f64::consts::TAU * base_hz * vib * t).sin()) as f32;
        v_l.push(s);
        v_r.push(s);
    }
    stems[StemKind::Vocals.index()] = StereoBuffer::new(sample_rate, v_l, v_r).unwrap();

    let analyzer = StemAwareChordAnalyzer::new();
    let cancel = AtomicBool::new(false);
    let analysis = analyzer.analyze_stems(&stems, &cancel).unwrap();

    assert_contiguous_chords(&analysis.chords, duration_secs);
    assert_eq!(analysis.key_root, C, "expected global key C Major");
    assert!(!analysis.key_is_minor, "expected Major key, got Minor");

    let expected = [
        (1.0, Some(C), ChordQuality::Major, "C"),
        (3.0, Some(G), ChordQuality::Major, "G"),
        (5.0, Some(A), ChordQuality::Minor, "Am"),
        (7.0, Some(F), ChordQuality::Major, "F"),
        (9.0, Some(D), ChordQuality::Minor7, "Dm7"),
        (11.0, Some(G), ChordQuality::Dominant7, "G7"),
        (13.0, Some(C), ChordQuality::Major, "C"),
    ];

    for &(mid_sec, exp_root, exp_quality, exp_sym) in &expected {
        let ev = chord_at(&analysis.chords, mid_sec);
        assert_eq!(ev.root, exp_root, "wrong root at {mid_sec}s: {ev:?}");
        assert_eq!(
            ev.quality, exp_quality,
            "wrong quality at {mid_sec}s: {ev:?}"
        );
        assert_eq!(
            ev.bass, None,
            "expected root-position chord at {mid_sec}s: {ev:?}"
        );
        assert_eq!(ev.display_symbol(false), exp_sym);
        assert!(ev.confidence > 0.7 && ev.confidence <= 1.0);
        assert!(!ev.user_edited);
    }
}

#[test]
fn stem_aware_slash_chord_disambiguation_detects_inversions_accurately() {
    use PitchClass::*;

    let sample_rate = 44_100;
    let bpm = 120.0;
    let segments = [
        seg(4, &[C, E, G], C),   // 0.0..2.0   -> C
        seg(4, &[C, E, G], E),   // 2.0..4.0   -> C/E
        seg(4, &[F, A, C], F),   // 4.0..6.0   -> F
        seg(4, &[G, B, D], B),   // 6.0..8.0   -> G/B
        seg(4, &[A, C, E], A),   // 8.0..10.0  -> Am
        seg(4, &[A, C, E], G),   // 10.0..12.0 -> Am/G
        seg(4, &[D, Fs, A], Fs), // 12.0..14.0 -> D/F#
        seg(4, &[G, B, D], G),   // 14.0..16.0 -> G
    ];

    let stems = chord_progression_stems(sample_rate, bpm, &segments);
    let duration_secs = stems[0].duration_secs();
    let analyzer = StemAwareChordAnalyzer::new();
    let cancel = AtomicBool::new(false);
    let analysis = analyzer.analyze_stems(&stems, &cancel).unwrap();

    assert_contiguous_chords(&analysis.chords, duration_secs);

    let expected = [
        (1.0, Some(C), ChordQuality::Major, None, "C"),
        (3.0, Some(C), ChordQuality::Major, Some(E), "C/E"),
        (5.0, Some(F), ChordQuality::Major, None, "F"),
        (7.0, Some(G), ChordQuality::Major, Some(B), "G/B"),
        (9.0, Some(A), ChordQuality::Minor, None, "Am"),
        (11.0, Some(A), ChordQuality::Minor, Some(G), "Am/G"),
        (13.0, Some(D), ChordQuality::Major, Some(Fs), "D/F#"),
        (15.0, Some(G), ChordQuality::Major, None, "G"),
    ];

    for &(mid_sec, exp_root, exp_quality, exp_bass, exp_sym) in &expected {
        let ev = chord_at(&analysis.chords, mid_sec);
        assert_eq!(ev.root, exp_root, "wrong root at {mid_sec}s: {ev:?}");
        assert_eq!(
            ev.quality, exp_quality,
            "wrong quality at {mid_sec}s: {ev:?}"
        );
        assert_eq!(ev.bass, exp_bass, "wrong bass at {mid_sec}s: {ev:?}");
        assert_eq!(ev.display_symbol(false), exp_sym);
    }
}

#[test]
fn transposition_and_manual_override_layer_sync_instantaneously() {
    use PitchClass::*;

    let sample_rate = 44_100;
    let bpm = 120.0;
    let segments = [
        seg(4, &[C, E, G], E), // 0..2s: C/E
        seg(4, &[G, B, D], B), // 2..4s: G/B
        seg(4, &[A, C, E], A), // 4..6s: Am
        seg(4, &[F, A, C], F), // 6..8s: F
    ];

    let stems = chord_progression_stems(sample_rate, bpm, &segments);
    let duration_secs = stems[0].duration_secs();
    let analyzer = StemAwareChordAnalyzer::new();
    let cancel = AtomicBool::new(false);
    let analysis = analyzer.analyze_stems(&stems, &cancel).unwrap();

    let mut sheet = ChordSheet::new(analysis);
    assert!(!sheet.is_empty());

    // Live transposition across +2, -2, -3, +6, -6 semitones
    let c_e_at_1 = sheet.chord_at_time(1.0, 0).unwrap();
    assert_eq!(c_e_at_1.display_symbol(false), "C/E");

    let g_b_at_3 = sheet.chord_at_time(3.0, 0).unwrap();
    assert_eq!(g_b_at_3.display_symbol(false), "G/B");

    // +2 semitones: C/E -> D/F#, G/B -> A/C#
    assert_eq!(
        sheet.chord_at_time(1.0, 2).unwrap().display_symbol(false),
        "D/F#"
    );
    assert_eq!(
        sheet.chord_at_time(3.0, 2).unwrap().display_symbol(false),
        "A/C#"
    );

    // -2 semitones with flat spelling: C/E -> Bb/D
    assert_eq!(
        sheet.chord_at_time(1.0, -2).unwrap().display_symbol(true),
        "Bb/D"
    );

    // -3 semitones: C/E -> A/C#, G/B -> E/G#
    assert_eq!(
        sheet.chord_at_time(1.0, -3).unwrap().display_symbol(false),
        "A/C#"
    );
    assert_eq!(
        sheet.chord_at_time(3.0, -3).unwrap().display_symbol(false),
        "E/G#"
    );

    // +6 and -6 semitones are enharmonically equivalent (tritone)
    let plus6 = sheet.effective_chords(6);
    let minus6 = sheet.effective_chords(-6);
    assert_eq!(plus6, minus6);
    assert_eq!(plus6[0].display_symbol(false), "F#/A#");
    assert_eq!(plus6[0].display_symbol(true), "Gb/Bb");

    // Key transposition
    let (orig_key, orig_minor) = sheet.effective_key(0);
    assert_eq!(sheet.effective_key(2), (orig_key.transpose(2), orig_minor));
    assert_eq!(
        sheet.effective_key(-3),
        (orig_key.transpose(-3), orig_minor)
    );
    assert_eq!(sheet.effective_key(6), sheet.effective_key(-6));

    // chord_at_time boundary cases: NaN, ±Inf, negative, exact seam, exact end_sec, past end_sec
    assert_eq!(sheet.chord_at_time(f64::NAN, 0), None);
    assert_eq!(sheet.chord_at_time(f64::INFINITY, 0), None);
    assert_eq!(sheet.chord_at_time(f64::NEG_INFINITY, 0), None);
    assert_eq!(sheet.chord_at_time(-0.001, 0), None);
    let seam = sheet.effective_chords(0)[0].end_sec;
    assert_eq!(
        sheet.chord_at_time(seam, 0).unwrap().display_symbol(false),
        "G/B"
    );
    assert_eq!(
        sheet
            .chord_at_time(duration_secs, 0)
            .unwrap()
            .display_symbol(false),
        "F"
    );
    assert_eq!(sheet.chord_at_time(duration_secs + 0.001, 0), None);

    // Manual override canonicalization: bass == root collapses to bass == None
    sheet
        .apply_override(0, Some(D), ChordQuality::Major, Some(D))
        .unwrap();
    let canon_same_bass = sheet.effective_chords(0)[0].clone();
    assert!(canon_same_bass.user_edited);
    assert_eq!(canon_same_bass.bass, None);
    assert_eq!(canon_same_bass.display_symbol(false), "D");

    // Manual override canonicalization: NoChord clears root and bass
    sheet
        .apply_override(0, Some(C), ChordQuality::NoChord, Some(E))
        .unwrap();
    let canon_nc = sheet.effective_chords(0)[0].clone();
    assert_eq!(canon_nc.root, None);
    assert_eq!(canon_nc.quality, ChordQuality::NoChord);
    assert_eq!(canon_nc.bass, None);
    assert_eq!(canon_nc.display_symbol(false), "N");

    // Manual override canonicalization: root == None forces NoChord and clears bass
    sheet
        .apply_override(0, None, ChordQuality::Minor7, Some(G))
        .unwrap();
    let canon_none_root = sheet.effective_chords(0)[0].clone();
    assert_eq!(canon_none_root.root, None);
    assert_eq!(canon_none_root.quality, ChordQuality::NoChord);
    assert_eq!(canon_none_root.bass, None);

    // Manual override on index 0 (change C/E -> Cmaj7/E), verify user_edited & transposition
    sheet
        .apply_override(0, Some(C), ChordQuality::Major7, Some(E))
        .unwrap();
    assert!(sheet.has_override(0));
    let edited = sheet.chord_at_time(1.0, 0).unwrap();
    assert!(edited.user_edited);
    assert_eq!(edited.display_symbol(false), "Cmaj7/E");
    assert_eq!(
        sheet.chord_at_time(1.0, 2).unwrap().display_symbol(false),
        "Dmaj7/F#"
    );
    assert_eq!(
        sheet.chord_at_time(1.0, -2).unwrap().display_symbol(true),
        "Bbmaj7/D"
    );

    // Out-of-bounds override returns typed error instead of panicking
    let bad_idx = sheet.len();
    assert!(matches!(
        sheet.apply_override(bad_idx, Some(C), ChordQuality::Major, None),
        Err(CoreError::InvalidAudio(_))
    ));
    assert!(matches!(
        sheet.revert_override(bad_idx),
        Err(CoreError::InvalidAudio(_))
    ));

    // Revert single override restores original detected chord and clears user_edited
    sheet.revert_override(0).unwrap();
    assert!(!sheet.has_override(0));
    let reverted = sheet.chord_at_time(1.0, 0).unwrap();
    assert!(!reverted.user_edited);
    assert_eq!(reverted.display_symbol(false), "C/E");

    // Revert all clears multiple overrides
    sheet
        .apply_override(0, Some(D), ChordQuality::Minor7, None)
        .unwrap();
    sheet
        .apply_override(1, None, ChordQuality::NoChord, None)
        .unwrap();
    assert_eq!(sheet.effective_chords(0)[1].display_symbol(false), "N");
    sheet.revert_all();
    assert!(!sheet.has_override(0));
    assert!(!sheet.has_override(1));
}

#[test]
fn honors_cancellation_and_handles_silence_and_mismatched_stems() {
    let sample_rate = 44_100;
    let frames = sample_rate as usize * 4;
    let analyzer = StemAwareChordAnalyzer::new();

    // 1. Pre-cancelled token immediately returns CoreError::Cancelled
    let silence = StereoBuffer::silence(sample_rate, frames).unwrap();
    let silent_stems = [
        silence.clone(),
        silence.clone(),
        silence.clone(),
        silence.clone(),
    ];
    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        analyzer.analyze_stems(&silent_stems, &cancelled),
        Err(CoreError::Cancelled)
    ));
    assert!(matches!(
        extract_beat_grid(&silent_stems, &cancelled),
        Err(CoreError::Cancelled)
    ));
    assert!(matches!(
        extract_beat_chroma(&silence, &[0.0, 0.5], &cancelled),
        Err(CoreError::Cancelled)
    ));
    assert!(matches!(
        extract_beat_bass_f0(&silence, &[0.0, 0.5], &cancelled),
        Err(CoreError::Cancelled)
    ));

    // 2. Full silence returns clean NoChord with finite values and zero panics
    let ok_cancel = AtomicBool::new(false);
    let silent_analysis = analyzer.analyze_stems(&silent_stems, &ok_cancel).unwrap();
    assert!(silent_analysis.beat_grid.bpm.is_finite());
    assert_contiguous_chords(&silent_analysis.chords, 4.0);
    for ev in &silent_analysis.chords {
        assert_eq!(ev.quality, ChordQuality::NoChord);
        assert_eq!(ev.root, None);
        assert_eq!(ev.bass, None);
        assert!(ev.start_sec.is_finite() && ev.end_sec.is_finite() && ev.confidence.is_finite());
        assert_eq!(ev.display_symbol(false), "N");
    }

    // 3. Mismatched stem lengths return CoreError::InvalidAudio
    let shorter = StereoBuffer::silence(sample_rate, frames - 100).unwrap();
    let mismatched_len = [silence.clone(), shorter, silence.clone(), silence.clone()];
    assert!(matches!(
        analyzer.analyze_stems(&mismatched_len, &ok_cancel),
        Err(CoreError::InvalidAudio(_))
    ));

    // 4. Mismatched sample rates return CoreError::InvalidAudio
    let other_sr = StereoBuffer::silence(48_000, frames).unwrap();
    let mismatched_sr = [silence.clone(), silence.clone(), other_sr, silence.clone()];
    assert!(matches!(
        analyzer.analyze_stems(&mismatched_sr, &ok_cancel),
        Err(CoreError::InvalidAudio(_))
    ));

    // 5. Too-low sample rate (< 8000 Hz) returns CoreError::InvalidAudio
    let low_sr = StereoBuffer::silence(4_000, 4_000).unwrap();
    let low_stems = [low_sr.clone(), low_sr.clone(), low_sr.clone(), low_sr];
    assert!(matches!(
        analyzer.analyze_stems(&low_stems, &ok_cancel),
        Err(CoreError::InvalidAudio(_))
    ));

    // 6. Very short (< 1.0 s) and NaN/Inf-tainted buffers never panic or emit NaN
    let short_frames = sample_rate as usize / 2;
    let mut dirty = vec![0.0_f32; short_frames];
    dirty[0] = f32::NAN;
    dirty[10] = f32::INFINITY;
    dirty[20] = f32::NEG_INFINITY;
    let dirty_buf = StereoBuffer::new(sample_rate, dirty.clone(), dirty).unwrap();
    let dirty_stems = [
        dirty_buf.clone(),
        dirty_buf.clone(),
        dirty_buf.clone(),
        dirty_buf,
    ];
    let dirty_res = analyzer.analyze_stems(&dirty_stems, &ok_cancel).unwrap();
    assert!(dirty_res.beat_grid.bpm.is_finite());
    for ev in &dirty_res.chords {
        assert!(ev.start_sec.is_finite() && ev.end_sec.is_finite() && ev.confidence.is_finite());
    }
}

#[test]
fn white_noise_other_stem_decodes_as_no_chord() {
    let sample_rate = 44_100;
    let duration_secs = 6.0;
    let frames = (f64::from(sample_rate) * duration_secs).round() as usize;
    let drums = click_track_drums(sample_rate, duration_secs, 120.0);
    let silence = StereoBuffer::silence(sample_rate, frames).unwrap();

    // Deterministic white noise in `other` stem (flat across all 12 pitch classes)
    let mut rng: u64 = 0x5EED_F00D_9876_5432;
    let mut noise = Vec::with_capacity(frames);
    for _ in 0..frames {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let v = (((rng >> 33) as u32) as f64 / (u32::MAX as f64 / 2.0)) - 1.0;
        noise.push((0.35 * v) as f32);
    }
    let other_noise = StereoBuffer::new(sample_rate, noise.clone(), noise).unwrap();
    let drums_l = drums.left()[..frames.min(drums.frames())].to_vec();
    let drums_r = drums.right()[..frames.min(drums.frames())].to_vec();
    let drums = StereoBuffer::new(sample_rate, drums_l, drums_r).unwrap();

    let analyzer = StemAwareChordAnalyzer::new();
    let cancel = AtomicBool::new(false);
    let analysis = analyzer
        .analyze_stems(&[drums, silence.clone(), other_noise, silence], &cancel)
        .unwrap();

    assert_contiguous_chords(&analysis.chords, duration_secs);
    for ev in &analysis.chords {
        assert_eq!(
            ev.quality,
            ChordQuality::NoChord,
            "white-noise `other` stem should decode as NoChord, got {ev:?}"
        );
        assert_eq!(ev.root, None);
        assert_eq!(ev.bass, None);
    }
}

#[test]
fn recognizes_unbalanced_minus_3db_seventh_chords() {
    use PitchClass::*;

    let sample_rate = 44_100;
    let bpm = 120.0;
    let sr = f64::from(sample_rate);
    let beat_sec = 60.0 / bpm;
    // 4 chords × 4 beats = 8.0s: C -> Dm7 (-3 dB 7th) -> G7 (-3 dB 7th) -> C
    let seventh_gain = 10.0_f64.powf(-3.0 / 20.0); // ~0.7079 (-3 dB)
    type WeightedChordSpec<'a> = (&'a [(PitchClass, f64)], PitchClass, ChordQuality, &'a str);
    let specs: &[WeightedChordSpec<'_>] = &[
        (&[(C, 1.0), (E, 1.0), (G, 1.0)], C, ChordQuality::Major, "C"),
        (
            &[(D, 1.0), (F, 1.0), (A, 1.0), (C, seventh_gain)],
            D,
            ChordQuality::Minor7,
            "Dm7",
        ),
        (
            &[(G, 1.0), (B, 1.0), (D, 1.0), (F, seventh_gain)],
            G,
            ChordQuality::Dominant7,
            "G7",
        ),
        (&[(C, 1.0), (E, 1.0), (G, 1.0)], C, ChordQuality::Major, "C"),
    ];

    let duration_secs = (specs.len() * 4) as f64 * beat_sec;
    let frames = (sr * duration_secs).round() as usize;
    let drums = click_track_drums(sample_rate, duration_secs, bpm);
    let mut bass_s = vec![0.0_f32; frames];
    let mut other_s = vec![0.0_f32; frames];

    for (seg_idx, &(tones, bass_pc, _, _)) in specs.iter().enumerate() {
        let start = ((seg_idx * 4) as f64 * beat_sec * sr).round() as usize;
        let end = ((((seg_idx + 1) * 4) as f64 * beat_sec * sr).round() as usize).min(frames);
        let bass_hz = 440.0 * 2.0_f64.powf((36.0 + bass_pc.index() as f64 - 69.0) / 12.0);
        let tone_freqs: Vec<(f64, f64)> = tones
            .iter()
            .map(|&(pc, g)| {
                (
                    440.0 * 2.0_f64.powf((60.0 + pc.index() as f64 - 69.0) / 12.0),
                    g,
                )
            })
            .collect();

        for i in start..end {
            let t = i as f64 / sr;
            bass_s[i] = (0.45 * (std::f64::consts::TAU * bass_hz * t).sin()) as f32;
            let mut sum = 0.0_f64;
            for &(f, g) in &tone_freqs {
                sum += 0.35 * g * (std::f64::consts::TAU * f * t).sin();
            }
            other_s[i] = (sum / tone_freqs.len() as f64) as f32;
        }
    }

    let drums_l = drums.left()[..frames.min(drums.frames())].to_vec();
    let drums_r = drums.right()[..frames.min(drums.frames())].to_vec();
    let drums = StereoBuffer::new(sample_rate, drums_l, drums_r).unwrap();
    let bass = StereoBuffer::new(sample_rate, bass_s.clone(), bass_s).unwrap();
    let other = StereoBuffer::new(sample_rate, other_s.clone(), other_s).unwrap();
    let vocals = StereoBuffer::silence(sample_rate, frames).unwrap();

    let analyzer = StemAwareChordAnalyzer::new();
    let cancel = AtomicBool::new(false);
    let analysis = analyzer
        .analyze_stems(&[drums, bass, other, vocals], &cancel)
        .unwrap();

    assert_contiguous_chords(&analysis.chords, duration_secs);
    for (idx, &(_, exp_root, exp_qual, exp_sym)) in specs.iter().enumerate() {
        let mid_sec = idx as f64 * 2.0 + 1.0;
        let ev = chord_at(&analysis.chords, mid_sec);
        assert_eq!(
            ev.root,
            Some(exp_root),
            "root mismatch at {mid_sec}s: {ev:?}"
        );
        assert_eq!(
            ev.quality, exp_qual,
            "quality mismatch at {mid_sec}s (expected {exp_sym}): {ev:?}"
        );
        assert_eq!(ev.display_symbol(false), exp_sym);
    }
}

#[test]
fn handles_48khz_detuned_audio_extended_qualities_and_48cent_slash_lock() {
    use PitchClass::*;

    // Part A: 48 kHz, +35 cents detuned extended qualities (Major7, Sus4, Sus2, Augmented, Dim, Power5)
    let sample_rate = 48_000;
    let bpm = 120.0;
    let sr = f64::from(sample_rate);
    let beat_sec = 60.0 / bpm;

    let detune_35 = 2.0_f64.powf(0.35 / 12.0);
    let specs: &[(&[PitchClass], PitchClass, ChordQuality)] = &[
        (&[C, E, G, B], C, ChordQuality::Major7),  // Cmaj7
        (&[D, G, A], D, ChordQuality::Sus4),       // Dsus4
        (&[G, A, D], G, ChordQuality::Sus2),       // Gsus2
        (&[C, E, Gs], C, ChordQuality::Augmented), // Caug
        (&[B, D, F], B, ChordQuality::Diminished), // Bdim
        (&[E, B], E, ChordQuality::Power5),        // E5
    ];

    let duration_secs = (specs.len() * 4) as f64 * beat_sec;
    let frames = (sr * duration_secs).round() as usize;
    let drums = click_track_drums(sample_rate, duration_secs, bpm);
    let mut bass_s = vec![0.0_f32; frames];
    let mut other_s = vec![0.0_f32; frames];

    for (seg_idx, &(pcs, bass_pc, _)) in specs.iter().enumerate() {
        let start = ((seg_idx * 4) as f64 * beat_sec * sr).round() as usize;
        let end = ((((seg_idx + 1) * 4) as f64 * beat_sec * sr).round() as usize).min(frames);
        let bass_hz =
            440.0 * 2.0_f64.powf((36.0 + bass_pc.index() as f64 - 69.0) / 12.0) * detune_35;
        let freqs: Vec<f64> = pcs
            .iter()
            .map(|pc| 440.0 * 2.0_f64.powf((60.0 + pc.index() as f64 - 69.0) / 12.0) * detune_35)
            .collect();

        for i in start..end {
            let t = i as f64 / sr;
            bass_s[i] = (0.45 * (std::f64::consts::TAU * bass_hz * t).sin()) as f32;
            let mut sum = 0.0_f64;
            for &f in &freqs {
                sum += 0.40 * (std::f64::consts::TAU * f * t).sin();
            }
            other_s[i] = (sum / freqs.len() as f64) as f32;
        }
    }

    let drums_l = drums.left()[..frames.min(drums.frames())].to_vec();
    let drums_r = drums.right()[..frames.min(drums.frames())].to_vec();
    let drums = StereoBuffer::new(sample_rate, drums_l, drums_r).unwrap();
    let bass = StereoBuffer::new(sample_rate, bass_s.clone(), bass_s).unwrap();
    let other = StereoBuffer::new(sample_rate, other_s.clone(), other_s).unwrap();
    let vocals = StereoBuffer::silence(sample_rate, frames).unwrap();

    let analyzer = StemAwareChordAnalyzer::new();
    let cancel = AtomicBool::new(false);
    let analysis = analyzer
        .analyze_stems(&[drums, bass, other, vocals], &cancel)
        .unwrap();

    assert!((analysis.beat_grid.bpm - 120.0).abs() < 0.5);
    assert_contiguous_chords(&analysis.chords, duration_secs);

    for (idx, &(_, exp_root, exp_qual)) in specs.iter().enumerate() {
        let mid_sec = idx as f64 * 2.0 + 1.0;
        let ev = chord_at(&analysis.chords, mid_sec);
        assert_eq!(ev.root, Some(exp_root), "wrong root at {mid_sec}s: {ev:?}");
        assert_eq!(ev.quality, exp_qual, "wrong quality at {mid_sec}s: {ev:?}");
    }

    // Part B: +48 cents detuned slash-chord progression proving tuning propagation keeps BOTH
    // `other` and `bass` stems locked without flipping bass pitch classes across the 50-cent boundary!
    let detune_48 = 2.0_f64.powf(0.48 / 12.0);
    let slash_specs: &[(&[PitchClass], PitchClass, &str)] = &[
        (&[C, E, G], C, "C"),
        (&[C, E, G], E, "C/E"),
        (&[G, B, D], B, "G/B"),
        (&[A, C, E], A, "Am"),
    ];
    let slash_dur = (slash_specs.len() * 4) as f64 * beat_sec;
    let slash_frames = (sr * slash_dur).round() as usize;
    let s_drums = click_track_drums(sample_rate, slash_dur, bpm);
    let mut s_bass = vec![0.0_f32; slash_frames];
    let mut s_other = vec![0.0_f32; slash_frames];

    for (seg_idx, &(pcs, bass_pc, _)) in slash_specs.iter().enumerate() {
        let start = ((seg_idx * 4) as f64 * beat_sec * sr).round() as usize;
        let end = ((((seg_idx + 1) * 4) as f64 * beat_sec * sr).round() as usize).min(slash_frames);
        let bass_hz =
            440.0 * 2.0_f64.powf((36.0 + bass_pc.index() as f64 - 69.0) / 12.0) * detune_48;
        let freqs: Vec<f64> = pcs
            .iter()
            .map(|pc| 440.0 * 2.0_f64.powf((60.0 + pc.index() as f64 - 69.0) / 12.0) * detune_48)
            .collect();
        for i in start..end {
            let t = i as f64 / sr;
            s_bass[i] = (0.45 * (std::f64::consts::TAU * bass_hz * t).sin()) as f32;
            let mut sum = 0.0_f64;
            for &f in &freqs {
                sum += 0.40 * (std::f64::consts::TAU * f * t).sin();
            }
            s_other[i] = (sum / freqs.len() as f64) as f32;
        }
    }

    let sd_l = s_drums.left()[..slash_frames.min(s_drums.frames())].to_vec();
    let sd_r = s_drums.right()[..slash_frames.min(s_drums.frames())].to_vec();
    let s_drums = StereoBuffer::new(sample_rate, sd_l, sd_r).unwrap();
    let s_bass = StereoBuffer::new(sample_rate, s_bass.clone(), s_bass).unwrap();
    let s_other = StereoBuffer::new(sample_rate, s_other.clone(), s_other).unwrap();
    let s_vocals = StereoBuffer::silence(sample_rate, slash_frames).unwrap();

    let slash_analysis = analyzer
        .analyze_stems(&[s_drums, s_bass, s_other, s_vocals], &cancel)
        .unwrap();
    assert_contiguous_chords(&slash_analysis.chords, slash_dur);
    for (idx, &(_, _, exp_sym)) in slash_specs.iter().enumerate() {
        let mid_sec = idx as f64 * 2.0 + 1.0;
        let ev = chord_at(&slash_analysis.chords, mid_sec);
        assert_eq!(
            ev.display_symbol(false),
            exp_sym,
            "+48c detuned slash mismatch at {mid_sec}s: {ev:?}"
        );
    }
}

#[test]
fn minor_key_estimation_and_pedal_bass_resolution() {
    use PitchClass::*;

    let sample_rate = 44_100;
    let bpm = 120.0;
    let segments = [
        seg(4, &[A, C, E], A),     // 0..2s: Am
        seg(4, &[D, F, A], D),     // 2..4s: Dm
        seg(4, &[E, Gs, B, D], E), // 4..6s: E7
        seg(4, &[A, C, E], A),     // 6..8s: Am
        seg(4, &[F, A, C], A),     // 8..10s: F/A (3rd inversion)
        seg(4, &[E, Gs, B], A),    // 10..12s: E/A (tonic A pedal bass under V chord)
        seg(4, &[D, F, A], Gs),    // 12..14s: Dm/G# (exotic persistent pedal bass >= 2 beats)
    ];

    let stems = chord_progression_stems(sample_rate, bpm, &segments);
    let duration_secs = stems[0].duration_secs();
    let analyzer = StemAwareChordAnalyzer::new();
    let cancel = AtomicBool::new(false);
    let analysis = analyzer.analyze_stems(&stems, &cancel).unwrap();

    assert_contiguous_chords(&analysis.chords, duration_secs);
    assert_eq!(analysis.key_root, A, "expected A Minor key");
    assert!(analysis.key_is_minor, "expected Minor key, got Major");

    assert_eq!(chord_at(&analysis.chords, 1.0).display_symbol(false), "Am");
    assert_eq!(chord_at(&analysis.chords, 3.0).display_symbol(false), "Dm");
    assert_eq!(chord_at(&analysis.chords, 5.0).display_symbol(false), "E7");
    assert_eq!(chord_at(&analysis.chords, 7.0).display_symbol(false), "Am");
    assert_eq!(chord_at(&analysis.chords, 9.0).display_symbol(false), "F/A");
    assert_eq!(
        chord_at(&analysis.chords, 11.0).display_symbol(false),
        "E/A"
    );
    assert_eq!(
        chord_at(&analysis.chords, 13.0).display_symbol(false),
        "Dm/G#"
    );
}

#[test]
fn yin_bass_rejects_octave_errors_and_high_frequency_bleed() {
    use PitchClass::*;

    let sample_rate = 44_100;
    let sr = f64::from(sample_rate);
    // Test across the full electric bass register: E1 (41.2 Hz) through C4 (261.6 Hz)
    let notes: &[(f64, PitchClass)] = &[
        (41.203, E),  // E1
        (55.000, A),  // A1
        (65.406, C),  // C2
        (97.999, G),  // G2
        (146.832, D), // D3
        (261.626, C), // C4
    ];

    let beat_sec = 0.5;
    let total_secs = notes.len() as f64 * beat_sec;
    let frames = (total_secs * sr).round() as usize;
    let mut mono = vec![0.0_f32; frames];

    for (idx, &(f0, _)) in notes.iter().enumerate() {
        let start = (idx as f64 * beat_sec * sr).round() as usize;
        let end = (((idx + 1) as f64 * beat_sec * sr).round() as usize).min(frames);
        for (i, slot) in mono.iter_mut().enumerate().take(end).skip(start) {
            let t = i as f64 / sr;
            // Fundamental + strong 2nd harmonic + loud out-of-band 900 Hz bleed (must be filtered!)
            let sig = 0.45 * (std::f64::consts::TAU * f0 * t).sin()
                + 0.25 * (std::f64::consts::TAU * 2.0 * f0 * t).sin()
                + 0.40 * (std::f64::consts::TAU * 900.0 * t).sin();
            *slot = sig as f32;
        }
    }

    let bass = StereoBuffer::new(sample_rate, mono.clone(), mono).unwrap();
    let beat_times: Vec<f64> = (0..notes.len()).map(|i| i as f64 * beat_sec).collect();
    let cancel = AtomicBool::new(false);
    let detected = extract_beat_bass_f0(&bass, &beat_times, &cancel).unwrap();

    assert_eq!(detected.len(), notes.len());
    for (idx, (&(_, expected_pc), obs)) in notes.iter().zip(&detected).enumerate() {
        let (pc, conf) = obs.unwrap_or_else(|| panic!("missed bass note at beat {idx}"));
        assert_eq!(
            pc, expected_pc,
            "octave/pitch mismatch on bass beat {idx}: got {pc:?}, expected {expected_pc:?}"
        );
        assert!(
            conf >= 0.70,
            "low confidence {conf} on clean bass beat {idx}"
        );
    }
}

#[test]
fn median_chroma_rejects_transient_passing_tone_and_viterbi_prevents_flicker() {
    use PitchClass::*;

    // 1. Median chroma pooling rejects a brief 60ms wrong-note passing tone inside a 500ms C-major beat
    let sample_rate = 44_100;
    let sr = f64::from(sample_rate);
    let frames = sample_rate as usize; // 1.0 second = 2 beats @ 0.5s
    let mut sig = vec![0.0_f32; frames];
    let c_triad = [261.626_f64, 329.628, 391.995];
    let clash_fs = 369.994_f64; // F#4 passing spike for 60ms in middle of beat 0

    for (i, slot) in sig.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let mut s = 0.0_f64;
        if (0.20..0.26).contains(&t) {
            s = 0.9 * (std::f64::consts::TAU * clash_fs * t).sin();
        } else {
            for &f in &c_triad {
                s += 0.3 * (std::f64::consts::TAU * f * t).sin();
            }
        }
        *slot = s as f32;
    }

    let other = StereoBuffer::new(sample_rate, sig.clone(), sig).unwrap();
    let cancel = AtomicBool::new(false);
    let beat_chroma = extract_beat_chroma(&other, &[0.0, 0.5], &cancel).unwrap();
    assert_eq!(beat_chroma.len(), 2);
    let (c0, _) = beat_chroma[0];
    // C, E, G dominate; transient F# must be suppressed near zero by median pooling
    assert!(c0[C.index()] > 0.45 && c0[E.index()] > 0.45 && c0[G.index()] > 0.45);
    assert!(
        c0[Fs.index()] < 0.05,
        "median pooling failed to reject transient F# spike: {}",
        c0[Fs.index()]
    );

    // 2. Viterbi stay bonus suppresses a mild 1-beat chroma glitch inside a sustained C major chord,
    //    AND defensive L2 normalization accepts arbitrary unnormalized external chroma scales.
    let beat_grid = BeatGrid {
        bpm: 120.0,
        time_signature_num: 4,
        beat_times_sec: vec![0.0, 0.5, 1.0, 1.5, 2.0],
        downbeat_indices: vec![0, 4],
    };
    let mut c_vec = [0.0_f32; 12];
    c_vec[C.index()] = 100.0; // deliberately unnormalized!
    c_vec[E.index()] = 100.0;
    c_vec[G.index()] = 100.0;

    let mut glitch_vec = [0.0_f32; 12];
    glitch_vec[C.index()] = 51.0;
    glitch_vec[E.index()] = 51.0;
    glitch_vec[G.index()] = 51.0;
    glitch_vec[B.index()] = 47.0;

    let chroma_seq = vec![
        (c_vec, 0.25),
        (c_vec, 0.25),
        (glitch_vec, 0.25),
        (c_vec, 0.25),
        (c_vec, 0.25),
    ];
    let bass_seq = vec![Some((C, 0.95)); 5];

    let (_, _, events) = decode_chords(&beat_grid, 2.5, &chroma_seq, &bass_seq, &cancel).unwrap();
    assert_eq!(
        events.len(),
        1,
        "Viterbi should coalesce without 1-beat chord flicker: {events:#?}"
    );
    assert_eq!(events[0].display_symbol(false), "C");

    // 3. Slash-bass 1-beat bridge must NOT overwrite a confident 1-beat root bass note,
    //    while still bridging a genuine missing-bass (`None`) gap.
    let root_preserved_bass = vec![
        Some((E, 0.95)),
        Some((C, 0.95)), // confident 1-beat root position!
        Some((E, 0.95)),
        Some((E, 0.95)),
        Some((E, 0.95)),
    ];
    let (_, _, root_events) =
        decode_chords(&beat_grid, 2.5, &chroma_seq, &root_preserved_bass, &cancel).unwrap();
    assert_eq!(
        root_events.len(),
        3,
        "expected C/E -> C -> C/E, got {root_events:#?}"
    );
    assert_eq!(root_events[0].display_symbol(false), "C/E");
    assert_eq!(root_events[1].display_symbol(false), "C");
    assert_eq!(root_events[2].display_symbol(false), "C/E");

    let bridged_gap_bass = vec![
        Some((E, 0.95)),
        None, // missing bass detection -> bridged cleanly
        Some((E, 0.95)),
        Some((E, 0.95)),
        Some((E, 0.95)),
    ];
    let (_, _, bridged_events) =
        decode_chords(&beat_grid, 2.5, &chroma_seq, &bridged_gap_bass, &cancel).unwrap();
    assert_eq!(bridged_events.len(), 1);
    assert_eq!(bridged_events[0].display_symbol(false), "C/E");
}

#[test]
fn handles_short_sub_hop_beat_spans_and_long_1200_beat_viterbi_stability() {
    use PitchClass::*;

    let sample_rate = 44_100;
    let sr = f64::from(sample_rate);
    let cancel = AtomicBool::new(false);

    // 1. Short beat spans (< 1 chroma hop = 46.4 ms, and < 1 YIN window = 76 ms)
    let frames = sample_rate as usize; // 1.0 s
    let mut other_sig = vec![0.0_f32; frames];
    let mut bass_sig = vec![0.0_f32; frames];
    for i in 0..frames {
        let t = i as f64 / sr;
        bass_sig[i] = (0.45 * (std::f64::consts::TAU * 65.406 * t).sin()) as f32; // C2
        other_sig[i] = (0.3 * (std::f64::consts::TAU * 261.626 * t).sin()
            + 0.3 * (std::f64::consts::TAU * 329.628 * t).sin()
            + 0.3 * (std::f64::consts::TAU * 391.995 * t).sin()) as f32;
    }
    let other = StereoBuffer::new(sample_rate, other_sig.clone(), other_sig).unwrap();
    let bass = StereoBuffer::new(sample_rate, bass_sig.clone(), bass_sig).unwrap();

    // 25 ms spans (< 46.4 ms chroma hop and < 76 ms YIN frame)
    let short_beats: Vec<f64> = (0..40).map(|i| i as f64 * 0.025).collect();
    let chroma = extract_beat_chroma(&other, &short_beats, &cancel).unwrap();
    let bass_f0 = extract_beat_bass_f0(&bass, &short_beats, &cancel).unwrap();
    assert_eq!(chroma.len(), 40);
    assert_eq!(bass_f0.len(), 40);
    // Mid-track short span still recovers C major chroma and C bass cleanly
    let (mid_c, _) = chroma[20];
    assert!(mid_c[C.index()] > 0.45 && mid_c[E.index()] > 0.45 && mid_c[G.index()] > 0.45);
    assert_eq!(bass_f0[20].unwrap().0, C);

    // 2. Long-track 1200-beat Viterbi stability (10 minutes @ 120 BPM)
    let num_beats = 1200usize;
    let duration_secs = num_beats as f64 * 0.5;
    let beat_grid = BeatGrid {
        bpm: 120.0,
        time_signature_num: 4,
        beat_times_sec: (0..num_beats).map(|i| i as f64 * 0.5).collect(),
        downbeat_indices: (0..num_beats).step_by(4).collect(),
    };

    let make_triad = |a: PitchClass, b: PitchClass, c: PitchClass| {
        let mut v = [0.0_f32; 12];
        v[a.index()] = 0.577;
        v[b.index()] = 0.577;
        v[c.index()] = 0.577;
        v
    };
    let cycle = [
        (make_triad(C, E, G), C, "C"),
        (make_triad(G, B, D), G, "G"),
        (make_triad(A, C, E), A, "Am"),
        (make_triad(F, A, C), F, "F"),
    ];
    let mut chroma_1200 = Vec::with_capacity(num_beats);
    let mut bass_1200 = Vec::with_capacity(num_beats);
    for b in 0..num_beats {
        let (vec, b_pc, _) = cycle[(b / 4) % 4];
        chroma_1200.push((vec, 0.3));
        bass_1200.push(Some((b_pc, 0.95)));
    }

    let (key_root, key_is_minor, events) =
        decode_chords(&beat_grid, duration_secs, &chroma_1200, &bass_1200, &cancel).unwrap();
    assert_eq!(key_root, C);
    assert!(!key_is_minor);
    assert_contiguous_chords(&events, duration_secs);
    assert_eq!(events.len(), num_beats / 4);
    // Spot-check first, middle, and final chords for zero drift/overflow
    assert_eq!(events[0].display_symbol(false), "C");
    assert_eq!(events[150].display_symbol(false), "Am");
    assert_eq!(events[299].display_symbol(false), "F");
    for ev in &events {
        assert!(ev.confidence.is_finite() && ev.confidence > 0.9);
    }
}

#[test]
fn handles_empty_zero_frame_stems_cleanly() {
    let empty = StereoBuffer::silence(44_100, 0).unwrap();
    let stems = [empty.clone(), empty.clone(), empty.clone(), empty];
    let analyzer = StemAwareChordAnalyzer::new();
    let cancel = AtomicBool::new(false);

    let analysis = analyzer.analyze_stems(&stems, &cancel).unwrap();
    assert!(analysis.beat_grid.bpm.is_finite());
    assert!(analysis.beat_grid.beat_times_sec.is_empty());
    assert!(analysis.chords.is_empty());

    let sheet = ChordSheet::new(analysis);
    assert!(sheet.is_empty());
    assert_eq!(sheet.chord_at_time(0.0, 0), None);
}
