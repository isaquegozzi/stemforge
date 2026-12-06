//! Comprehensive deterministic DSP integration tests for `stemforge-dsp`.
//!
//! Uses exclusively deterministic synthetic signals (pure sines, localized bursts,
//! 5.1 surround channels, synthetic drum click tracks, and 4-stem mixes) with zero
//! external audio files.

use std::f64::consts::TAU;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use stemforge_core::synth::{click_track_drums, sine_stereo};
use stemforge_core::{
    AudioDecoder, AudioEncoder, BeatGrid, CoreError, ExportFormat, LoopRegion, SeparatedTrack,
    StemChannelState, StemKind, StereoBuffer,
};
use stemforge_dsp::{
    ExportMixConfig, MixerProcessor, StemForgeEncoder, SymphoniaDecoder, export_mix_to_file,
    export_single_stem_to_file, render_offline_mix, resample_stems, resample_stereo,
};

fn unique_temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!(
        "stemforge-dsp-test-{tag}-{}-{nanos}",
        std::process::id()
    ))
}

/// Hann-windowed Goertzel DFT magnitude at a single frequency (Hz).
fn goertzel_magnitude(samples: &[f32], sample_rate: f64, freq_hz: f64) -> f64 {
    let n = samples.len();
    assert!(n >= 256, "Goertzel analysis window too short: {n}");
    let omega = TAU * freq_hz / sample_rate;
    let coeff = 2.0 * omega.cos();
    let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
    for (i, &x) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - (TAU * i as f64 / (n - 1) as f64).cos());
        let s0 = f64::from(x) * w + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt() / (n as f64)
}

/// Two-stage coarse (1 Hz) + fine (0.05 Hz) dominant frequency estimator.
fn estimate_dominant_frequency_hz(
    samples: &[f32],
    sample_rate: f64,
    f_min: f64,
    f_max: f64,
) -> (f64, f64) {
    let mut best_f = f_min;
    let mut best_m = -1.0_f64;
    let mut f = f_min;
    while f <= f_max {
        let m = goertzel_magnitude(samples, sample_rate, f);
        if m > best_m {
            best_m = m;
            best_f = f;
        }
        f += 1.0;
    }

    let fine_start = (best_f - 1.5).max(f_min);
    let fine_end = (best_f + 1.5).min(f_max);
    let mut fine_f = fine_start;
    let mut best_fine_f = best_f;
    let mut best_fine_m = best_m;
    while fine_f <= fine_end {
        let m = goertzel_magnitude(samples, sample_rate, fine_f);
        if m > best_fine_m {
            best_fine_m = m;
            best_fine_f = fine_f;
        }
        fine_f += 0.05;
    }
    (best_fine_f, best_fine_m)
}

fn cents_error(measured_hz: f64, expected_hz: f64) -> f64 {
    1200.0 * (measured_hz / expected_hz).log2().abs()
}

fn deinterleave(interleaved: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let frames = interleaved.len() / 2;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for i in 0..frames {
        left.push(interleaved[i * 2]);
        right.push(interleaved[i * 2 + 1]);
    }
    (left, right)
}

fn energy_centroid(samples: &[f32]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &v) in samples.iter().enumerate() {
        let e = f64::from(v) * f64::from(v);
        num += (i as f64) * e;
        den += e;
    }
    assert!(den > 1e-4, "window has negligible energy: {den}");
    num / den
}

fn rms(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    (sum / samples.len() as f64).sqrt()
}

/// Find the sample index of the strongest short-window (5 ms) RMS onset inside `window`.
fn find_transient_onset_index(window: &[f32], sr: u32) -> usize {
    let peak = window.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
    assert!(peak > 0.05, "expected audible transient, got peak={peak}");
    // Locate the first sample reaching 25% of the local burst peak via 2 ms lookahead RMS.
    let hop = ((0.002 * f64::from(sr)).round() as usize).max(1);
    let mut max_env = 0.0_f64;
    let mut envs = Vec::with_capacity(window.len() / hop + 1);
    for start in (0..window.len()).step_by(hop) {
        let end = (start + hop).min(window.len());
        let r = rms(&window[start..end]);
        max_env = max_env.max(r);
        envs.push((start, r));
    }
    let thresh = max_env * 0.30;
    envs.iter()
        .find(|&&(_, r)| r >= thresh)
        .map_or(0, |&(idx, _)| idx)
}

#[test]
fn encoder_and_symphonia_decoder_round_trip_wav32_wav24_and_flac16() {
    let dir = unique_temp_dir("io-roundtrip");
    fs::create_dir_all(&dir).unwrap();

    // Non-block-aligned frame count (48_000 % 4096 != 0) exercises the FLAC RFC 9639 fix!
    let sr = 48_000u32;
    let frames = 48_000usize;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    for i in 0..frames {
        let t = i as f64 / f64::from(sr);
        left.push(((TAU * 440.0 * t).sin() * 0.72) as f32);
        right.push(((TAU * 659.25 * t).sin() * 0.48) as f32);
    }
    let orig = StereoBuffer::new(sr, left, right).unwrap();

    let encoder = StemForgeEncoder::new();
    let decoder = SymphoniaDecoder::new();

    let cases = [
        ("wav32", "tone32.wav", ExportFormat::Wav32Float, 1e-6_f32),
        ("wav24", "tone24.wav", ExportFormat::Wav24Pcm, 1e-5_f32),
        ("flac16", "tone16.flac", ExportFormat::Flac16, 1e-4_f32),
    ];

    for (label, filename, format, tol) in cases {
        let path = dir.join(filename);
        encoder.encode_file(&path, &orig, format).unwrap();
        let decoded = decoder
            .decode_file(&path)
            .unwrap_or_else(|e| panic!("{label} decode failed: {e}"));

        assert_eq!(decoded.sample_rate(), sr, "{label}: sample rate mismatch");
        assert_eq!(decoded.frames(), frames, "{label}: frame count mismatch");

        let max_err_l = decoded
            .left()
            .iter()
            .zip(orig.left())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_err_r = decoded
            .right()
            .iter()
            .zip(orig.right())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);

        assert!(
            max_err_l < tol && max_err_r < tol,
            "{label}: fidelity failed (max_err_l={max_err_l}, max_err_r={max_err_r}, tol={tol})"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn symphonia_decoder_downmixes_5_1_center_channel_equally_into_left_and_right() {
    let dir = unique_temp_dir("surround-5-1");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("surround_5_1_fc.wav");

    // Standard 6-channel 5.1 WAV: [FL=0, FR=1, FC=2, LFE=3, BL=4, BR=5]
    // Put a 500 Hz tone ONLY in FC (ch 2) for the first half, and distinct tones in FL/FR in the second half.
    let sr = 44_100u32;
    let half = 8_192usize;
    let total = half * 2;
    let spec = hound::WavSpec {
        channels: 6,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(&path, spec).unwrap();
    for i in 0..total {
        let t = i as f64 / f64::from(sr);
        let mut frame = [0.0_f32; 6];
        if i < half {
            frame[2] = ((TAU * 500.0 * t).sin() * 0.6) as f32;
        } else {
            frame[0] = ((TAU * 300.0 * t).sin() * 0.5) as f32;
            frame[1] = ((TAU * 700.0 * t).sin() * 0.5) as f32;
        }
        for sample in frame {
            writer.write_sample(sample).unwrap();
        }
    }
    writer.finalize().unwrap();

    let decoded = SymphoniaDecoder::new().decode_file(&path).unwrap();
    assert_eq!(decoded.sample_rate(), sr);
    assert_eq!(decoded.frames(), total);

    // First half (FC-only): L and R must be IDENTICAL and equal to FC * 0.7071!
    let expected_scale = std::f32::consts::FRAC_1_SQRT_2;
    let mut max_lr_diff = 0.0_f32;
    let mut max_fc_err = 0.0_f32;
    for i in 0..half {
        let t = i as f64 / f64::from(sr);
        let expected = ((TAU * 500.0 * t).sin() * 0.6) as f32 * expected_scale;
        let l = decoded.left()[i];
        let r = decoded.right()[i];
        max_lr_diff = max_lr_diff.max((l - r).abs());
        max_fc_err = max_fc_err
            .max((l - expected).abs())
            .max((r - expected).abs());
    }
    assert!(
        max_lr_diff < 1e-6,
        "5.1 FC channel was not mixed equally into L and R (max_lr_diff={max_lr_diff})"
    );
    assert!(
        max_fc_err < 1e-5,
        "5.1 FC channel gain deviated from 0.7071 (max_fc_err={max_fc_err})"
    );

    // Second half: FL (300 Hz) must stay on L, FR (700 Hz) must stay on R!
    let l_300 = goertzel_magnitude(&decoded.left()[half..total], f64::from(sr), 300.0);
    let l_700 = goertzel_magnitude(&decoded.left()[half..total], f64::from(sr), 700.0);
    let r_300 = goertzel_magnitude(&decoded.right()[half..total], f64::from(sr), 300.0);
    let r_700 = goertzel_magnitude(&decoded.right()[half..total], f64::from(sr), 700.0);
    assert!(
        l_300 > l_700 * 100.0 && r_700 > r_300 * 100.0,
        "5.1 FL/FR stereo separation broken: L=({l_300:.4}, {l_700:.4}) R=({r_300:.4}, {r_700:.4})"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn resample_stereo_and_stems_48k_to_44k1_preserves_pitch_within_2_cents_on_both_channels() {
    let src_sr = 48_000u32;
    let dst_sr = 44_100u32;
    let dur = 1.0_f64;

    let left_hz = 440.0_f64;
    let right_hz = 554.365_f64; // C#5
    let frames = src_sr as usize;
    let left: Vec<f32> = (0..frames)
        .map(|i| ((TAU * left_hz * i as f64 / f64::from(src_sr)).sin() * 0.7) as f32)
        .collect();
    let right: Vec<f32> = (0..frames)
        .map(|i| ((TAU * right_hz * i as f64 / f64::from(src_sr)).sin() * 0.6) as f32)
        .collect();
    let buf = StereoBuffer::new(src_sr, left, right).unwrap();

    let resampled = resample_stereo(&buf, dst_sr).unwrap();
    assert_eq!(resampled.sample_rate(), dst_sr);
    assert!(
        resampled.frames().abs_diff(dst_sr as usize) < 64,
        "unexpected resampled frame count: {}",
        resampled.frames()
    );

    let (meas_l, _) = estimate_dominant_frequency_hz(
        &resampled.left()[4_096..20_480],
        f64::from(dst_sr),
        420.0,
        460.0,
    );
    let (meas_r, _) = estimate_dominant_frequency_hz(
        &resampled.right()[4_096..20_480],
        f64::from(dst_sr),
        530.0,
        580.0,
    );
    let err_l = cents_error(meas_l, left_hz);
    let err_r = cents_error(meas_r, right_hz);
    assert!(
        err_l < 2.0 && err_r < 2.0,
        "resample pitch drift exceeded 2 cents: L={meas_l:.2}Hz ({err_l:.2}c), R={meas_r:.2}Hz ({err_r:.2}c)"
    );

    let stems = [
        sine_stereo(src_sr, dur, 220.0, 0.3, 0.3),
        sine_stereo(src_sr, dur, 330.0, 0.3, 0.3),
        sine_stereo(src_sr, dur, 440.0, 0.3, 0.3),
        sine_stereo(src_sr, dur, 550.0, 0.3, 0.3),
    ];
    let out_stems = resample_stems(&stems, dst_sr).unwrap();
    for s in &out_stems {
        assert_eq!(s.sample_rate(), dst_sr);
        assert_eq!(s.frames(), out_stems[0].frames());
    }
}

#[test]
fn mixer_solo_and_mute_isolate_and_suppress_individual_stem_frequencies() {
    let sr = 44_100u32;
    let freqs = [220.0_f64, 330.0, 440.0, 660.0];
    let stems = [
        sine_stereo(sr, 4.0, freqs[0], 0.20, 0.20), // Drums
        sine_stereo(sr, 4.0, freqs[1], 0.20, 0.20), // Bass
        sine_stereo(sr, 4.0, freqs[2], 0.20, 0.20), // Other
        sine_stereo(sr, 4.0, freqs[3], 0.20, 0.20), // Vocals
    ];
    let track = Arc::new(SeparatedTrack::from_stems(10, "iso".into(), stems, 32).unwrap());

    let (mut processor, mut handle) = MixerProcessor::new(sr).unwrap();
    handle.load_track(track).unwrap();
    handle.set_playing(true).unwrap();

    let render_steady_window = |proc: &mut MixerProcessor| -> Vec<f32> {
        let mut raw = vec![0.0_f32; 22_050 * 2];
        for chunk in raw.chunks_mut(512 * 2) {
            proc.render_interleaved(chunk);
        }
        let (left, _) = deinterleave(&raw);
        left[12_000..20_192].to_vec()
    };

    // 1) All stems unmuted -> all 4 frequencies present.
    let w_all = render_steady_window(&mut processor);
    for &f in &freqs {
        let m = goertzel_magnitude(&w_all, f64::from(sr), f);
        assert!(
            m > 0.03,
            "expected {f} Hz present when all active, got {m:.5}"
        );
    }

    // 2) Mute Bass (330 Hz) -> 330 Hz suppressed, other 3 remain strong.
    handle
        .set_stem_state(
            StemKind::Bass,
            StemChannelState {
                gain: 1.0,
                mute: true,
                solo: false,
            },
        )
        .unwrap();
    let w_mute_bass = render_steady_window(&mut processor);
    let m_bass = goertzel_magnitude(&w_mute_bass, f64::from(sr), 330.0);
    let m_other = goertzel_magnitude(&w_mute_bass, f64::from(sr), 440.0);
    assert!(
        m_bass < 1e-4 && m_other > 0.03,
        "muting Bass failed: bass={m_bass:.6}, other={m_other:.5}"
    );

    // 3) Solo Vocals (660 Hz) -> ONLY 660 Hz active, all other 3 suppressed!
    handle
        .set_stem_state(
            StemKind::Vocals,
            StemChannelState {
                gain: 1.0,
                mute: false,
                solo: true,
            },
        )
        .unwrap();
    let w_solo_vocals = render_steady_window(&mut processor);
    for (idx, &f) in freqs.iter().enumerate() {
        let m = goertzel_magnitude(&w_solo_vocals, f64::from(sr), f);
        if idx == StemKind::Vocals.index() {
            assert!(m > 0.03, "soloed Vocals ({f} Hz) too weak: {m:.5}");
        } else {
            assert!(
                m < 1e-4,
                "non-soloed stem {idx} ({f} Hz) leaked during Vocals solo: {m:.6}"
            );
        }
    }

    // 4) Solo + Mute on Vocals simultaneously -> only soloed NON-MUTED stems active -> silence!
    handle
        .set_stem_state(
            StemKind::Vocals,
            StemChannelState {
                gain: 1.0,
                mute: true,
                solo: true,
            },
        )
        .unwrap();
    let w_solo_muted = render_steady_window(&mut processor);
    let max_amp = w_solo_muted.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
    assert!(
        max_amp < 1e-5,
        "solo+mute stem must produce silence, got max_amp={max_amp}"
    );
}

#[test]
fn mixer_pitch_speed_and_drums_lock_policy_work_simultaneously() {
    let sr = 44_100u32;
    let sr_f = f64::from(sr);

    let drums_hz = 440.0_f64;
    let other_hz = 330.0_f64;
    let silence = StereoBuffer::silence(sr, (sr as usize) * 3).unwrap();
    let stems = [
        sine_stereo(sr, 3.0, drums_hz, 0.25, 0.25),
        silence.clone(),
        sine_stereo(sr, 3.0, other_hz, 0.25, 0.25),
        silence,
    ];
    let track = Arc::new(SeparatedTrack::from_stems(20, "pitch".into(), stems, 32).unwrap());

    let (mut processor, mut handle) = MixerProcessor::new(sr).unwrap();
    handle.load_track(Arc::clone(&track)).unwrap();
    handle.set_speed(0.80).unwrap();
    handle.set_pitch_semitones(3.0).unwrap();
    handle.set_transpose_drums(false).unwrap();
    handle.set_playing(true).unwrap();

    // Render 1.5s at 0.80x speed
    let out_frames = (sr as usize) * 3 / 2;
    let mut out = vec![0.0_f32; out_frames * 2];
    for chunk in out.chunks_mut(512 * 2) {
        processor.render_interleaved(chunk);
    }
    let (left, _) = deinterleave(&out);
    let win = &left[30_000..46_384];

    let expected_shifted_other = other_hz * 2.0_f64.powf(3.0 / 12.0); // ~392.44 Hz
    let expected_shifted_drums = drums_hz * 2.0_f64.powf(3.0 / 12.0); // ~523.25 Hz

    let mag_drums_orig = goertzel_magnitude(win, sr_f, drums_hz);
    let mag_drums_shifted = goertzel_magnitude(win, sr_f, expected_shifted_drums);
    let mag_other_shifted = goertzel_magnitude(win, sr_f, expected_shifted_other);
    let mag_other_orig = goertzel_magnitude(win, sr_f, other_hz);

    assert!(
        mag_drums_orig > mag_drums_shifted * 10.0 && mag_drums_orig > 0.04,
        "drums must stay untransposed at 440 Hz when transpose_drums=false: orig={mag_drums_orig:.4}, shifted={mag_drums_shifted:.4}"
    );
    assert!(
        mag_other_shifted > mag_other_orig * 10.0 && mag_other_shifted > 0.04,
        "other stem must shift +3 st to {expected_shifted_other:.2} Hz: shifted={mag_other_shifted:.4}, orig={mag_other_orig:.4}"
    );

    // Check latency-compensated audible playhead advancement matches 0.80x speed!
    let tel = handle.poll_telemetry();
    let latency_in =
        (processor.input_latency() as f64) + (processor.output_latency() as f64) * 0.80;
    let expected_audible_playhead = (out_frames as f64 * 0.80 - latency_in).round() as usize;
    assert!(
        tel.playhead_frame.abs_diff(expected_audible_playhead) < 32,
        "audible playhead expected ~{expected_audible_playhead} at 0.80x speed, got {}",
        tel.playhead_frame
    );

    // Now enable transpose_drums = true -> drums must shift to ~523.25 Hz!
    handle.set_transpose_drums(true).unwrap();
    let mut out2 = vec![0.0_f32; (sr as usize) * 2];
    for chunk in out2.chunks_mut(512 * 2) {
        processor.render_interleaved(chunk);
    }
    let (left2, _) = deinterleave(&out2);
    let win2 = &left2[20_000..36_384];
    let mag_drums_now_shifted = goertzel_magnitude(win2, sr_f, expected_shifted_drums);
    let mag_drums_now_orig = goertzel_magnitude(win2, sr_f, drums_hz);
    assert!(
        mag_drums_now_shifted > mag_drums_now_orig * 10.0 && mag_drums_now_shifted > 0.04,
        "drums must transpose +3 st when transpose_drums=true: shifted={mag_drums_now_shifted:.4}, orig={mag_drums_now_orig:.4}"
    );

    // 2) Verify genuine acoustic speed scaling via two localized bursts 1.00s apart played at 1.25x
    let burst_frames = (sr as usize) * 3;
    let mut burst_sig = vec![0.0_f32; burst_frames];
    let burst_len = 6_615usize; // 150 ms
    for &start in &[22_050usize, 66_150usize] {
        for i in 0..burst_len {
            let env = (std::f64::consts::PI * i as f64 / burst_len as f64).sin();
            burst_sig[start + i] = (env * (TAU * 330.0 * i as f64 / sr_f).sin() * 0.6) as f32;
        }
    }
    let burst_stem = StereoBuffer::new(sr, burst_sig.clone(), burst_sig).unwrap();
    let s0 = StereoBuffer::silence(sr, burst_frames).unwrap();
    let burst_track = Arc::new(
        SeparatedTrack::from_stems(
            21,
            "speed".into(),
            [s0.clone(), s0.clone(), burst_stem, s0],
            32,
        )
        .unwrap(),
    );

    let (mut p_spd, mut h_spd) = MixerProcessor::new(sr).unwrap();
    h_spd.load_track(burst_track).unwrap();
    h_spd.set_speed(1.25).unwrap();
    h_spd.set_playing(true).unwrap();

    let render_n = ((burst_frames as f64) / 1.25).ceil() as usize + 8_192;
    let mut rendered = vec![0.0_f32; render_n * 2];
    for chunk in rendered.chunks_mut(512 * 2) {
        p_spd.render_interleaved(chunk);
    }
    let (l_spd, _) = deinterleave(&rendered);
    let split = (sr as usize) * 95 / 100;
    let c1 = energy_centroid(&l_spd[..split]);
    let c2 = split as f64 + energy_centroid(&l_spd[split..]);
    let spacing_sec = (c2 - c1) / sr_f;
    let expected_spacing_sec = 1.0 / 1.25; // 0.80 s
    assert!(
        (spacing_sec - expected_spacing_sec).abs() < 0.030,
        "speed=1.25x acoustic spacing expected {expected_spacing_sec:.3}s, got {spacing_sec:.3}s"
    );
}

#[test]
fn mixer_ab_loop_keeps_playhead_strictly_bounded_without_click_discontinuities() {
    let sr = 44_100u32;
    let stems = [
        sine_stereo(sr, 2.0, 220.0, 0.25, 0.25),
        sine_stereo(sr, 2.0, 330.0, 0.15, 0.15),
        StereoBuffer::silence(sr, (sr as usize) * 2).unwrap(),
        StereoBuffer::silence(sr, (sr as usize) * 2).unwrap(),
    ];
    let track = Arc::new(SeparatedTrack::from_stems(30, "loop".into(), stems, 32).unwrap());

    let start_frame = 8_820usize; // 0.20 s
    let end_frame = 22_050usize; // 0.50 s -> 0.30 s loop

    let (mut processor, mut handle) = MixerProcessor::new(sr).unwrap();
    handle.load_track(track).unwrap();
    handle.seek_frame(start_frame).unwrap();
    handle
        .set_loop(LoopRegion {
            enabled: true,
            start_frame,
            end_frame,
        })
        .unwrap();
    handle.set_playing(true).unwrap();

    // Render ~1.62 s -> triggers >= 4 audible loop wraps past initial 150 ms warmup
    let blocks = 140usize;
    let mut all_left = Vec::with_capacity(blocks * 512);
    let mut all_right = Vec::with_capacity(blocks * 512);
    let mut buf = vec![0.0_f32; 512 * 2];

    let mut wraps_observed = 0usize;
    let mut prev_playhead = start_frame;

    for _ in 0..blocks {
        processor.render_interleaved(&mut buf);
        let tel = handle.poll_telemetry();
        assert!(tel.is_playing, "looping playback must stay active");
        assert!(
            tel.playhead_frame >= start_frame && tel.playhead_frame < end_frame,
            "playhead {} escaped loop [{start_frame}, {end_frame})",
            tel.playhead_frame
        );
        if tel.playhead_frame < prev_playhead {
            wraps_observed += 1;
        }
        prev_playhead = tel.playhead_frame;

        for i in 0..512 {
            let l = buf[i * 2];
            let r = buf[i * 2 + 1];
            assert!(
                l.is_finite() && r.is_finite(),
                "non-finite sample during loop wrap"
            );
            all_left.push(l);
            all_right.push(r);
        }
    }

    assert!(
        wraps_observed >= 4,
        "expected >= 4 audible loop wraps, observed {wraps_observed}"
    );

    let max_delta_l = all_left
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0_f32, f32::max);
    let max_delta_r = all_right
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_delta_l < 0.08 && max_delta_r < 0.08,
        "audible click discontinuity detected across loop wraps: max_delta_l={max_delta_l:.4}, max_delta_r={max_delta_r:.4}"
    );
}

#[test]
fn mixer_stops_cleanly_at_end_of_track_when_loop_disabled() {
    let sr = 44_100u32;
    let frames = 10_000usize;
    let s = sine_stereo(sr, frames as f64 / f64::from(sr), 440.0, 0.3, 0.3);
    let silence = StereoBuffer::silence(sr, s.frames()).unwrap();
    let track = Arc::new(
        SeparatedTrack::from_stems(
            35,
            "eof".into(),
            [s, silence.clone(), silence.clone(), silence],
            16,
        )
        .unwrap(),
    );
    let expected_end = track.frames();

    let (mut processor, mut handle) = MixerProcessor::new(sr).unwrap();
    handle.load_track(track).unwrap();
    handle.set_playing(true).unwrap();

    // Render past track length + stretcher latency tail (10_000 + ~6_615 = 16_615 -> 40 * 512 = 20_480)
    let mut buf = vec![0.0_f32; 512 * 2];
    for _ in 0..40 {
        processor.render_interleaved(&mut buf);
    }

    let tel = handle.poll_telemetry();
    assert!(!tel.is_playing, "mixer must stop cleanly at EOF");
    assert_eq!(tel.playhead_frame, expected_end);

    // Next callback must output exact silence
    buf.fill(1.0);
    processor.render_interleaved(&mut buf);
    assert!(
        buf.iter().all(|&v| v == 0.0),
        "post-EOF output must be exact silence"
    );
}

#[test]
fn mixer_metronome_fires_at_exact_120_bpm_beats_with_higher_downbeat_pitch() {
    let sr = 44_100u32;
    let sr_f = f64::from(sr);
    let frames = (sr as usize) * 2; // 2.0 s
    let silence = StereoBuffer::silence(sr, frames).unwrap();
    let track = Arc::new(
        SeparatedTrack::from_stems(
            40,
            "metro".into(),
            [silence.clone(), silence.clone(), silence.clone(), silence],
            32,
        )
        .unwrap(),
    );

    // 120 BPM beat grid: exact beats at 0.0s, 0.5s, 1.0s, 1.5s; downbeat at index 0 (0.0s)
    let grid = Arc::new(BeatGrid {
        bpm: 120.0,
        time_signature_num: 4,
        beat_times_sec: vec![0.0, 0.5, 1.0, 1.5],
        downbeat_indices: vec![0],
    });

    let (mut processor, mut handle) = MixerProcessor::new(sr).unwrap();
    let latency_frames = processor.input_latency() + processor.output_latency();
    let latency_sec = latency_frames as f64 / sr_f;

    handle.load_track(track).unwrap();
    handle.set_beat_grid(grid).unwrap();
    handle.set_metronome(true, 0.85).unwrap();
    handle.set_playing(true).unwrap();

    // Render full track + latency tail
    let total_render = frames + latency_frames + 1024;
    let mut raw = vec![0.0_f32; total_render * 2];
    for chunk in raw.chunks_mut(512 * 2) {
        processor.render_interleaved(chunk);
    }
    let (left, right) = deinterleave(&raw);
    assert_eq!(
        left, right,
        "metronome clicks should be center-panned stereo"
    );

    // Verify zero premature clicks before stretcher latency warmup completes
    let pre_peak = left[..latency_frames.saturating_sub(8)]
        .iter()
        .fold(0.0_f32, |m, &v| m.max(v.abs()));
    assert!(
        pre_peak < 1e-6,
        "premature click fired before latency warmup: pre_peak={pre_peak}"
    );

    // Verify audible clicks arrive at exact latency-compensated beat timestamps [0.0, 0.5, 1.0, 1.5] + latency
    let expected_beats_sec = [0.0_f64, 0.5, 1.0, 1.5];
    let mut measured_freqs = Vec::new();

    for (beat_idx, &beat_sec) in expected_beats_sec.iter().enumerate() {
        let start = ((beat_sec + latency_sec) * sr_f).round() as usize;
        let win_len = (0.025 * sr_f).round() as usize;
        let win = &left[start..start + win_len];

        let peak = win.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(
            peak > 0.35,
            "beat {beat_idx} at {beat_sec}s (+latency) missing audible click (peak={peak:.4})"
        );

        let onset_rel = win
            .iter()
            .position(|&v| v.abs() > 0.05)
            .expect("click onset not found");
        let onset_err_ms = (onset_rel as f64 / sr_f) * 1000.0;
        assert!(
            onset_err_ms < 2.0,
            "beat {beat_idx} onset delayed by {onset_err_ms:.2} ms"
        );

        let (freq_hz, _) = estimate_dominant_frequency_hz(win, sr_f, 500.0, 1600.0);
        measured_freqs.push(freq_hz);

        // Verify quiet midpoint 200 ms after each beat
        let mid_start = start + (0.20 * sr_f) as usize;
        let mid_end = (mid_start + 2_048).min(left.len());
        let mid_peak = left[mid_start..mid_end]
            .iter()
            .fold(0.0_f32, |m, &v| m.max(v.abs()));
        assert!(
            mid_peak < 1e-6,
            "unexpected residual audio between beats after {beat_sec}s (peak={mid_peak})"
        );
    }

    let downbeat_hz = measured_freqs[0];
    assert!(
        (downbeat_hz - 1200.0).abs() < 60.0,
        "expected downbeat ~1200 Hz, measured {downbeat_hz:.1} Hz"
    );
    for (idx, &reg_hz) in measured_freqs[1..].iter().enumerate() {
        assert!(
            (reg_hz - 800.0).abs() < 60.0,
            "expected regular beat {} ~800 Hz, measured {reg_hz:.1} Hz",
            idx + 1
        );
        assert!(
            downbeat_hz > reg_hz + 250.0,
            "downbeat frequency ({downbeat_hz:.1} Hz) must exceed regular beat ({reg_hz:.1} Hz)"
        );
    }
}

#[test]
fn mixer_metronome_aligns_with_stretched_drums_onsets_at_1x_and_0_75x_speed() {
    let sr = 44_100u32;
    let sr_f = f64::from(sr);
    let dur = 4.0_f64;
    let bpm = 120.0_f64;

    let drums = click_track_drums(sr, dur, bpm);
    let frames = drums.frames();
    let silence = StereoBuffer::silence(sr, frames).unwrap();

    let drums_track = Arc::new(
        SeparatedTrack::from_stems(
            41,
            "drums-only".into(),
            [drums, silence.clone(), silence.clone(), silence.clone()],
            32,
        )
        .unwrap(),
    );
    let silent_track = Arc::new(
        SeparatedTrack::from_stems(
            42,
            "silent-metro".into(),
            [silence.clone(), silence.clone(), silence.clone(), silence],
            32,
        )
        .unwrap(),
    );

    let beat_times_sec: Vec<f64> = (0..8).map(|i| i as f64 * 0.5).collect();
    let grid = Arc::new(BeatGrid {
        bpm,
        time_signature_num: 4,
        beat_times_sec,
        downbeat_indices: vec![0, 4],
    });

    for speed in [1.0_f64, 0.75_f64] {
        // Render A: stretched drums stem only (metronome disabled)
        let (mut p_drums, mut h_drums) = MixerProcessor::new(sr).unwrap();
        let out_latency = p_drums.output_latency() as f64;
        let in_latency = p_drums.input_latency() as f64;
        h_drums.load_track(Arc::clone(&drums_track)).unwrap();
        h_drums.set_speed(speed).unwrap();
        h_drums.set_playing(true).unwrap();

        // Render B: metronome only on silence stems at the exact same speed
        let (mut p_metro, mut h_metro) = MixerProcessor::new(sr).unwrap();
        h_metro.load_track(Arc::clone(&silent_track)).unwrap();
        h_metro.set_beat_grid(Arc::clone(&grid)).unwrap();
        h_metro.set_metronome(true, 0.85).unwrap();
        h_metro.set_speed(speed).unwrap();
        h_metro.set_playing(true).unwrap();

        let total_out = ((frames as f64) / speed).ceil() as usize + 10_000;
        let mut buf_d = vec![0.0_f32; total_out * 2];
        let mut buf_m = vec![0.0_f32; total_out * 2];
        for chunk in buf_d.chunks_mut(512 * 2) {
            p_drums.render_interleaved(chunk);
        }
        for chunk in buf_m.chunks_mut(512 * 2) {
            p_metro.render_interleaved(chunk);
        }
        let (drums_l, _) = deinterleave(&buf_d);
        let (metro_l, _) = deinterleave(&buf_m);

        // Compare drum onset vs metronome click onset on beats 1..=5 (0.5s, 1.0s, 1.5s, 2.0s, 2.5s)
        let lat_out_samples = in_latency / speed + out_latency;
        let half_search = (0.08 * sr_f) as usize; // +-80 ms search window around expected beat

        for beat_idx in 1..=5usize {
            let beat_src_samples = (beat_idx as f64 * 0.5) * sr_f;
            let expected_out = (beat_src_samples / speed + lat_out_samples).round() as usize;
            let lo = expected_out.saturating_sub(half_search);
            let hi = (expected_out + half_search).min(drums_l.len());

            let drum_onset = lo + find_transient_onset_index(&drums_l[lo..hi], sr);
            let metro_onset = lo + find_transient_onset_index(&metro_l[lo..hi], sr);
            let diff_ms = ((drum_onset as f64 - metro_onset as f64).abs() / sr_f) * 1000.0;
            assert!(
                diff_ms < 15.0,
                "speed={speed}x beat {beat_idx}: metronome misaligned from stretched drums by {diff_ms:.2} ms (drum={drum_onset}, metro={metro_onset})"
            );
        }
    }
}

#[test]
fn offline_render_and_file_export_round_trip_honors_mix_pitch_speed_and_loop_slice() {
    let dir = unique_temp_dir("offline-export");
    fs::create_dir_all(&dir).unwrap();

    let sr = 44_100u32;
    let sr_f = f64::from(sr);
    let stems = [
        sine_stereo(sr, 2.0, 440.0, 0.25, 0.25), // Drums: 440 Hz
        sine_stereo(sr, 2.0, 220.0, 0.25, 0.25), // Bass: 220 Hz
        sine_stereo(sr, 2.0, 330.0, 0.25, 0.25), // Other: 330 Hz
        sine_stereo(sr, 2.0, 660.0, 0.25, 0.25), // Vocals: 660 Hz
    ];
    let track = SeparatedTrack::from_stems(50, "export-test".into(), stems, 32).unwrap();

    // 1) Exact 1.0x / 0st mix with Bass muted and master_gain=0.5 -> decode WAV32 and compare sample-by-sample
    let mut cfg_exact = ExportMixConfig {
        master_gain: 0.5,
        ..ExportMixConfig::default()
    };
    cfg_exact.stems[StemKind::Bass.index()].mute = true;

    let mix_exact = render_offline_mix(&track, &cfg_exact).unwrap();
    assert_eq!(mix_exact.frames(), track.frames());

    let wav_path = dir.join("mix_exact.wav");
    export_mix_to_file(&track, &cfg_exact, &wav_path, ExportFormat::Wav32Float).unwrap();
    let decoded = SymphoniaDecoder::new().decode_file(&wav_path).unwrap();
    assert_eq!(decoded.frames(), mix_exact.frames());
    let max_err = decoded
        .left()
        .iter()
        .zip(mix_exact.left())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1e-6, "exact WAV32 export mismatch: {max_err}");

    let m_220 = goertzel_magnitude(&decoded.left()[4_096..20_480], sr_f, 220.0);
    let m_330 = goertzel_magnitude(&decoded.left()[4_096..20_480], sr_f, 330.0);
    assert!(
        m_220 < 1e-5 && m_330 > 0.025,
        "muted Bass leaked or unmuted Other missing: m_220={m_220:.6}, m_330={m_330:.5}"
    );

    // 2) Stretched + pitched loop slice export (0.5s..1.5s @ 0.80x speed, -2 st, drums locked) to FLAC16
    let cfg_stretched = ExportMixConfig {
        speed: 0.80,
        pitch_semitones: -2.0,
        transpose_drums: false,
        vocal_formant_preserve: true,
        loop_region: Some(LoopRegion {
            enabled: true,
            start_frame: 22_050,
            end_frame: 66_150,
        }),
        ..ExportMixConfig::default()
    };
    let flac_path = dir.join("mix_stretched.flac");
    export_mix_to_file(&track, &cfg_stretched, &flac_path, ExportFormat::Flac16).unwrap();
    let dec_flac = SymphoniaDecoder::new().decode_file(&flac_path).unwrap();
    let expected_frames = ((44_100.0_f64) / 0.80).round() as usize;
    assert_eq!(dec_flac.frames(), expected_frames);

    let win = &dec_flac.left()[16_000..32_384];
    let drums_mag = goertzel_magnitude(win, sr_f, 440.0);
    let shifted_other_hz = 330.0 * 2.0_f64.powf(-2.0 / 12.0);
    let shifted_other_mag = goertzel_magnitude(win, sr_f, shifted_other_hz);
    assert!(
        drums_mag > 0.04 && shifted_other_mag > 0.04,
        "offline stretched mix missing locked drums ({drums_mag:.4}) or shifted other ({shifted_other_mag:.4})"
    );

    // 3) Single-stem export (Vocals only, 660 Hz) to WAV24
    let stem_path = dir.join("vocals_only.wav");
    export_single_stem_to_file(
        &track,
        StemKind::Vocals,
        &ExportMixConfig::default(),
        &stem_path,
        ExportFormat::Wav24Pcm,
    )
    .unwrap();
    let dec_vocals = SymphoniaDecoder::new().decode_file(&stem_path).unwrap();
    let mv = goertzel_magnitude(&dec_vocals.left()[4_096..20_480], sr_f, 660.0);
    let md = goertzel_magnitude(&dec_vocals.left()[4_096..20_480], sr_f, 440.0);
    assert!(
        mv > 0.055 && md < 1e-5,
        "single-stem Vocals export failed isolation: vocals={mv:.4}, drums={md:.6}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn offline_stretched_export_preserves_strong_audio_and_pitch_in_final_100ms() {
    let sr = 44_100u32;
    let sr_f = f64::from(sr);
    let silence = StereoBuffer::silence(sr, (sr as usize) * 2).unwrap();
    let other = sine_stereo(sr, 2.0, 330.0, 0.50, 0.50);
    let track = SeparatedTrack::from_stems(
        51,
        "tail-check".into(),
        [silence.clone(), silence.clone(), other, silence],
        32,
    )
    .unwrap();

    let cfg = ExportMixConfig {
        speed: 0.80,
        pitch_semitones: -2.0,
        ..ExportMixConfig::default()
    };
    let rendered = render_offline_mix(&track, &cfg).unwrap();
    let tail_len = (0.100 * sr_f).round() as usize; // final 100 ms (4_410 samples)
    assert!(rendered.frames() > tail_len * 2);

    let final_100ms_l = &rendered.left()[rendered.frames() - tail_len..];
    let final_100ms_r = &rendered.right()[rendered.frames() - tail_len..];
    let tail_rms_l = rms(final_100ms_l);
    let tail_rms_r = rms(final_100ms_r);
    assert!(
        tail_rms_l > 0.15 && tail_rms_r > 0.15,
        "final 100 ms of stretched export was attenuated/wiped to silence: rms_l={tail_rms_l:.4}, rms_r={tail_rms_r:.4}"
    );

    let expected_hz = 330.0 * 2.0_f64.powf(-2.0 / 12.0);
    let (meas_hz, peak_mag) = estimate_dominant_frequency_hz(final_100ms_l, sr_f, 220.0, 400.0);
    let err_cents = cents_error(meas_hz, expected_hz);
    assert!(
        err_cents < 15.0 && peak_mag > 0.05,
        "final 100 ms pitch check failed: expected {expected_hz:.2} Hz, got {meas_hz:.2} Hz ({err_cents:.1} cents, mag={peak_mag:.4})"
    );
}

#[test]
fn offline_short_80ms_pitch_shifted_clip_export_is_non_silent() {
    let sr = 44_100u32;
    let sr_f = f64::from(sr);
    let short_dur = 0.080_f64; // ~80 ms (3_528 frames — shorter than STFT lead_skip!)
    let other = sine_stereo(sr, short_dur, 440.0, 0.55, 0.55);
    let silence = StereoBuffer::silence(sr, other.frames()).unwrap();
    let track = SeparatedTrack::from_stems(
        52,
        "short-80ms".into(),
        [silence.clone(), silence.clone(), other, silence],
        16,
    )
    .unwrap();

    let cfg = ExportMixConfig {
        speed: 1.0,
        pitch_semitones: 3.0,
        ..ExportMixConfig::default()
    };
    let rendered = render_offline_mix(&track, &cfg).unwrap();
    assert_eq!(rendered.frames(), track.frames());

    let clip_rms_l = rms(rendered.left());
    let clip_rms_r = rms(rendered.right());
    assert!(
        clip_rms_l > 0.15 && clip_rms_r > 0.15,
        "short 80 ms pitch-shifted clip was wiped to silence: rms_l={clip_rms_l:.4}, rms_r={clip_rms_r:.4}"
    );

    let expected_hz = 440.0 * 2.0_f64.powf(3.0 / 12.0); // ~523.25 Hz
    let (meas_hz, peak_mag) = estimate_dominant_frequency_hz(rendered.left(), sr_f, 380.0, 620.0);
    let err_cents = cents_error(meas_hz, expected_hz);
    assert!(
        err_cents < 25.0 && peak_mag > 0.04,
        "short 80 ms clip pitch failed: expected {expected_hz:.2} Hz, got {meas_hz:.2} Hz ({err_cents:.1} cents, mag={peak_mag:.4})"
    );
}

#[test]
fn symphonia_decoder_duplicates_mono_wav_into_identical_stereo_channels() {
    let dir = unique_temp_dir("mono-wav");
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("mono.wav");

    let sr = 44_100u32;
    let frames = 4_096usize;
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(&path, spec).unwrap();
    let mut expected = Vec::with_capacity(frames);
    for i in 0..frames {
        let s = ((TAU * 440.0 * i as f64 / f64::from(sr)).sin() * 0.6) as f32;
        expected.push(s);
        writer.write_sample(s).unwrap();
    }
    writer.finalize().unwrap();

    let decoded = SymphoniaDecoder::new().decode_file(&path).unwrap();
    assert_eq!(decoded.sample_rate(), sr);
    assert_eq!(decoded.frames(), frames);
    assert_eq!(decoded.left(), decoded.right());
    let max_err = decoded
        .left()
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(max_err < 1e-6, "mono decode fidelity mismatch: {max_err}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn io_resample_and_offline_export_reject_invalid_inputs_and_handle_short_flac() {
    let dir = unique_temp_dir("edge-cases");
    fs::create_dir_all(&dir).unwrap();
    let decoder = SymphoniaDecoder::new();
    let encoder = StemForgeEncoder::new();

    // 1) Corrupt garbage file returns CoreError::Decode; nonexistent file returns CoreError::Io
    let corrupt_path = dir.join("corrupt.wav");
    fs::write(&corrupt_path, b"NOT_A_VALID_AUDIO_STREAM_0123456789").unwrap();
    assert!(matches!(
        decoder.decode_file(&corrupt_path),
        Err(CoreError::Decode(_))
    ));
    assert!(matches!(
        decoder.decode_file(&dir.join("does_not_exist.wav")),
        Err(CoreError::Io(_))
    ));

    // 2) Short < 4096-frame FLAC round-trip exercises RFC 9639 single-short-frame fix
    let short_buf = sine_stereo(44_100, 1_000.0 / 44_100.0, 440.0, 0.7, 0.4);
    assert_eq!(short_buf.frames(), 1_000);
    let short_flac = dir.join("short.flac");
    encoder
        .encode_file(&short_flac, &short_buf, ExportFormat::Flac16)
        .unwrap();
    let decoded_short = decoder.decode_file(&short_flac).unwrap();
    assert_eq!(decoded_short.frames(), 1_000);
    assert_eq!(decoded_short.sample_rate(), 44_100);
    let short_err = decoded_short
        .left()
        .iter()
        .zip(short_buf.left())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(short_err < 1e-4, "short FLAC round-trip error: {short_err}");

    // 3) Empty buffer cannot be encoded to FLAC
    let empty_buf = StereoBuffer::silence(44_100, 0).unwrap();
    assert!(matches!(
        encoder.encode_file(&dir.join("empty.flac"), &empty_buf, ExportFormat::Flac16),
        Err(CoreError::Encode(_))
    ));

    // 4) `resample_stereo` edge cases: target_sr == 0, same-rate identity, empty buffer
    assert!(matches!(
        resample_stereo(&short_buf, 0),
        Err(CoreError::InvalidAudio(_))
    ));
    let same = resample_stereo(&short_buf, 44_100).unwrap();
    assert_eq!(same, short_buf);
    let empty_resampled = resample_stereo(&empty_buf, 48_000).unwrap();
    assert_eq!(empty_resampled.sample_rate(), 48_000);
    assert!(empty_resampled.is_empty());

    // 5) `render_offline_mix` rejects non-finite / non-positive parameters
    let track = SeparatedTrack::from_stems(
        60,
        "invalid".into(),
        [
            short_buf.clone(),
            short_buf.clone(),
            short_buf.clone(),
            short_buf,
        ],
        16,
    )
    .unwrap();
    for bad_speed in [0.0_f64, -0.5, f64::NAN, f64::INFINITY] {
        let cfg = ExportMixConfig {
            speed: bad_speed,
            ..ExportMixConfig::default()
        };
        assert!(matches!(
            render_offline_mix(&track, &cfg),
            Err(CoreError::InvalidAudio(_))
        ));
    }
    for bad_pitch in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let cfg = ExportMixConfig {
            pitch_semitones: bad_pitch,
            ..ExportMixConfig::default()
        };
        assert!(matches!(
            render_offline_mix(&track, &cfg),
            Err(CoreError::InvalidAudio(_))
        ));
    }
    for bad_gain in [f32::NAN, f32::INFINITY] {
        let cfg = ExportMixConfig {
            master_gain: bad_gain,
            ..ExportMixConfig::default()
        };
        assert!(matches!(
            render_offline_mix(&track, &cfg),
            Err(CoreError::InvalidAudio(_))
        ));
    }

    let _ = fs::remove_dir_all(&dir);
}
