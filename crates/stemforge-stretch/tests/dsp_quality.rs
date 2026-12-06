//! Deterministic synthetic DSP verification tests for `stemforge-stretch`.
//!
//! Tests verify non-tautological physical properties:
//! - Pitch-shift frequency accuracy AND >20 dB suppression of residual unshifted energy on both L/R
//! - Genuine time-stretch duration ratio measured from time-localized acoustic burst centroids
//! - Vocal formant spectral-envelope preservation (`set_formant_base_hz` + `compensate_pitch`)
//! - 4-stem alignment against exact nominal latency + planar/interleaved parity

use stemforge_stretch::Stretcher;

/// Windowed Goertzel DFT magnitude at a single frequency (Hz).
fn goertzel_magnitude(samples: &[f32], sample_rate: f64, freq_hz: f64) -> f64 {
    let n = samples.len();
    assert!(n >= 1024, "analysis window too short");
    let omega = std::f64::consts::TAU * freq_hz / sample_rate;
    let coeff = 2.0 * omega.cos();
    let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
    for (i, &x) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos());
        let s0 = f64::from(x) * w + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt() / (n as f64)
}

/// Estimate dominant frequency in Hz via two-stage coarse (1 Hz) + fine (0.05 Hz) Goertzel scan.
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

fn render_stream_stretched(
    in_l: &[f32],
    in_r: &[f32],
    sr: f32,
    speed: f64,
    semitones: f32,
    split_computation: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut stretcher = Stretcher::preset_default(2, sr, split_computation, Some(42)).unwrap();
    stretcher.set_transpose_semitones(semitones, 8000.0 / sr);

    let block_out = 512usize;
    let total_out = ((in_l.len() as f64) / speed).round() as usize;
    let mut out_l = Vec::with_capacity(total_out + block_out);
    let mut out_r = Vec::with_capacity(total_out + block_out);

    let mut src_pos_f = 0.0_f64;
    let mut src_pos_i = 0usize;
    let mut buf_l = vec![0.0_f32; block_out];
    let mut buf_r = vec![0.0_f32; block_out];

    while out_l.len() < total_out {
        let chunk_out = block_out.min(total_out - out_l.len());
        src_pos_f += (chunk_out as f64) * speed;
        let target_i = (src_pos_f.round() as usize).min(in_l.len());
        let chunk_in = target_i.saturating_sub(src_pos_i);

        stretcher
            .process_stereo_planar(
                &in_l[src_pos_i..src_pos_i + chunk_in],
                &in_r[src_pos_i..src_pos_i + chunk_in],
                &mut buf_l[..chunk_out],
                &mut buf_r[..chunk_out],
            )
            .unwrap();
        out_l.extend_from_slice(&buf_l[..chunk_out]);
        out_r.extend_from_slice(&buf_r[..chunk_out]);
        src_pos_i += chunk_in;
    }

    (out_l, out_r)
}

fn energy_centroid(samples: &[f32]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (i, &v) in samples.iter().enumerate() {
        let e = f64::from(v) * f64::from(v);
        num += (i as f64) * e;
        den += e;
    }
    assert!(den > 0.1, "signal window has negligible energy ({den})");
    num / den
}

#[test]
fn pitch_shift_hits_target_frequency_and_suppresses_original_on_both_stereo_channels() {
    let sr = 44_100.0_f64;
    let base_hz = 440.0_f64;
    let frames = 88_200usize; // 2.0 s
    let in_l: Vec<f32> = (0..frames)
        .map(|i| (std::f64::consts::TAU * base_hz * i as f64 / sr).sin() as f32 * 0.6)
        .collect();
    // Distinct right-channel gain to confirm stereo channel independence
    let in_r: Vec<f32> = in_l.iter().map(|&v| v * 0.5).collect();

    for semitones in [-6.0_f32, -3.0, 0.0, 4.0, 6.0] {
        let (out_l, out_r) = render_stream_stretched(&in_l, &in_r, sr as f32, 1.0, semitones, true);
        let expected_hz = base_hz * 2.0_f64.powf(f64::from(semitones) / 12.0);
        let win_l = &out_l[22_050..38_434];
        let win_r = &out_r[22_050..38_434];

        for (ch_name, win, min_peak) in [("L", win_l, 0.10), ("R", win_r, 0.05)] {
            // Wide band [250..700 Hz] ensures we aren't cherry-picking a tiny band around expected_hz
            let (measured, peak_mag) = estimate_dominant_frequency_hz(win, sr, 250.0, 700.0);
            let err = cents_error(measured, expected_hz);
            assert!(
                err < 8.0,
                "ch={ch_name} pitch {semitones:+} st: expected {expected_hz:.2} Hz, got {measured:.2} Hz ({err:.2} cents)"
            );
            assert!(
                peak_mag > min_peak,
                "ch={ch_name} pitch {semitones:+} st: target peak too weak ({peak_mag:.4})"
            );
            if semitones.abs() >= 1.0 {
                let residual_orig = goertzel_magnitude(win, sr, base_hz);
                assert!(
                    peak_mag > residual_orig * 15.0,
                    "ch={ch_name} pitch {semitones:+} st: residual unshifted tone too strong (target={peak_mag:.4}, orig={residual_orig:.4})"
                );
            }
        }
        // Stereo L/R gain ratio (~2.0) preserved
        let rms_l: f64 =
            (win_l.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / win_l.len() as f64).sqrt();
        let rms_r: f64 =
            (win_r.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / win_r.len() as f64).sqrt();
        let ratio = rms_l / rms_r.max(1e-9);
        assert!(
            (ratio - 2.0).abs() < 0.15,
            "pitch {semitones:+} st: L/R stereo gain ratio drifted to {ratio:.3}"
        );
    }
}

#[test]
fn time_stretch_scales_localized_event_spacing_and_simultaneously_shifts_pitch() {
    let sr = 44_100.0_f64;
    let base_hz = 330.0_f64;
    let frames = 132_300usize; // 3.0 s
    let burst_len = 8_820usize; // 200 ms tonal burst
    let b1_start = 22_050usize; // 0.50 s
    let b2_start = 66_150usize; // 1.50 s -> exact spacing = 1.00 s (44_100 samples)

    let mut sig = vec![0.0_f32; frames];
    for &start in &[b1_start, b2_start] {
        for i in 0..burst_len {
            let env = (std::f64::consts::PI * i as f64 / burst_len as f64).sin();
            sig[start + i] =
                (env * (std::f64::consts::TAU * base_hz * i as f64 / sr).sin() * 0.7) as f32;
        }
    }

    for (speed, semitones) in [(0.50, 0.0), (0.75, -2.0), (1.25, 3.0), (1.50, 0.0)] {
        let (out_l, _) = render_stream_stretched(&sig, &sig, sr as f32, speed, semitones, true);
        let stretcher = Stretcher::preset_default(2, sr as f32, true, Some(42)).unwrap();
        let latency = stretcher.input_latency() as f64 / speed + stretcher.output_latency() as f64;

        let expected_c1 = (b1_start as f64 + burst_len as f64 / 2.0) / speed + latency;
        let expected_c2 = (b2_start as f64 + burst_len as f64 / 2.0) / speed + latency;
        let split = ((expected_c1 + expected_c2) * 0.5).round() as usize;
        assert!(split < out_l.len());

        // Measure actual time spacing between burst 1 and burst 2 in stretched output
        let c1 = energy_centroid(&out_l[..split]);
        let c2 = split as f64 + energy_centroid(&out_l[split..]);
        let measured_spacing_sec = (c2 - c1) / sr;
        let expected_spacing_sec = 1.0 / speed;
        let timing_err_ms = (measured_spacing_sec - expected_spacing_sec).abs() * 1000.0;
        assert!(
            timing_err_ms < 25.0,
            "speed={speed}x pitch={semitones:+}st: burst spacing expected {expected_spacing_sec:.3}s, got {measured_spacing_sec:.3}s ({timing_err_ms:.1} ms err)"
        );

        // Also check pitch inside burst 2 window
        let win_half = 4_096usize;
        let center = c2.round() as usize;
        if center > win_half && center + win_half < out_l.len() {
            let expected_hz = base_hz * 2.0_f64.powf(f64::from(semitones) / 12.0);
            let (measured_hz, _) = estimate_dominant_frequency_hz(
                &out_l[center - win_half..center + win_half],
                sr,
                200.0,
                550.0,
            );
            let err = cents_error(measured_hz, expected_hz);
            assert!(
                err < 12.0,
                "speed={speed}x pitch={semitones:+}st: expected {expected_hz:.2} Hz, got {measured_hz:.2} Hz ({err:.2} cents)"
            );
        }
    }
}

#[test]
fn vocal_formant_compensation_preserves_spectral_envelope_when_pitch_shifting() {
    // Regression guard for CRITICAL-1: verifies set_formant_base_hz uses normalized freq (hz/sr)
    // and actively preserves a 1000 Hz vocal formant when shifting F0=200 Hz up +6 semitones.
    let sr = 44_100.0_f64;
    let f0 = 200.0_f64;
    let formant_center = 1000.0_f64;
    let formant_bw = 180.0_f64;
    let frames = 88_200usize; // 2.0 s

    // Harmonic vowel source shaped by a Gaussian formant around 1000 Hz
    let mut vowel = vec![0.0_f32; frames];
    for h in 1..=16 {
        let freq = f0 * f64::from(h);
        let dist = (freq - formant_center) / formant_bw;
        let amp = 0.04 + 0.45 * (-0.5 * dist * dist).exp();
        for (i, sample) in vowel.iter_mut().enumerate() {
            *sample += (amp * (std::f64::consts::TAU * freq * i as f64 / sr).sin()) as f32;
        }
    }
    let peak = vowel.iter().fold(0.0_f32, |m, &v| m.max(v.abs())).max(1e-6);
    for v in &mut vowel {
        *v = (*v / peak) * 0.7;
    }

    let run_shift = |preserve_formants: bool| -> Vec<f32> {
        let mut s = Stretcher::preset_default(2, sr as f32, true, Some(77)).unwrap();
        s.set_transpose_semitones(6.0, 8000.0 / sr as f32);
        if preserve_formants {
            s.set_formant_semitones(0.0, true);
            s.set_formant_base_hz(f0 as f32, sr as f32);
        }
        let mut out_l = vec![0.0_f32; frames];
        let mut out_r = vec![0.0_f32; frames];
        for pos in (0..frames).step_by(512) {
            let len = 512.min(frames - pos);
            s.process_stereo_planar(
                &vowel[pos..pos + len],
                &vowel[pos..pos + len],
                &mut out_l[pos..pos + len],
                &mut out_r[pos..pos + len],
            )
            .unwrap();
        }
        out_l
    };

    let uncomp = run_shift(false);
    let comp = run_shift(true);
    let win_uncomp = &uncomp[24_000..40_384];
    let win_comp = &comp[24_000..40_384];

    // Shifted F0 = 200 * sqrt(2) ~= 282.84 Hz; measure harmonic energy weighted centroid over h=1..14
    let f0_shifted = f0 * 2.0_f64.powf(0.5);
    let harmonic_centroid = |win: &[f32]| -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for h in 1..=14 {
            let freq = f0_shifted * f64::from(h);
            let e = goertzel_magnitude(win, sr, freq).powi(2);
            num += freq * e;
            den += e;
        }
        assert!(den > 1e-8);
        num / den
    };

    let c_uncomp = harmonic_centroid(win_uncomp);
    let c_comp = harmonic_centroid(win_comp);
    // Uncompensated shifts the 1000 Hz formant up near ~1414 Hz; compensated anchors much closer to 1000 Hz!
    assert!(
        c_uncomp > 1250.0,
        "expected uncompensated centroid to shift above 1250 Hz, got {c_uncomp:.1} Hz"
    );
    assert!(
        c_comp + 180.0 < c_uncomp,
        "formant compensation failed to anchor spectral envelope: comp={c_comp:.1} Hz vs uncomp={c_uncomp:.1} Hz"
    );
}

#[test]
fn four_independent_stems_align_to_nominal_latency_and_interleaved_matches_planar() {
    let sr = 44_100.0_f32;
    let mut drums = Stretcher::preset_default(2, sr, true, Some(10)).unwrap();
    let mut bass = Stretcher::preset_default(2, sr, true, Some(11)).unwrap();
    let mut other = Stretcher::preset_default(2, sr, true, Some(12)).unwrap();
    let mut vocals = Stretcher::preset_default(2, sr, true, Some(13)).unwrap();

    drums.set_transpose_semitones(0.0, 0.0);
    bass.set_transpose_semitones(-4.0, 8000.0 / sr);
    other.set_transpose_semitones(-4.0, 8000.0 / sr);
    vocals.set_transpose_semitones(-4.0, 8000.0 / sr);
    vocals.set_formant_semitones(0.0, true);
    vocals.set_formant_base_hz(250.0, sr);

    let in_lat = drums.input_latency();
    let out_lat = drums.output_latency();
    assert!(in_lat > 0 && out_lat > 0);
    for s in [&bass, &other, &vocals] {
        assert_eq!(s.input_latency(), in_lat);
        assert_eq!(s.output_latency(), out_lat);
    }

    let total = 44_100usize;
    let burst_start = 15_000usize;
    let burst_len = 2_205usize;
    let mut burst = vec![0.0_f32; total];
    for i in 0..burst_len {
        let env = (std::f32::consts::PI * i as f32 / burst_len as f32).sin();
        burst[burst_start + i] = env * (std::f32::consts::TAU * 440.0 * i as f32 / sr).sin() * 0.8;
    }

    let run_burst = |s: &mut Stretcher| -> (usize, Vec<f32>) {
        let mut out_l = vec![0.0_f32; total];
        let mut out_r = vec![0.0_f32; total];
        for pos in (0..total).step_by(512) {
            let len = 512.min(total - pos);
            s.process_stereo_planar(
                &burst[pos..pos + len],
                &burst[pos..pos + len],
                &mut out_l[pos..pos + len],
                &mut out_r[pos..pos + len],
            )
            .unwrap();
        }
        let c = energy_centroid(&out_l).round() as usize;
        (c, out_l)
    };

    let expected_centroid = burst_start + burst_len / 2 + in_lat + out_lat;
    let (c_drums, planar_drums_l) = run_burst(&mut drums);
    let (c_bass, _) = run_burst(&mut bass);
    let (c_other, _) = run_burst(&mut other);
    let (c_vocals, _) = run_burst(&mut vocals);

    for (name, c) in [
        ("drums", c_drums),
        ("bass", c_bass),
        ("other", c_other),
        ("vocals", c_vocals),
    ] {
        let err = c.abs_diff(expected_centroid);
        assert!(
            err < 256,
            "{name} centroid={c} deviated from nominal latency target {expected_centroid} by {err} samples"
        );
    }

    // Verify interleaved processing matches planar bit-identically for the same seed
    let mut drums_interleaved = Stretcher::preset_default(2, sr, true, Some(10)).unwrap();
    drums_interleaved.set_transpose_semitones(0.0, 0.0);
    let mut in_lr = vec![0.0_f32; total * 2];
    for i in 0..total {
        in_lr[i * 2] = burst[i];
        in_lr[i * 2 + 1] = burst[i];
    }
    let mut out_lr = vec![0.0_f32; total * 2];
    for pos in (0..total).step_by(512) {
        let len = 512.min(total - pos);
        drums_interleaved
            .process_interleaved(
                &in_lr[pos * 2..(pos + len) * 2],
                &mut out_lr[pos * 2..(pos + len) * 2],
            )
            .unwrap();
    }
    let max_diff = (0..total)
        .map(|i| (out_lr[i * 2] - planar_drums_l[i]).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "interleaved vs planar parity mismatch: max_diff={max_diff}"
    );
}
