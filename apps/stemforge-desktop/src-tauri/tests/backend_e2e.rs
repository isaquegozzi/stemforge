//! End-to-end headless backend integration tests for `stemforge-desktop`.
//!
//! Exercises the real `SymphoniaDecoder`, real `resample_stereo`/`resample_stems`,
//! real `StemAwareChordAnalyzer`, real `ChordSheet` overrides, real lock-free
//! `MixerProcessor`/`MixerHandle`, 64-byte binary telemetry encoding, retired-resource
//! draining off the RT thread, cooperative cancellation, and real `Flac16` / `Wav24Pcm`
//! offline export round-trips — zero external audio files or binary `.onnx` weights.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use stemforge_core::synth::{SynthChordSegment, chord_progression_stems};
use stemforge_core::{
    AudioDecoder, AudioEncoder, AudioTelemetry, ChordEvent, ChordQuality, CoreError, ExportFormat,
    PitchClass, SeparationProgress, SeparationStage, StemKind, StemSeparator, StereoBuffer,
};
use stemforge_desktop_lib::state::{
    AppBackend, ExportRequestDto, ExportTargetDto, PipelineProgressEvent,
};
use stemforge_desktop_lib::telemetry::{
    TELEMETRY_PACKET_BYTES, decode_telemetry_packet, encode_telemetry_packet,
};
use stemforge_dsp::{StemForgeEncoder, SymphoniaDecoder, resample_stereo};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempTestDir {
    path: PathBuf,
}

impl TempTestDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "stemforge-desktop-{prefix}-{}-{nanos}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp test directory");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempTestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct MockStemSeparator {
    stems_44k: [StereoBuffer; 4],
    total_chunks: usize,
    cancel_on_chunk: Option<(usize, Box<dyn Fn() + Send>)>,
}

impl MockStemSeparator {
    fn new(stems_44k: [StereoBuffer; 4], total_chunks: usize) -> Self {
        Self {
            stems_44k,
            total_chunks: total_chunks.max(1),
            cancel_on_chunk: None,
        }
    }

    fn with_cancel_hook(
        stems_44k: [StereoBuffer; 4],
        total_chunks: usize,
        trigger_chunk: usize,
        hook: impl Fn() + Send + 'static,
    ) -> Self {
        Self {
            stems_44k,
            total_chunks: total_chunks.max(1),
            cancel_on_chunk: Some((trigger_chunk, Box::new(hook))),
        }
    }
}

impl StemSeparator for MockStemSeparator {
    fn separate(
        &mut self,
        input_44k: &StereoBuffer,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(SeparationProgress),
    ) -> Result<[StereoBuffer; 4], CoreError> {
        assert_eq!(
            input_44k.sample_rate(),
            44_100,
            "pipeline must resample input to 44.1 kHz before separation"
        );

        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::Cancelled);
        }

        on_progress(SeparationProgress {
            completed_chunks: 0,
            total_chunks: self.total_chunks,
            stage: SeparationStage::LoadingSession,
        });

        for chunk in 1..=self.total_chunks {
            if let Some((trigger, hook)) = &self.cancel_on_chunk
                && *trigger == chunk
            {
                hook();
            }
            if cancel.load(Ordering::Relaxed) {
                return Err(CoreError::Cancelled);
            }
            on_progress(SeparationProgress {
                completed_chunks: chunk,
                total_chunks: self.total_chunks,
                stage: SeparationStage::InferringChunks,
            });
        }

        on_progress(SeparationProgress {
            completed_chunks: self.total_chunks,
            total_chunks: self.total_chunks,
            stage: SeparationStage::Finalizing,
        });

        Ok(self.stems_44k.clone())
    }
}

fn mix_stems_to_stereo(stems: &[StereoBuffer; 4]) -> StereoBuffer {
    let sr = stems[0].sample_rate();
    let frames = stems[0].frames();
    let mut left = vec![0.0_f32; frames];
    let mut right = vec![0.0_f32; frames];
    for stem in stems {
        for i in 0..frames {
            left[i] += stem.left()[i] * 0.45;
            right[i] += stem.right()[i] * 0.45;
        }
    }
    for i in 0..frames {
        left[i] = left[i].clamp(-0.98, 0.98);
        right[i] = right[i].clamp(-0.98, 0.98);
    }
    StereoBuffer::new(sr, left, right).expect("valid mixed stereo buffer")
}

fn chord_at(chords: &[ChordEvent], time_sec: f64) -> &ChordEvent {
    chords
        .iter()
        .find(|c| time_sec >= c.start_sec && time_sec < c.end_sec)
        .unwrap_or_else(|| panic!("no chord event found at {time_sec:.3}s in {chords:#?}"))
}

fn build_slash_progression_stems() -> [StereoBuffer; 4] {
    // 120 BPM (0.5 s/beat), 4 beats (2.0 s) per chord: C -> C/E -> G/B -> Am (8.0 s total)
    let segments = [
        SynthChordSegment {
            beats: 4,
            chord_pcs: vec![PitchClass::C, PitchClass::E, PitchClass::G],
            bass_pc: PitchClass::C,
        },
        SynthChordSegment {
            beats: 4,
            chord_pcs: vec![PitchClass::C, PitchClass::E, PitchClass::G],
            bass_pc: PitchClass::E,
        },
        SynthChordSegment {
            beats: 4,
            chord_pcs: vec![PitchClass::G, PitchClass::B, PitchClass::D],
            bass_pc: PitchClass::B,
        },
        SynthChordSegment {
            beats: 4,
            chord_pcs: vec![PitchClass::A, PitchClass::C, PitchClass::E],
            bass_pc: PitchClass::A,
        },
    ];
    chord_progression_stems(44_100, 120.0, &segments)
}

#[test]
fn telemetry_packet_binary_layout_and_round_trip() {
    let original = AudioTelemetry {
        track_id: 0x1122_3344_5566_7788,
        playhead_frame: 987_654,
        is_playing: true,
        stem_peaks: [[0.125, 0.25], [0.375, 0.5], [0.625, 0.75], [0.875, 0.95]],
        master_peaks: [0.8125, 0.9375],
        underrun_count: 19,
    };

    let packet = encode_telemetry_packet(&original);
    assert_eq!(packet.len(), TELEMETRY_PACKET_BYTES);
    assert_eq!(TELEMETRY_PACKET_BYTES, 64);

    // Exact little-endian byte offsets matching TypeScript DataView contract
    assert_eq!(&packet[0..8], &original.track_id.to_le_bytes());
    assert_eq!(
        &packet[8..16],
        &(original.playhead_frame as u64).to_le_bytes()
    );
    assert_eq!(&packet[16..20], &1_u32.to_le_bytes());
    assert_eq!(&packet[20..24], &19_u32.to_le_bytes());
    assert_eq!(&packet[24..28], &0.125_f32.to_le_bytes());
    assert_eq!(&packet[28..32], &0.25_f32.to_le_bytes());
    assert_eq!(&packet[32..36], &0.375_f32.to_le_bytes());
    assert_eq!(&packet[36..40], &0.5_f32.to_le_bytes());
    assert_eq!(&packet[40..44], &0.625_f32.to_le_bytes());
    assert_eq!(&packet[44..48], &0.75_f32.to_le_bytes());
    assert_eq!(&packet[48..52], &0.875_f32.to_le_bytes());
    assert_eq!(&packet[52..56], &0.95_f32.to_le_bytes());
    assert_eq!(&packet[56..60], &0.8125_f32.to_le_bytes());
    assert_eq!(&packet[60..64], &0.9375_f32.to_le_bytes());

    let round_tripped = decode_telemetry_packet(&packet);
    assert_eq!(round_tripped, original);

    // Verify paused flag clears bit 0 and underrun_count saturates at u32::MAX
    let paused_overflow = AudioTelemetry {
        is_playing: false,
        underrun_count: u64::from(u32::MAX) + 123,
        ..original
    };
    let paused_bytes = encode_telemetry_packet(&paused_overflow);
    assert_eq!(
        u32::from_le_bytes(paused_bytes[16..20].try_into().unwrap()),
        0
    );
    assert_eq!(
        u32::from_le_bytes(paused_bytes[20..24].try_into().unwrap()),
        u32::MAX
    );
    let paused_decoded = decode_telemetry_packet(&paused_bytes);
    assert!(!paused_decoded.is_playing);
    assert_eq!(paused_decoded.underrun_count, u64::from(u32::MAX));
}

#[test]
fn full_end_to_end_pipeline_playback_overrides_and_export() {
    let tmp = TempTestDir::new("e2e");
    let stems_44k = build_slash_progression_stems();
    let mix_44k = mix_stems_to_stereo(&stems_44k);
    // Resample synthetic input to 48 kHz so the pipeline exercises BOTH
    // 48 -> 44.1 kHz input resampling AND 44.1 -> 48 kHz playback stem resampling.
    let mix_48k = resample_stereo(&mix_44k, 48_000).expect("resample synthetic mix to 48 kHz");

    let input_wav = tmp.path().join("slash_progression_120bpm.wav");
    StemForgeEncoder::new()
        .encode_file(&input_wav, &mix_48k, ExportFormat::Wav32Float)
        .expect("encode input synthetic WAV");

    let (backend, mut processor) =
        AppBackend::new_headless(48_000).expect("construct headless AppBackend");
    assert!(!backend.is_audio_ready());
    assert_eq!(backend.device_sample_rate(), 48_000);

    let status = backend.get_model_status().expect("query model status");
    assert_eq!(status.device_sample_rate, 48_000);
    assert!(!status.audio_ready);
    assert!(status.expected_bytes > 0);
    assert!(!status.license_notice.is_empty());

    // 1. Run full load -> decode -> resample -> mock separate -> real chord analyzer -> mixer load
    let mut separator = MockStemSeparator::new(stems_44k.clone(), 3);
    let mut progress_events: Vec<PipelineProgressEvent> = Vec::new();
    let dto = backend
        .load_and_separate_with_separator(&input_wav, &mut separator, &mut |ev| {
            progress_events.push(ev);
        })
        .expect("load and separate synthetic track");

    // Verify stage progression
    let stages: Vec<&str> = progress_events.iter().map(|e| e.stage.as_str()).collect();
    for expected_stage in [
        "decoding",
        "resampling",
        "loadingModel",
        "separating",
        "analyzingChords",
        "preparingPlayback",
        "done",
    ] {
        assert!(
            stages.contains(&expected_stage),
            "missing expected pipeline stage '{expected_stage}' in {stages:?}"
        );
    }

    // Verify TrackLoadedDto invariants + 4 non-empty waveform envelopes
    assert_eq!(dto.id, 1);
    assert_eq!(dto.title, "slash_progression_120bpm");
    assert_eq!(dto.sample_rate, 48_000);
    assert!(
        dto.frames > 350_000,
        "expected ~8s @ 48 kHz, got {}",
        dto.frames
    );
    assert!((dto.duration_secs - 8.0).abs() < 0.1);
    for (idx, peaks) in dto.peaks.iter().enumerate() {
        assert!(
            peaks.frames_per_bucket > 0,
            "stem {idx} frames_per_bucket == 0"
        );
        assert!(!peaks.min.is_empty(), "stem {idx} min peaks empty");
        assert_eq!(
            peaks.min.len(),
            peaks.max.len(),
            "stem {idx} min/max mismatch"
        );
        let max_abs = peaks
            .max
            .iter()
            .chain(peaks.min.iter())
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        assert!(
            max_abs > 0.05,
            "stem {idx} waveform envelope was unexpectedly silent"
        );
    }

    // Verify REAL StemAwareChordAnalyzer beat grid (~120 BPM) and exact slash chords C -> C/E -> G/B -> Am
    assert!(
        (dto.beat_grid.bpm - 120.0).abs() < 1.0,
        "expected ~120 BPM beat grid, got {:.3} BPM",
        dto.beat_grid.bpm
    );
    assert_eq!(dto.beat_grid.time_signature_num, 4);
    assert!(
        dto.beat_grid.beat_times_sec.len() >= 12,
        "expected >= 12 detected beats, got {}",
        dto.beat_grid.beat_times_sec.len()
    );

    let sym_bar1 = chord_at(&dto.chords, 1.0).display_symbol(false);
    let sym_bar2 = chord_at(&dto.chords, 3.0).display_symbol(false);
    let sym_bar3 = chord_at(&dto.chords, 5.0).display_symbol(false);
    let sym_bar4 = chord_at(&dto.chords, 7.0).display_symbol(false);
    assert_eq!(
        (
            sym_bar1.as_str(),
            sym_bar2.as_str(),
            sym_bar3.as_str(),
            sym_bar4.as_str()
        ),
        ("C", "C/E", "G/B", "Am"),
        "expected stem-aware chords C -> C/E -> G/B -> Am, full chords={:#?}",
        dto.chords
    );

    // 2. Drive REAL MixerProcessor::render_interleaved & verify telemetry + binary packet round-trip
    backend.set_playing(true).expect("start playback");
    let mut stereo_block = vec![0.0_f32; 512 * 2];
    let mut max_rendered_abs = 0.0_f32;
    let mut max_master_peaks = [0.0_f32; 2];
    let mut max_stem_peaks = [[0.0_f32; 2]; 4];
    let mut telemetry = backend.poll_and_drain_telemetry();
    // Render 48 blocks (~0.51 s @ 48 kHz > 1 full beat @ 120 BPM) while polling telemetry
    // continuously so impulsive stems (drums) are captured during their active beat hits.
    for _ in 0..48 {
        processor.render_interleaved(&mut stereo_block);
        for &s in &stereo_block {
            max_rendered_abs = max_rendered_abs.max(s.abs());
        }
        telemetry = backend.poll_and_drain_telemetry();
        max_master_peaks[0] = max_master_peaks[0].max(telemetry.master_peaks[0]);
        max_master_peaks[1] = max_master_peaks[1].max(telemetry.master_peaks[1]);
        for (idx, peaks) in telemetry.stem_peaks.iter().enumerate() {
            max_stem_peaks[idx][0] = max_stem_peaks[idx][0].max(peaks[0]);
            max_stem_peaks[idx][1] = max_stem_peaks[idx][1].max(peaks[1]);
        }
    }
    assert!(
        max_rendered_abs > 0.1,
        "expected audible rendered stereo mix, peak was {max_rendered_abs}"
    );

    assert_eq!(telemetry.track_id, dto.id);
    assert!(telemetry.is_playing);
    assert!(
        telemetry.playhead_frame > 0,
        "expected playhead to advance past stretcher warmup, got {}",
        telemetry.playhead_frame
    );
    assert!(
        max_master_peaks[0] > 0.05 && max_master_peaks[1] > 0.05,
        "expected non-zero master peaks across playback window, got {max_master_peaks:?}"
    );
    for (idx, peaks) in max_stem_peaks.iter().enumerate() {
        assert!(
            peaks[0] > 0.05 && peaks[1] > 0.05,
            "expected non-zero stem {idx} peak meter across playback window, got {peaks:?}"
        );
    }

    let wire = encode_telemetry_packet(&telemetry);
    assert_eq!(decode_telemetry_packet(&wire), telemetry);

    // 3. Verify retired resource draining off the RT thread when replacing track & beat grid
    let mut separator_second = MockStemSeparator::new(stems_44k, 2);
    let dto2 = backend
        .load_and_separate_with_separator(&input_wav, &mut separator_second, &mut |_| {})
        .expect("load second track to trigger RT resource retirement");
    assert_eq!(dto2.id, 2);
    processor.render_interleaved(&mut stereo_block);
    let (tel_after_swap, retired_count) = backend.poll_and_drain_telemetry_with_count();
    assert_eq!(tel_after_swap.track_id, dto2.id);
    assert!(
        retired_count >= 2,
        "expected >= 2 retired RT resources (old track + old beat grid) drained off RT thread, got {retired_count}"
    );

    // 4. Verify manual chord override & revert round-trip
    let original_first = dto2.chords[0].clone();
    let overridden = backend
        .apply_chord_override(
            0,
            Some(PitchClass::F),
            ChordQuality::Major7,
            Some(PitchClass::A),
        )
        .expect("apply manual chord override");
    assert!(overridden[0].user_edited);
    assert_eq!(overridden[0].display_symbol(false), "Fmaj7/A");

    let reverted = backend
        .revert_chord_override(0)
        .expect("revert manual chord override");
    assert!(!reverted[0].user_edited);
    assert_eq!(
        reverted[0].display_symbol(false),
        original_first.display_symbol(false)
    );

    // 5. Verify offline export for BOTH "mix" (Flac16) and "bass" (Wav24Pcm), plus loop-only slice
    backend
        .set_stem_state(StemKind::Vocals, 0.85, false, false)
        .expect("set vocals gain");
    backend.set_master_gain(0.95).expect("set master gain");
    backend.set_speed(1.0).expect("set speed");
    backend.set_pitch_semitones(0.0).expect("set pitch");
    backend.set_transpose_drums(false).expect("set drums lock");
    backend
        .set_vocal_formant_preserve(true)
        .expect("set vocal formant preserve");
    backend.set_metronome(true, 0.5).expect("set metronome");

    let mix_flac_path = tmp.path().join("exported_mix.flac");
    let mix_req = ExportRequestDto {
        output_path: mix_flac_path.to_string_lossy().into_owned(),
        format: ExportFormat::Flac16,
        target: ExportTargetDto::Mix,
        include_loop_only: false,
    };
    let returned_mix_path = backend.export_audio(&mix_req).expect("export mix FLAC16");
    assert_eq!(returned_mix_path, mix_req.output_path);

    let decoded_mix = SymphoniaDecoder::new()
        .decode_file(&mix_flac_path)
        .expect("decode exported FLAC16 mix back with Symphonia");
    assert_eq!(decoded_mix.sample_rate(), 48_000);
    assert_eq!(decoded_mix.frames(), dto2.frames);
    assert!(
        decoded_mix.rms() > 0.05,
        "exported FLAC16 mix was unexpectedly silent (rms={})",
        decoded_mix.rms()
    );

    let bass_wav_path = tmp.path().join("exported_bass.wav");
    let bass_req = ExportRequestDto {
        output_path: bass_wav_path.to_string_lossy().into_owned(),
        format: ExportFormat::Wav24Pcm,
        target: ExportTargetDto::Bass,
        include_loop_only: false,
    };
    let returned_bass_path = backend
        .export_audio(&bass_req)
        .expect("export isolated bass WAV24");
    assert_eq!(returned_bass_path, bass_req.output_path);

    let decoded_bass = SymphoniaDecoder::new()
        .decode_file(&bass_wav_path)
        .expect("decode exported WAV24 bass stem back with Symphonia");
    assert_eq!(decoded_bass.sample_rate(), 48_000);
    assert_eq!(decoded_bass.frames(), dto2.frames);
    assert!(
        decoded_bass.rms() > 0.05,
        "exported WAV24 bass stem was unexpectedly silent (rms={})",
        decoded_bass.rms()
    );

    // Loop-only export slice (first 2.0 seconds = 96_000 frames @ 48 kHz)
    backend
        .set_loop_region(true, 0, 96_000)
        .expect("set 2-second loop region");
    let loop_wav_path = tmp.path().join("exported_loop.wav");
    let loop_req = ExportRequestDto {
        output_path: loop_wav_path.to_string_lossy().into_owned(),
        format: ExportFormat::Wav24Pcm,
        target: ExportTargetDto::Mix,
        include_loop_only: true,
    };
    backend
        .export_audio(&loop_req)
        .expect("export loop-only WAV24");
    let decoded_loop = SymphoniaDecoder::new()
        .decode_file(&loop_wav_path)
        .expect("decode exported loop WAV24");
    assert_eq!(decoded_loop.frames(), 96_000);
    assert!(decoded_loop.rms() > 0.05);
}

#[test]
fn pipeline_cancellation_returns_cancelled_and_preserves_clean_state() {
    let tmp = TempTestDir::new("cancel");
    let stems_44k = build_slash_progression_stems();
    let mix_44k = mix_stems_to_stereo(&stems_44k);
    let input_wav = tmp.path().join("cancel_target.wav");
    StemForgeEncoder::new()
        .encode_file(&input_wav, &mix_44k, ExportFormat::Wav32Float)
        .expect("encode synthetic WAV");

    let (backend, _processor) =
        AppBackend::new_headless(44_100).expect("construct headless AppBackend");
    let backend = std::sync::Arc::new(backend);

    // 1. Cancel cooperatively inside progress callback during decoding stage
    let mut sep_early = MockStemSeparator::new(stems_44k.clone(), 4);
    let cancel_err_early = backend
        .load_and_separate_with_separator(&input_wav, &mut sep_early, &mut |ev| {
            if ev.stage == "decoding" {
                backend
                    .cancel_active_job()
                    .expect("cancel active job during decoding");
            }
        })
        .expect_err("expected CoreError::Cancelled on early cancellation");
    assert!(
        matches!(cancel_err_early, CoreError::Cancelled),
        "expected CoreError::Cancelled, got {cancel_err_early:?}"
    );

    // 2. Cancel cooperatively mid-separation chunk inside StemSeparator
    let backend_for_hook = std::sync::Arc::clone(&backend);
    let mut sep_mid = MockStemSeparator::with_cancel_hook(stems_44k.clone(), 4, 2, move || {
        backend_for_hook
            .cancel_active_job()
            .expect("cancel active job mid-separation");
    });
    let cancel_err_mid = backend
        .load_and_separate_with_separator(&input_wav, &mut sep_mid, &mut |_| {})
        .expect_err("expected CoreError::Cancelled mid-separation");
    assert!(
        matches!(cancel_err_mid, CoreError::Cancelled),
        "expected CoreError::Cancelled, got {cancel_err_mid:?}"
    );

    // Verify cancelled loads did NOT leave a partially loaded track or poison future loads
    let export_without_track = backend.export_audio(&ExportRequestDto {
        output_path: tmp
            .path()
            .join("should_fail.wav")
            .to_string_lossy()
            .into_owned(),
        format: ExportFormat::Wav24Pcm,
        target: ExportTargetDto::Mix,
        include_loop_only: false,
    });
    assert!(
        export_without_track.is_err(),
        "export must fail cleanly when no track finished loading"
    );

    // 3. Subsequent un-cancelled load succeeds cleanly with a fresh cancellation token
    let mut sep_ok = MockStemSeparator::new(stems_44k, 2);
    let loaded = backend
        .load_and_separate_with_separator(&input_wav, &mut sep_ok, &mut |_| {})
        .expect("subsequent load after cancellation must succeed");
    assert_eq!(loaded.id, 1);
    assert!(!loaded.chords.is_empty());
}

#[test]
fn export_audio_rejects_invalid_and_unsafe_paths_before_rendering() {
    let tmp = TempTestDir::new("export_validation");
    let stems_44k = build_slash_progression_stems();
    let mix_44k = mix_stems_to_stereo(&stems_44k);
    let input_wav = tmp.path().join("source.wav");
    StemForgeEncoder::new()
        .encode_file(&input_wav, &mix_44k, ExportFormat::Wav32Float)
        .expect("encode input WAV");

    let (backend, _processor) =
        AppBackend::new_headless(44_100).expect("construct headless AppBackend");
    let mut sep = MockStemSeparator::new(stems_44k, 1);
    backend
        .load_and_separate_with_separator(&input_wav, &mut sep, &mut |_| {})
        .expect("load track before testing export path validation");

    let missing_parent = tmp
        .path()
        .join("does_not_exist_dir")
        .join("out.wav")
        .to_string_lossy()
        .into_owned();
    let traversal = tmp
        .path()
        .join("..")
        .join("escaped.wav")
        .to_string_lossy()
        .into_owned();
    let dir_path = tmp.path().to_string_lossy().into_owned();
    let wrong_ext_for_flac = tmp
        .path()
        .join("wrong_ext.wav")
        .to_string_lossy()
        .into_owned();
    let wrong_ext_for_wav = tmp.path().join("script.sh").to_string_lossy().into_owned();
    let nul_path = format!("{}/bad\0name.wav", tmp.path().display());
    let whitespace_path = format!(" {} ", tmp.path().join("padded.wav").display());

    let cases = [
        ("empty", "".to_owned(), ExportFormat::Wav24Pcm),
        ("whitespace only", "   ".to_owned(), ExportFormat::Wav24Pcm),
        ("padded whitespace", whitespace_path, ExportFormat::Wav24Pcm),
        ("embedded NUL", nul_path, ExportFormat::Wav24Pcm),
        ("parent traversal", traversal, ExportFormat::Wav24Pcm),
        ("existing directory", dir_path, ExportFormat::Wav24Pcm),
        ("missing parent", missing_parent, ExportFormat::Wav24Pcm),
        (
            "mismatched FLAC ext",
            wrong_ext_for_flac,
            ExportFormat::Flac16,
        ),
        (
            "non-audio extension",
            wrong_ext_for_wav,
            ExportFormat::Wav32Float,
        ),
    ];

    for (label, output_path, format) in cases {
        let err = backend
            .export_audio(&ExportRequestDto {
                output_path,
                format,
                target: ExportTargetDto::Mix,
                include_loop_only: false,
            })
            .expect_err(&format!(
                "expected export path rejection for case '{label}'"
            ));
        assert!(
            matches!(err, CoreError::InvalidAudio(_)),
            "case '{label}' expected CoreError::InvalidAudio, got {err:?}"
        );
    }

    // Loop-only export with no valid A-B range must also fail cleanly
    let loop_err = backend
        .export_audio(&ExportRequestDto {
            output_path: tmp
                .path()
                .join("invalid_loop.wav")
                .to_string_lossy()
                .into_owned(),
            format: ExportFormat::Wav24Pcm,
            target: ExportTargetDto::Mix,
            include_loop_only: true,
        })
        .expect_err("loop-only export without valid loop must fail");
    assert!(matches!(loop_err, CoreError::InvalidAudio(_)));
}

#[test]
fn overlapping_loads_cannot_commit_stale_job_over_newer_track() {
    let tmp = TempTestDir::new("overlap");
    let stems_44k = build_slash_progression_stems();
    let mix_44k = mix_stems_to_stereo(&stems_44k);
    let track_a_wav = tmp.path().join("track_a.wav");
    let track_b_wav = tmp.path().join("track_b.wav");
    StemForgeEncoder::new()
        .encode_file(&track_a_wav, &mix_44k, ExportFormat::Wav32Float)
        .expect("encode track A");
    StemForgeEncoder::new()
        .encode_file(&track_b_wav, &mix_44k, ExportFormat::Wav32Float)
        .expect("encode track B");

    let (backend, mut processor) =
        AppBackend::new_headless(44_100).expect("construct headless AppBackend");
    let backend = std::sync::Arc::new(backend);

    // Synchronization barrier: Job A reaches chunk 1, signals Job B to start and finish,
    // and only then resumes to verify Job A is rejected cleanly and NEVER overwrites Job B.
    let (tx_a_started, rx_a_started) = std::sync::mpsc::channel::<()>();
    let (tx_b_done, rx_b_done) = std::sync::mpsc::channel::<()>();

    let backend_a = std::sync::Arc::clone(&backend);
    let stems_a = stems_44k.clone();
    let path_a = track_a_wav.clone();
    let handle_a = std::thread::spawn(move || {
        let mut sep_a = MockStemSeparator::with_cancel_hook(stems_a, 2, 1, move || {
            let _ = tx_a_started.send(());
            let _ = rx_b_done.recv();
        });
        backend_a.load_and_separate_with_separator(&path_a, &mut sep_a, &mut |_| {})
    });

    rx_a_started
        .recv()
        .expect("Job A should enter separation hook");

    let mut sep_b = MockStemSeparator::new(stems_44k, 1);
    let dto_b = backend
        .load_and_separate_with_separator(&track_b_wav, &mut sep_b, &mut |_| {})
        .expect("newer Job B must complete and commit");
    assert_eq!(dto_b.title, "track_b");

    tx_b_done.send(()).expect("release Job A");
    let res_a = handle_a.join().expect("join Job A thread");
    assert!(
        matches!(res_a, Err(CoreError::Cancelled)),
        "superseded Job A must return CoreError::Cancelled, got {res_a:?}"
    );

    // Verify RT mixer and SessionState both point exclusively to Job B
    let mut block = vec![0.0_f32; 512 * 2];
    processor.render_interleaved(&mut block);
    let telemetry = backend.poll_and_drain_telemetry();
    assert_eq!(telemetry.track_id, dto_b.id);
}

#[test]
fn headless_offline_fallback_drains_commands_beyond_queue_capacity() {
    let tmp = TempTestDir::new("headless_drain");
    let stems_44k = build_slash_progression_stems();
    let mix_44k = mix_stems_to_stereo(&stems_44k);
    let input_wav = tmp.path().join("offline_track.wav");
    StemForgeEncoder::new()
        .encode_file(&input_wav, &mix_44k, ExportFormat::Wav32Float)
        .expect("encode input WAV");

    let backend = AppBackend::new_headless_offline_fallback(44_100)
        .expect("construct self-draining offline fallback backend");
    assert!(!backend.is_audio_ready());

    let mut sep = MockStemSeparator::new(stems_44k.clone(), 1);
    let dto = backend
        .load_and_separate_with_separator(&input_wav, &mut sep, &mut |_| {})
        .expect("load track in offline fallback mode");

    // Push 350 mixer commands (> 256-slot SPSC queue capacity) without any hardware audio thread
    for i in 0..350_u32 {
        let gain = 0.5 + (i % 100) as f32 * 0.01;
        backend
            .set_stem_state(StemKind::Vocals, gain, false, false)
            .expect("headless fallback must continuously drain SPSC command queue");
    }

    // Load a second track and verify telemetry & retired-resource draining still succeed
    let mut sep2 = MockStemSeparator::new(stems_44k, 1);
    let dto2 = backend
        .load_and_separate_with_separator(&input_wav, &mut sep2, &mut |_| {})
        .expect("second load in offline fallback mode must succeed");
    assert_eq!(dto2.id, dto.id + 1);

    let telemetry = backend.poll_and_drain_telemetry();
    assert_eq!(telemetry.track_id, dto2.id);
}
