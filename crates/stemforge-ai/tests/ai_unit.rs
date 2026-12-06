use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};
use stemforge_ai::{
    HTDEMUCS_4S_FP16, HttpModelStore, ModelManifest, OrtStemSeparator, SeparatorConfig,
    build_ola_window, default_model_cache_dir, detect_recommended_memory_profile, run_chunked_ola,
    sha256_file,
};
use stemforge_core::synth::sine_stereo;
use stemforge_core::{
    CoreError, ExecutionBackend, MemoryProfile, ModelDownloadProgress, ModelStore,
    SeparationProgress, SeparationStage, StemSeparator, StereoBuffer,
};

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "stemforge-ai-test-{tag}-{}-{nanos}-{seq}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_send<T: Send>() {}
fn assert_send_sync<T: Send + Sync>() {}

fn count_part_files(dir: &Path) -> usize {
    fs::read_dir(dir)
        .unwrap()
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .is_some_and(|name| name.ends_with(".part"))
        })
        .count()
}

#[test]
fn htdemucs_manifest_constants_are_valid() {
    assert_send::<OrtStemSeparator>();
    assert_send_sync::<HttpModelStore>();

    assert_eq!(HTDEMUCS_4S_FP16.sha256.len(), 64);
    assert!(
        HTDEMUCS_4S_FP16
            .sha256
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
        "SHA-256 must be 64 lowercase hex chars"
    );
    assert_eq!(
        HTDEMUCS_4S_FP16.sha256,
        "d05c269d0178d2a72ad484b10b11dd370193fc923201c3b27a99f848745db70a"
    );
    assert_eq!(HTDEMUCS_4S_FP16.expected_bytes, 165_612_636);
    assert_eq!(HTDEMUCS_4S_FP16.sample_rate, 44_100);
    assert_eq!(HTDEMUCS_4S_FP16.segment_samples, 343_980);
    assert_eq!(HTDEMUCS_4S_FP16.overlap_samples, 85_995);
    assert_eq!(HTDEMUCS_4S_FP16.stride_samples(), 257_985);
    assert!(HTDEMUCS_4S_FP16.url.starts_with("https://"));
    assert_eq!(HTDEMUCS_4S_FP16.filename, "htdemucs_fp16weights.onnx");
    assert!(!HTDEMUCS_4S_FP16.id.is_empty());
    assert!(!HTDEMUCS_4S_FP16.display_name.is_empty());
    assert!(!HTDEMUCS_4S_FP16.license_notice.is_empty());
    assert!(
        HTDEMUCS_4S_FP16.license_notice.contains("MIT")
            && HTDEMUCS_4S_FP16.license_notice.contains("MUSDB18-HQ")
    );
}

#[test]
fn model_store_validates_cached_file_rejects_corrupt_and_honors_cancel() {
    let temp = TempDirGuard::new("store-cache");

    // Standard NIST SHA-256 test vector: sha256("abc")
    const PAYLOAD: &[u8] = b"abc";
    const PAYLOAD_SHA256: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    let manifest = ModelManifest {
        id: "test-offline-model",
        display_name: "Offline Test Model",
        url: "https://invalid.example.invalid/never-contacted.onnx",
        filename: "test_model.onnx",
        sha256: PAYLOAD_SHA256,
        expected_bytes: PAYLOAD.len() as u64,
        sample_rate: 44_100,
        segment_samples: 343_980,
        overlap_samples: 85_995,
        license_notice: "Test fixture",
    };

    let store = HttpModelStore::new(manifest, temp.path().to_path_buf());
    let expected_path = temp.path().join("test_model.onnx");
    assert_eq!(store.model_path(), expected_path);

    // 1. Missing file -> Ok(false)
    assert!(!store.is_cached_and_valid().unwrap());

    // 2. Pre-cancelled on missing file -> Err(CoreError::Cancelled) with zero network access
    let cancelled = AtomicBool::new(true);
    let mut cancel_progress = Vec::new();
    let res = store.ensure_available(&cancelled, &mut |p| cancel_progress.push(p));
    assert!(
        matches!(res, Err(CoreError::Cancelled)),
        "expected Cancelled, got {res:?}"
    );
    assert!(cancel_progress.is_empty());

    // 3. Corrupted content -> Ok(false)
    fs::write(&expected_path, b"corrupted-model-bytes").unwrap();
    assert!(!store.is_cached_and_valid().unwrap());

    // 4. Exact matching content -> Ok(true), sha256_file matches NIST vector,
    //    and ensure_available succeeds offline while emitting final progress.
    fs::write(&expected_path, PAYLOAD).unwrap();
    assert_eq!(sha256_file(&expected_path).unwrap(), PAYLOAD_SHA256);
    assert!(store.is_cached_and_valid().unwrap());

    let not_cancelled = AtomicBool::new(false);
    let mut progress_events: Vec<ModelDownloadProgress> = Vec::new();
    let path = store
        .ensure_available(&not_cancelled, &mut |p| progress_events.push(p))
        .unwrap();
    assert_eq!(path, expected_path);
    assert_eq!(progress_events.len(), 1);
    assert_eq!(progress_events[0].downloaded_bytes, manifest.expected_bytes);
    assert_eq!(
        progress_events[0].total_bytes,
        Some(manifest.expected_bytes)
    );

    // 5. Case-insensitive SHA-256 comparison accepts uppercase hex digests in manifests
    let upper_manifest = ModelManifest {
        sha256: "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD",
        ..manifest
    };
    let upper_store = HttpModelStore::new(upper_manifest, temp.path().to_path_buf());
    assert!(upper_store.is_cached_and_valid().unwrap());
}

#[test]
fn chunked_ola_preserves_each_stem_across_1_2_and_3_chunks_and_supports_cancel() {
    let sr = HTDEMUCS_4S_FP16.sample_rate;
    let seg = HTDEMUCS_4S_FP16.segment_samples;
    let ov = HTDEMUCS_4S_FP16.overlap_samples;
    let weights = [0.10_f32, 0.25, 0.35, 0.30];

    // Sanity check OLA window symmetry & bounds
    let win = build_ola_window(seg, ov);
    assert_eq!(win.len(), seg);
    assert!((win[0] - win[seg - 1]).abs() < 1e-7);
    assert!((win[seg / 2] - 1.0).abs() < 1e-7);

    // 1. Verify 1-chunk (4s), 2-chunk (12s), and 3-chunk (15s) geometries with distinct L/R content
    let cancel = AtomicBool::new(false);
    for (duration_secs, expected_chunks) in
        [(4.0_f64, 1usize), (12.0_f64, 2usize), (15.0_f64, 3usize)]
    {
        let tone_a = sine_stereo(sr, duration_secs, 440.0, 0.50, 0.15);
        let tone_b = sine_stereo(sr, duration_secs, 329.628, 0.10, 0.45);
        let left: Vec<f32> = tone_a
            .left()
            .iter()
            .zip(tone_b.left())
            .map(|(a, b)| a + b)
            .collect();
        let right: Vec<f32> = tone_a
            .right()
            .iter()
            .zip(tone_b.right())
            .map(|(a, b)| a + b)
            .collect();
        let input = StereoBuffer::new(sr, left, right).unwrap();

        let (stems, chunks) = run_chunked_ola(&input, seg, ov, &cancel, |chunk_in, _, _| {
            let mut out = vec![0.0_f32; 4 * 2 * seg];
            for (stem_idx, &w) in weights.iter().enumerate() {
                let dst = stem_idx * 2 * seg;
                for j in 0..(2 * seg) {
                    out[dst + j] = chunk_in[j] * w;
                }
            }
            Ok(out)
        })
        .unwrap();

        assert_eq!(
            chunks, expected_chunks,
            "duration={duration_secs}s chunk count mismatch"
        );

        let mut max_err = 0.0_f32;
        for (stem_idx, &w) in weights.iter().enumerate() {
            assert_eq!(stems[stem_idx].sample_rate(), sr);
            assert_eq!(stems[stem_idx].frames(), input.frames());
            for i in 0..input.frames() {
                max_err = max_err
                    .max((stems[stem_idx].left()[i] - input.left()[i] * w).abs())
                    .max((stems[stem_idx].right()[i] - input.right()[i] * w).abs());
            }
        }
        assert!(
            max_err < 1e-6,
            "duration={duration_secs}s per-stem OLA max abs error exceeded 1e-6: {max_err}"
        );
    }

    // 2. Cancellation before chunk 2 (index 1) aborts cleanly without invoking chunk 2
    let input_12s = sine_stereo(sr, 12.0, 261.626, 0.4, 0.3);
    let cancel_mid = AtomicBool::new(false);
    let mut invoked_chunks = 0usize;
    let cancel_res = run_chunked_ola(&input_12s, seg, ov, &cancel_mid, |_, chunk_idx, _| {
        invoked_chunks += 1;
        if chunk_idx == 0 {
            cancel_mid.store(true, Ordering::Relaxed);
        }
        Ok(vec![0.0_f32; 4 * 2 * seg])
    });
    assert!(
        matches!(cancel_res, Err(CoreError::Cancelled)),
        "expected Cancelled on chunk 2, got {cancel_res:?}"
    );
    assert_eq!(invoked_chunks, 1, "chunk 2 should not have been invoked");

    // 3. Invalid geometry -> Err(CoreError::InvalidAudio(_))
    let short_input = sine_stereo(sr, 0.1, 440.0, 0.5, 0.5);
    assert!(matches!(
        run_chunked_ola(&short_input, 0, 0, &cancel, |_, _, _| Ok(Vec::new())),
        Err(CoreError::InvalidAudio(_))
    ));
    assert!(matches!(
        run_chunked_ola(&short_input, 1024, 1024, &cancel, |_, _, _| Ok(Vec::new())),
        Err(CoreError::InvalidAudio(_))
    ));
    assert!(matches!(
        run_chunked_ola(&short_input, 1024, 2048, &cancel, |_, _, _| Ok(Vec::new())),
        Err(CoreError::InvalidAudio(_))
    ));

    // 4. Wrong inference output length -> Err(CoreError::Inference(_))
    assert!(matches!(
        run_chunked_ola(&short_input, 512, 128, &cancel, |_, _, _| Ok(vec![0.0; 16])),
        Err(CoreError::Inference(_))
    ));

    // 5. Empty buffer (0 frames) -> returns 4 empty stems cleanly without running inference
    let empty = StereoBuffer::new(sr, Vec::new(), Vec::new()).unwrap();
    let mut empty_calls = 0usize;
    let (empty_stems, empty_chunks) = run_chunked_ola(&empty, seg, ov, &cancel, |_, _, _| {
        empty_calls += 1;
        Ok(vec![0.0_f32; 4 * 2 * seg])
    })
    .unwrap();
    assert_eq!(empty_chunks, 0);
    assert_eq!(empty_calls, 0);
    for stem in &empty_stems {
        assert_eq!(stem.sample_rate(), sr);
        assert!(stem.is_empty());
    }
}

#[test]
fn separator_validates_sample_rate_and_honors_cancel_before_loading_session() {
    let nonexistent_model = PathBuf::from("nonexistent_stemforge_model_never_opened.onnx");
    let config = SeparatorConfig::default_for_model(nonexistent_model.clone());
    assert_eq!(config.backend, ExecutionBackend::Cpu);
    assert_eq!(config.manifest, HTDEMUCS_4S_FP16);
    assert_eq!(config.model_path, nonexistent_model);
    assert!(config.resolved_intra_threads() >= 1);

    let profile = detect_recommended_memory_profile();
    assert!(matches!(
        profile,
        MemoryProfile::Balanced | MemoryProfile::LowRam
    ));
    assert!(!default_model_cache_dir().as_os_str().is_empty());

    let mut separator = OrtStemSeparator::new(config);
    assert!(!separator.is_session_loaded());

    // 1. 48 kHz input -> Err(CoreError::InvalidAudio(_)) immediately without touching disk
    let audio_48k = sine_stereo(48_000, 0.25, 440.0, 0.4, 0.4);
    let cancel_false = AtomicBool::new(false);
    let mut progress_events: Vec<SeparationProgress> = Vec::new();
    let sr_res = separator.separate(&audio_48k, &cancel_false, &mut |p| {
        progress_events.push(p);
    });
    assert!(
        matches!(sr_res, Err(CoreError::InvalidAudio(_))),
        "expected InvalidAudio for 48 kHz input, got {sr_res:?}"
    );
    assert!(progress_events.is_empty());
    assert!(!separator.is_session_loaded());

    // 2. Pre-cancelled 44.1 kHz input -> Err(CoreError::Cancelled) immediately without loading session
    let audio_44k = sine_stereo(44_100, 0.25, 440.0, 0.4, 0.4);
    let cancel_true = AtomicBool::new(true);
    let cancel_res = separator.separate(&audio_44k, &cancel_true, &mut |p| {
        progress_events.push(p);
    });
    assert!(
        matches!(cancel_res, Err(CoreError::Cancelled)),
        "expected Cancelled, got {cancel_res:?}"
    );
    assert!(progress_events.is_empty());
    assert!(!separator.is_session_loaded());

    // 3. Empty 44.1 kHz buffer returns 4 empty stems cleanly without loading session
    let empty_44k = StereoBuffer::new(44_100, Vec::new(), Vec::new()).unwrap();
    let empty_stems = separator
        .separate(&empty_44k, &cancel_false, &mut |p| progress_events.push(p))
        .unwrap();
    for stem in &empty_stems {
        assert_eq!(stem.sample_rate(), 44_100);
        assert!(stem.is_empty());
    }
    assert_eq!(
        progress_events,
        vec![SeparationProgress {
            completed_chunks: 0,
            total_chunks: 0,
            stage: SeparationStage::Finalizing,
        }]
    );
    assert!(!separator.is_session_loaded());

    // 4. unload_session() is idempotent and safe when no session is loaded
    separator.unload_session();
    assert!(!separator.is_session_loaded());

    // 5. Opt-in GPU backends (Cuda / CoreMl) cleanly fall back to CPU without panicking,
    //    and repeated session load attempts cleanly reuse the single process-global ORT Environment.
    for backend in [ExecutionBackend::Cuda, ExecutionBackend::CoreMl] {
        let mut cfg = SeparatorConfig::default_for_model(nonexistent_model.clone());
        cfg.backend = backend;
        cfg.memory_profile = MemoryProfile::LowRam;
        let mut gpu_sep = OrtStemSeparator::new(cfg);
        let mut stages = Vec::new();
        let res = gpu_sep.separate(&audio_44k, &cancel_false, &mut |p| stages.push(p.stage));
        assert!(
            matches!(res, Err(CoreError::Inference(_))),
            "expected clean Inference error for missing model on {backend:?} fallback, got {res:?}"
        );
        assert_eq!(stages, vec![SeparationStage::LoadingSession]);
        assert!(!gpu_sep.is_session_loaded());
    }
}

fn spawn_local_http_once(body: Vec<u8>, chunk_size: usize) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut req_buf = [0u8; 2048];
            let _ = stream.read(&mut req_buf);
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = stream.write_all(header.as_bytes());
            for chunk in body.chunks(chunk_size.max(1)) {
                if stream.write_all(chunk).is_err() {
                    break;
                }
                let _ = stream.flush();
            }
        }
    });
    (format!("http://{addr}/model.onnx"), handle)
}

#[test]
fn model_store_streams_locally_verifies_sha256_and_cleans_up_part_files() {
    // 1. Valid multi-chunk payload (~600 KiB > 256 KiB download chunk and > 64 KiB hash chunk)
    let payload: Vec<u8> = (0..(600 * 1024)).map(|i| (i % 251) as u8).collect();
    let seed_dir = TempDirGuard::new("store-hash-seed");
    let seed_file = seed_dir.path().join("seed.bin");
    fs::write(&seed_file, &payload).unwrap();
    let expected_sha: &'static str = Box::leak(sha256_file(&seed_file).unwrap().into_boxed_str());

    // Case A: Successful local HTTP download -> verifies SHA-256 & atomically renames
    let dir_ok = TempDirGuard::new("store-http-ok");
    let (url_ok, server_ok) = spawn_local_http_once(payload.clone(), 64 * 1024);
    let manifest_ok = ModelManifest {
        id: "local-http-ok",
        display_name: "Local HTTP Test",
        url: Box::leak(url_ok.into_boxed_str()),
        filename: "local.onnx",
        sha256: expected_sha,
        expected_bytes: payload.len() as u64,
        sample_rate: 44_100,
        segment_samples: 343_980,
        overlap_samples: 85_995,
        license_notice: "Test fixture",
    };
    let store_ok = HttpModelStore::new(manifest_ok, dir_ok.path().to_path_buf());
    // Seed a corrupt file first to verify stale/corrupt cache files are cleanly replaced.
    fs::write(store_ok.model_path(), b"stale-corrupt-cache").unwrap();
    assert!(!store_ok.is_cached_and_valid().unwrap());
    let cancel = AtomicBool::new(false);
    let mut events = Vec::new();
    let final_path = store_ok
        .ensure_available(&cancel, &mut |p| events.push(p))
        .unwrap();
    server_ok.join().unwrap();

    assert_eq!(final_path, store_ok.model_path());
    assert!(store_ok.is_cached_and_valid().unwrap());
    assert_eq!(count_part_files(dir_ok.path()), 0);
    assert!(events.len() >= 2);
    assert_eq!(
        events.last().unwrap().downloaded_bytes,
        payload.len() as u64
    );
    assert_eq!(
        events.last().unwrap().total_bytes,
        Some(payload.len() as u64)
    );

    // Case B: Corrupt HTTP body -> Err(CoreError::Model(_)), zero `.part` files left behind
    let dir_bad = TempDirGuard::new("store-http-bad");
    let mut bad_payload = payload.clone();
    bad_payload[1234] ^= 0xFF;
    let (url_bad, server_bad) = spawn_local_http_once(bad_payload, 64 * 1024);
    let manifest_bad = ModelManifest {
        url: Box::leak(url_bad.into_boxed_str()),
        ..manifest_ok
    };
    let store_bad = HttpModelStore::new(manifest_bad, dir_bad.path().to_path_buf());
    let bad_res = store_bad.ensure_available(&cancel, &mut |_| {});
    server_bad.join().unwrap();
    assert!(
        matches!(bad_res, Err(CoreError::Model(_))),
        "expected checksum mismatch Model error, got {bad_res:?}"
    );
    assert!(!store_bad.model_path().exists());
    assert_eq!(count_part_files(dir_bad.path()), 0);

    // Case C: Mid-stream cancel during download -> Err(CoreError::Cancelled), `.part` cleaned up
    let dir_cancel = TempDirGuard::new("store-http-cancel");
    let (url_cancel, server_cancel) = spawn_local_http_once(payload, 32 * 1024);
    let manifest_cancel = ModelManifest {
        url: Box::leak(url_cancel.into_boxed_str()),
        ..manifest_ok
    };
    let store_cancel = HttpModelStore::new(manifest_cancel, dir_cancel.path().to_path_buf());
    let cancel_mid = AtomicBool::new(false);
    let cancel_res = store_cancel.ensure_available(&cancel_mid, &mut |p| {
        if p.downloaded_bytes > 0 {
            cancel_mid.store(true, Ordering::Relaxed);
        }
    });
    let _ = server_cancel.join();
    assert!(
        matches!(cancel_res, Err(CoreError::Cancelled)),
        "expected mid-stream Cancelled, got {cancel_res:?}"
    );
    assert!(!store_cancel.model_path().exists());
    assert_eq!(count_part_files(dir_cancel.path()), 0);
}
