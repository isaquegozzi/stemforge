//! M0 Risk Spike CLI: end-to-end validation of `symphonia` -> `rubato` -> `ort` (HTDemucs ONNX)
//! -> `stemforge-stretch` (Signalsmith Stretch) -> `hound` WAV export with wall-time, RAM, and
//! reconstruction quality measurements.

use m0_pipeline::{
    DEMUCS_SAMPLE_RATE, OrtTuning, STEM_NAMES, SpikeError, decode_audio_file,
    default_model_cache_dir, ensure_model_downloaded, generate_synthetic_song, read_peak_rss_mib,
    resample_stereo, separate_stems_onnx, stretch_and_mix_stems, write_flac_i16, write_wav_f32,
};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

struct CliArgs {
    input_path: Option<PathBuf>,
    out_dir: PathBuf,
    speed: f64,
    pitch: f32,
    duration_secs: f64,
    tuning: OrtTuning,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut input_path = None;
    let mut out_dir = std::env::temp_dir().join("stemforge-m0-out");
    let mut speed = 0.80_f64;
    let mut pitch = -2.0_f32;
    let mut duration_secs = 12.0_f64;
    let mut tuning = OrtTuning::default();

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" => {
                let val = args.next().ok_or("--input requires a path")?;
                input_path = Some(PathBuf::from(val));
            }
            "--out-dir" => {
                let val = args.next().ok_or("--out-dir requires a path")?;
                out_dir = PathBuf::from(val);
            }
            "--speed" => {
                let val = args.next().ok_or("--speed requires a float")?;
                speed = val.parse().map_err(|_| "invalid --speed float")?;
            }
            "--pitch" => {
                let val = args.next().ok_or("--pitch requires a float")?;
                pitch = val.parse().map_err(|_| "invalid --pitch float")?;
            }
            "--duration" => {
                let val = args.next().ok_or("--duration requires seconds")?;
                duration_secs = val.parse().map_err(|_| "invalid --duration float")?;
            }
            "--threads" => {
                let val = args.next().ok_or("--threads requires an integer")?;
                tuning.intra_threads = val.parse().map_err(|_| "invalid --threads int")?;
            }
            "--opt-level" => {
                let val = args.next().ok_or("--opt-level requires 0..=3")?;
                tuning.opt_level = val.parse().map_err(|_| "invalid --opt-level u8")?;
            }
            "--arena" => tuning.use_arena = true,
            "--no-arena" => tuning.use_arena = false,
            "--mem-pattern" => tuning.mem_pattern = true,
            "--no-mem-pattern" => tuning.mem_pattern = false,
            "--no-prepacking" => tuning.prepacking = false,
            "--disable-optimizers" => {
                let val = args
                    .next()
                    .ok_or("--disable-optimizers requires a semicolon-separated list")?;
                tuning.disable_optimizers = if val == "none" { None } else { Some(val) };
            }
            "--help" | "-h" => {
                println!(
                    "Usage: m0-pipeline [--input <audio>] [--out-dir <dir>] [--speed 0.80] [--pitch -2.0] [--duration 12.0] [--threads N] [--opt-level 0..3] [--arena|--no-arena] [--mem-pattern|--no-mem-pattern] [--no-prepacking] [--disable-optimizers <list|none>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    if !speed.is_finite() || !(0.5..=1.5).contains(&speed) {
        return Err(format!(
            "--speed must be finite within 0.5..=1.5, got {speed}"
        ));
    }
    if !pitch.is_finite() || !(-6.0..=6.0).contains(&pitch) {
        return Err(format!(
            "--pitch must be finite within -6.0..=6.0, got {pitch}"
        ));
    }
    if !duration_secs.is_finite() || !(0.5..=1800.0).contains(&duration_secs) {
        return Err(format!(
            "--duration must be finite within 0.5..=1800.0 seconds, got {duration_secs}"
        ));
    }

    Ok(CliArgs {
        input_path,
        out_dir,
        speed,
        pitch,
        duration_secs,
        tuning,
    })
}

fn run(args: CliArgs) -> Result<(), SpikeError> {
    fs::create_dir_all(&args.out_dir)?;

    let source_path = match args.input_path {
        Some(path) => path,
        None => {
            // Synthesize a 48 kHz track and encode to lossless FLAC to exercise real Symphonia demux/decode + Rubato resample!
            let synth = generate_synthetic_song(48_000, args.duration_secs);
            let flac_path = args.out_dir.join("synthetic_input_48k.flac");
            write_flac_i16(&flac_path, &synth)?;
            println!(
                "[input] generated {:.1}s synthetic 48 kHz 4-part track -> {}",
                synth.duration_secs(),
                flac_path.display()
            );
            flac_path
        }
    };

    // 1. Decode via Symphonia (zero ffmpeg)
    let t_decode = Instant::now();
    let decoded = decode_audio_file(&source_path)?;
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[symphonia] decoded {} frames @ {} Hz ({:.2}s, RMS={:.4}) in {:.1} ms",
        decoded.frames(),
        decoded.sample_rate,
        decoded.duration_secs(),
        decoded.rms(),
        decode_ms
    );

    // 2. Resample to 44.1 kHz via Rubato
    let t_resamp = Instant::now();
    let audio_44k = resample_stereo(&decoded, DEMUCS_SAMPLE_RATE)?;
    let resamp_ms = t_resamp.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[rubato] resampled to {} frames @ {} Hz in {:.1} ms",
        audio_44k.frames(),
        audio_44k.sample_rate,
        resamp_ms
    );

    // 3. Auto-download & verify SHA-256 of HTDemucs 4-stems ONNX
    let cache_dir = default_model_cache_dir()?;
    let t_dl = Instant::now();
    let (model_path, downloaded) = ensure_model_downloaded(&cache_dir)?;
    let model_bytes = fs::metadata(&model_path)?.len();
    println!(
        "[model] {} ({:.2} MiB, sha256 verified, {}) in {:.2} s",
        model_path.display(),
        model_bytes as f64 / (1024.0 * 1024.0),
        if downloaded { "downloaded" } else { "cached" },
        t_dl.elapsed().as_secs_f64()
    );

    // 4. Separate 4 stems via ort (HTDemucs ONNX)
    let sep = separate_stems_onnx(&model_path, &audio_44k, args.tuning.clone())?;
    let rtf = (sep.inference_ms / 1000.0) / audio_44k.duration_secs().max(1e-6);
    println!("[ort] tuning:  {:?}", args.tuning);
    println!("[ort] inputs:  {:?}", sep.input_specs);
    println!("[ort] outputs: {:?}", sep.output_specs);
    println!(
        "[ort] session load: {:.1} ms | inference: {:.2} s ({} chunks, RTF={:.3}x)",
        sep.session_load_ms,
        sep.inference_ms / 1000.0,
        sep.chunks,
        rtf,
    );
    if let (Some(r_load), Some(p_load), Some(r_inf), Some(p_inf)) = (
        sep.rss_after_load_mib,
        sep.peak_rss_after_load_mib,
        sep.rss_after_infer_mib,
        sep.peak_rss_after_infer_mib,
    ) {
        println!(
            "[memory] after load: RSS={r_load:.1} MiB (peak {p_load:.1} MiB) | after infer: RSS={r_inf:.1} MiB (peak {p_inf:.1} MiB)"
        );
    }
    println!(
        "[quality] stem-sum reconstruction SNR: {:.2} dB | max abs err: {:.5}",
        sep.reconstruction_snr_db, sep.max_abs_reconstruction_err
    );
    for (idx, name) in STEM_NAMES.iter().enumerate() {
        let rms = sep.stems[idx].rms();
        let out_wav = args.out_dir.join(format!("stem_{name}.wav"));
        write_wav_f32(&out_wav, &sep.stems[idx])?;
        println!(
            "  - stem[{idx}] {name:<6}: RMS={rms:.4} -> {}",
            out_wav.display()
        );
    }

    // 5. Real-time-sized Signalsmith Stretch on all 4 stereo stems simultaneously
    let stretch = stretch_and_mix_stems(&sep.stems, args.speed, args.pitch)?;
    let mix_path = args.out_dir.join("stretched_mix.wav");
    write_wav_f32(&mix_path, &stretch.mix)?;
    let cpu_pct = (stretch.avg_block_us / stretch.block_budget_us) * 100.0;
    println!(
        "[stretch] speed={:.2}x pitch={:+.1}st (drums 0st, vocals formant-comp) -> {} frames ({:.2}s)",
        args.speed,
        args.pitch,
        stretch.mix.frames(),
        stretch.mix.duration_secs()
    );
    println!(
        "[stretch] 4-stem 512-frame block: avg={:.1} us, max={:.1} us vs RT budget={:.1} us ({:.2}% CPU load) -> {}",
        stretch.avg_block_us,
        stretch.max_block_us,
        stretch.block_budget_us,
        cpu_pct,
        mix_path.display()
    );

    if let Some(rss_mib) = read_peak_rss_mib() {
        println!("[memory] peak RSS (VmHWM): {:.1} MiB", rss_mib);
    }

    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("argument error: {msg}");
            std::process::exit(2);
        }
    };
    if let Err(err) = run(args) {
        eprintln!("M0 spike failed: {err}");
        std::process::exit(1);
    }
}
