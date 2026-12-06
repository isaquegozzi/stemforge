//! M0 Risk Spike library: proves end-to-end zero-Python, zero-ffmpeg audio decoding
//! (`symphonia`), resampling (`rubato`), ONNX HTDemucs 4-stem separation (`ort`),
//! and real-time-safe polyphonic time-stretching / pitch-shifting (`stemforge-stretch`).

use audioadapter_buffers::direct::SequentialSliceOfVecs;
use flacenc::component::BitRepr;
use flacenc::error::Verify;
use ort::ep::CPU;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use rubato::{Fft, FixedSync, Resampler};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use stemforge_stretch::{StretchError, Stretcher};
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use thiserror::Error;

pub const MODEL_URL: &str =
    "https://huggingface.co/StemSplitio/htdemucs-onnx/resolve/main/htdemucs_fp16weights.onnx";
pub const MODEL_FILENAME: &str = "htdemucs_fp16weights.onnx";
pub const MODEL_SHA256: &str = "d05c269d0178d2a72ad484b10b11dd370193fc923201c3b27a99f848745db70a";

pub const DEMUCS_SAMPLE_RATE: u32 = 44_100;
pub const DEMUCS_SEGMENT_SAMPLES: usize = 343_980;
pub const DEMUCS_OVERLAP_SAMPLES: usize = DEMUCS_SEGMENT_SAMPLES / 4; // 85_995
pub const DEMUCS_STRIDE_SAMPLES: usize = DEMUCS_SEGMENT_SAMPLES - DEMUCS_OVERLAP_SAMPLES; // 257_985
pub const STEM_NAMES: [&str; 4] = ["drums", "bass", "other", "vocals"];

#[derive(Debug, Error)]
pub enum SpikeError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid argument: {0}")]
    InvalidInput(String),
    #[error("audio decode error: {0}")]
    Decode(String),
    #[error("audio resample error: {0}")]
    Resample(String),
    #[error("WAV encode error: {0}")]
    Wav(#[from] hound::Error),
    #[error("FLAC encode error: {0}")]
    Flac(String),
    #[error("HTTP download error: {0}")]
    Http(String),
    #[error("SHA-256 mismatch: expected {expected}, got {actual}")]
    ChecksumMismatch { expected: String, actual: String },
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("unexpected ONNX tensor shape: {0}")]
    InvalidTensorShape(String),
    #[error("stretcher error: {0}")]
    Stretch(#[from] StretchError),
}

/// Planar stereo PCM buffer (`left.len() == right.len()`).
#[derive(Debug, Clone)]
pub struct StereoBuffer {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

impl StereoBuffer {
    #[must_use]
    pub fn frames(&self) -> usize {
        self.left.len()
    }

    #[must_use]
    pub fn duration_secs(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sample_rate.max(1))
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
}

/// Resolve the default OS cache directory for downloaded ONNX models (never inside the Git repo).
pub fn default_model_cache_dir() -> Result<PathBuf, SpikeError> {
    if let Some(dir) = std::env::var_os("STEMFORGE_MODEL_DIR") {
        return Ok(PathBuf::from(dir));
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        return Ok(PathBuf::from(xdg).join("stemforge").join("models"));
    }
    if let Some(home) = std::env::var_os("HOME") {
        return Ok(PathBuf::from(home)
            .join(".cache")
            .join("stemforge")
            .join("models"));
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        return Ok(PathBuf::from(local).join("stemforge").join("models"));
    }
    Ok(std::env::temp_dir().join("stemforge-models"))
}

/// Pure-Rust audio file decoder using `symphonia` (WAV, FLAC, MP3, OGG/Vorbis, AAC/M4A/ALAC).
pub fn decode_audio_file(path: &Path) -> Result<StereoBuffer, SpikeError> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| SpikeError::Decode(format!("probe failed: {e}")))?;

    let track = format
        .default_track(TrackType::Audio)
        .ok_or_else(|| SpikeError::Decode("no audio track found".to_owned()))?;
    let track_id = track.id;

    let audio_params = match track.codec_params.as_ref() {
        Some(CodecParameters::Audio(params)) => params.clone(),
        _ => {
            return Err(SpikeError::Decode(
                "selected track is not an audio codec".to_owned(),
            ));
        }
    };

    let mut sample_rate = audio_params.sample_rate.unwrap_or(0);
    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
        .map_err(|e| SpikeError::Decode(format!("decoder init failed: {e}")))?;

    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut scratch_planes: Vec<Vec<f32>> = Vec::new();
    let mut decode_error_count = 0usize;
    const MAX_CONSECUTIVE_DECODE_ERRORS: usize = 32;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(SpikeError::Decode(format!("demux error: {err}"))),
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(buf) => {
                decode_error_count = 0;
                buf
            }
            Err(SymphoniaError::DecodeError(msg)) => {
                decode_error_count += 1;
                eprintln!("[symphonia] skipping corrupt packet ({decode_error_count}): {msg}");
                if decode_error_count >= MAX_CONSECUTIVE_DECODE_ERRORS {
                    return Err(SpikeError::Decode(format!(
                        "exceeded {MAX_CONSECUTIVE_DECODE_ERRORS} consecutive decode errors: {msg}"
                    )));
                }
                continue;
            }
            Err(err) => return Err(SpikeError::Decode(format!("decode error: {err}"))),
        };

        if sample_rate == 0 {
            sample_rate = decoded.spec().rate();
        }
        if decoded.frames() == 0 {
            continue;
        }

        decoded.copy_to_vecs_planar::<f32>(&mut scratch_planes);
        match scratch_planes.len() {
            0 => {}
            1 => {
                left.extend_from_slice(&scratch_planes[0]);
                right.extend_from_slice(&scratch_planes[0]);
            }
            2 => {
                left.extend_from_slice(&scratch_planes[0]);
                right.extend_from_slice(&scratch_planes[1]);
            }
            n => {
                // Fold multi-channel (>2ch surround) streams cleanly into stereo rather than dropping channels.
                let frames = scratch_planes[0].len();
                let norm = 1.0_f32 / ((n as f32) * 0.5).sqrt();
                for i in 0..frames {
                    let mut sum_l = 0.0_f32;
                    let mut sum_r = 0.0_f32;
                    for (ch, plane) in scratch_planes.iter().enumerate() {
                        let s = plane.get(i).copied().unwrap_or(0.0);
                        if ch % 2 == 0 {
                            sum_l += s;
                        } else {
                            sum_r += s;
                        }
                    }
                    left.push((sum_l * norm).clamp(-1.0, 1.0));
                    right.push((sum_r * norm).clamp(-1.0, 1.0));
                }
            }
        }
    }

    if sample_rate == 0 || left.is_empty() {
        return Err(SpikeError::Decode(
            "decoded audio stream was empty or missing sample rate".to_owned(),
        ));
    }

    Ok(StereoBuffer {
        sample_rate,
        left,
        right,
    })
}

/// High-quality FFT resampling of stereo planar audio to `target_sr` via `rubato`.
pub fn resample_stereo(input: &StereoBuffer, target_sr: u32) -> Result<StereoBuffer, SpikeError> {
    if input.sample_rate == target_sr {
        return Ok(input.clone());
    }
    if input.frames() == 0 {
        return Ok(StereoBuffer {
            sample_rate: target_sr,
            left: Vec::new(),
            right: Vec::new(),
        });
    }

    let mut resampler = Fft::<f32>::new(
        input.sample_rate as usize,
        target_sr as usize,
        1024,
        2,
        FixedSync::Both,
    )
    .map_err(|e| SpikeError::Resample(e.to_string()))?;

    let in_len = input.frames();
    let needed_out = resampler.process_all_needed_output_len(in_len);

    let in_vecs = vec![input.left.clone(), input.right.clone()];
    let mut out_vecs = vec![vec![0.0_f32; needed_out], vec![0.0_f32; needed_out]];

    let in_adapter = SequentialSliceOfVecs::new(&in_vecs, 2, in_len)
        .map_err(|e| SpikeError::Resample(e.to_string()))?;
    let mut out_adapter = SequentialSliceOfVecs::new_mut(&mut out_vecs, 2, needed_out)
        .map_err(|e| SpikeError::Resample(e.to_string()))?;

    let (_, produced) = resampler
        .process_all_into_buffer(&in_adapter, &mut out_adapter, in_len, None)
        .map_err(|e| SpikeError::Resample(e.to_string()))?;

    out_vecs[0].truncate(produced);
    out_vecs[1].truncate(produced);

    Ok(StereoBuffer {
        sample_rate: target_sr,
        left: out_vecs.remove(0),
        right: out_vecs.remove(0),
    })
}

/// Write planar stereo audio to 32-bit float WAV via `hound`.
pub fn write_wav_f32(path: &Path, audio: &StereoBuffer) -> Result<(), SpikeError> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: audio.sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for (&l, &r) in audio.left.iter().zip(&audio.right) {
        writer.write_sample(l)?;
        writer.write_sample(r)?;
    }
    writer.finalize()?;
    Ok(())
}

/// Write planar stereo audio to 16-bit lossless FLAC via pure-Rust `flacenc`.
pub fn write_flac_i16(path: &Path, audio: &StereoBuffer) -> Result<(), SpikeError> {
    let mut interleaved = Vec::with_capacity(audio.frames() * 2);
    for (&l, &r) in audio.left.iter().zip(&audio.right) {
        interleaved.push((l.clamp(-1.0, 1.0) * 32767.0).round() as i32);
        interleaved.push((r.clamp(-1.0, 1.0) * 32767.0).round() as i32);
    }
    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| SpikeError::Flac(format!("{e:?}")))?;
    let source =
        flacenc::source::MemSource::from_samples(&interleaved, 2, 16, audio.sample_rate as usize);
    let mut stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| SpikeError::Flac(format!("{e:?}")))?;
    // RFC 9639 §8.2: fixed-blocksize FLAC streams must keep min_block_size == max_block_size
    // even when the trailing frame is shorter; `flacenc` 0.5.1 lowers min_block_size on short
    // final frames, which strict decoders (including Symphonia 0.6.1) reject.
    stream
        .stream_info_mut()
        .set_block_sizes(config.block_size, config.block_size)
        .map_err(|e| SpikeError::Flac(format!("{e:?}")))?;
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| SpikeError::Flac(format!("{e:?}")))?;
    fs::write(path, sink.as_slice())?;
    Ok(())
}

/// Deterministic 120 BPM synthetic 4-part stereo musical track (drums + bass + harmonic pad + vocal lead).
/// Used for offline tests and spike benchmarks with zero copyrighted audio assets.
#[must_use]
pub fn generate_synthetic_song(sample_rate: u32, duration_secs: f64) -> StereoBuffer {
    let frames = (f64::from(sample_rate) * duration_secs).round() as usize;
    let sr = f64::from(sample_rate);
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);

    // 4-chord progression (C -> G -> Am -> F), 1 chord every 2 seconds (4 beats @ 120 BPM)
    let bass_hz = [65.406_f64, 48.999, 55.000, 43.654];
    let chords: [[f64; 3]; 4] = [
        [261.626, 329.628, 391.995], // C major
        [195.998, 246.942, 293.665], // G major
        [220.000, 261.626, 329.628], // A minor
        [174.614, 220.000, 261.626], // F major
    ];
    let melody_hz = [
        523.251_f64,
        659.255,
        783.991,
        659.255,
        587.330,
        783.991,
        659.255,
        523.251,
    ];

    // Deterministic LCG PRNG for snare/hi-hat noise bursts
    let mut rng_state: u64 = 0x5EED_F0E9_2026_u64;
    let mut next_noise = || -> f64 {
        rng_state = rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((rng_state >> 33) as u32) as f64 / (u32::MAX as f64 / 2.0);
        bits - 1.0
    };

    for i in 0..frames {
        let t = i as f64 / sr;
        let beat_f = t * 2.0; // 120 BPM = 2 beats/sec
        let beat_idx = beat_f.floor() as usize;
        let beat_phase = beat_f.fract() * 0.5; // seconds since last beat
        let chord_idx = (beat_idx / 4) % chords.len();
        let mel_idx = (beat_idx / 2) % melody_hz.len();

        // 1. Drums: kick on every beat + snare burst on beats 1 & 3 + eighth hi-hat
        let kick_env = (-24.0 * beat_phase).exp();
        let kick_freq = 48.0 + 95.0 * (-35.0 * beat_phase).exp();
        let kick = 0.28 * kick_env * (std::f64::consts::TAU * kick_freq * beat_phase).sin();

        let noise = next_noise();
        let snare = if beat_idx % 2 == 1 {
            0.16 * (-32.0 * beat_phase).exp() * noise
        } else {
            0.0
        };
        let eighth_phase = (beat_f * 2.0).fract() * 0.25;
        let hat = 0.05 * (-75.0 * eighth_phase).exp() * noise;
        let drums = kick + snare + hat;

        // 2. Bass: fundamental + warm 2nd harmonic
        let b_f = bass_hz[chord_idx];
        let bass = 0.22 * (std::f64::consts::TAU * b_f * t).sin()
            + 0.06 * (std::f64::consts::TAU * 2.0 * b_f * t).sin();

        // 3. Harmonic pad ("other"): gentle stereo-spread triad
        let triad = chords[chord_idx];
        let pad_l = 0.075
            * ((std::f64::consts::TAU * triad[0] * t).sin()
                + (std::f64::consts::TAU * triad[1] * t).sin()
                + (std::f64::consts::TAU * triad[2] * 1.001 * t).sin());
        let pad_r = 0.075
            * ((std::f64::consts::TAU * triad[0] * 0.999 * t).sin()
                + (std::f64::consts::TAU * triad[1] * t).sin()
                + (std::f64::consts::TAU * triad[2] * t).sin());

        // 4. Vocal-range melody with natural 5.5 Hz vibrato & harmonics
        let v_f = melody_hz[mel_idx];
        let vib = 1.0 + 0.008 * (std::f64::consts::TAU * 5.5 * t).sin();
        let note_env = (1.0 - (-25.0 * ((beat_f % 2.0) * 0.5)).exp()).min(1.0);
        let vocal = note_env
            * (0.14 * (std::f64::consts::TAU * v_f * vib * t).sin()
                + 0.05 * (std::f64::consts::TAU * 2.0 * v_f * vib * t).sin()
                + 0.02 * (std::f64::consts::TAU * 3.0 * v_f * vib * t).sin());

        let l = (drums + bass + pad_l + vocal * 0.95).clamp(-0.98, 0.98) as f32;
        let r = (drums + bass + pad_r + vocal * 1.05).clamp(-0.98, 0.98) as f32;
        left.push(l);
        right.push(r);
    }

    StereoBuffer {
        sample_rate,
        left,
        right,
    }
}

/// Build quarter-segment linear overlap-add window matching `StemSplit/demucs-onnx`.
#[must_use]
pub fn build_ola_window(segment_len: usize, overlap: usize) -> Vec<f32> {
    let mut win = vec![1.0_f32; segment_len];
    if overlap == 0 || overlap * 2 > segment_len {
        return win;
    }
    let denom = overlap as f32;
    for i in 0..overlap {
        let ramp = (i as f32 + 0.5) / denom;
        win[i] = ramp;
        win[segment_len - 1 - i] = ramp;
    }
    win
}

/// Chunk planar stereo audio into overlapping segments, execute `infer_chunk` on each
/// planar `[2 * segment_len]` block (returning `[4 * 2 * segment_len]` stems), and
/// overlap-add the separated stems back to the exact original length.
pub fn run_chunked_ola<F>(
    input: &StereoBuffer,
    segment_len: usize,
    overlap: usize,
    mut infer_chunk: F,
) -> Result<([StereoBuffer; 4], usize), SpikeError>
where
    F: FnMut(&[f32], usize, usize) -> Result<Vec<f32>, SpikeError>,
{
    if input.left.len() != input.right.len() {
        return Err(SpikeError::InvalidInput(
            "stereo buffer left/right channel length mismatch".to_owned(),
        ));
    }
    if segment_len == 0 || overlap >= segment_len {
        return Err(SpikeError::InvalidInput(format!(
            "invalid OLA geometry: segment_len={segment_len}, overlap={overlap}"
        )));
    }
    let total = input.frames();
    if total == 0 {
        let empty = StereoBuffer {
            sample_rate: input.sample_rate,
            left: Vec::new(),
            right: Vec::new(),
        };
        return Ok(([empty.clone(), empty.clone(), empty.clone(), empty], 0));
    }

    let stride = segment_len.saturating_sub(overlap).max(1);
    let window = build_ola_window(segment_len, overlap);

    let mut offsets = Vec::new();
    let mut pos = 0usize;
    loop {
        offsets.push(pos);
        if pos + segment_len >= total {
            break;
        }
        pos += stride;
    }
    let total_chunks = offsets.len();

    let mut out_l = [
        vec![0.0_f32; total],
        vec![0.0_f32; total],
        vec![0.0_f32; total],
        vec![0.0_f32; total],
    ];
    let mut out_r = [
        vec![0.0_f32; total],
        vec![0.0_f32; total],
        vec![0.0_f32; total],
        vec![0.0_f32; total],
    ];
    let mut weight = vec![0.0_f32; total];
    let mut chunk_in = vec![0.0_f32; 2 * segment_len];

    for (chunk_idx, &offset) in offsets.iter().enumerate() {
        let clen = (total - offset).min(segment_len);
        chunk_in.fill(0.0);
        chunk_in[..clen].copy_from_slice(&input.left[offset..offset + clen]);
        chunk_in[segment_len..segment_len + clen]
            .copy_from_slice(&input.right[offset..offset + clen]);

        let stems_flat = infer_chunk(&chunk_in, chunk_idx, total_chunks)?;
        let expected_len = 4 * 2 * segment_len;
        if stems_flat.len() != expected_len {
            return Err(SpikeError::InvalidTensorShape(format!(
                "expected {expected_len} floats ([1, 4, 2, {segment_len}]), got {}",
                stems_flat.len()
            )));
        }

        for i in 0..clen {
            let w = window[i];
            let dst = offset + i;
            weight[dst] += w;
            for stem_idx in 0..4 {
                let base_l = (stem_idx * 2) * segment_len;
                let base_r = (stem_idx * 2 + 1) * segment_len;
                out_l[stem_idx][dst] += stems_flat[base_l + i] * w;
                out_r[stem_idx][dst] += stems_flat[base_r + i] * w;
            }
        }
    }

    for i in 0..total {
        let inv_w = 1.0 / weight[i].max(1e-8);
        for stem_idx in 0..4 {
            out_l[stem_idx][i] *= inv_w;
            out_r[stem_idx][i] *= inv_w;
        }
    }

    let [l0, l1, l2, l3] = out_l;
    let [r0, r1, r2, r3] = out_r;
    let sr = input.sample_rate;
    Ok((
        [
            StereoBuffer {
                sample_rate: sr,
                left: l0,
                right: r0,
            },
            StereoBuffer {
                sample_rate: sr,
                left: l1,
                right: r1,
            },
            StereoBuffer {
                sample_rate: sr,
                left: l2,
                right: r2,
            },
            StereoBuffer {
                sample_rate: sr,
                left: l3,
                right: r3,
            },
        ],
        total_chunks,
    ))
}

fn sha256_file(path: &Path) -> Result<String, SpikeError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Download `htdemucs_fp16weights.onnx` on first run into `cache_dir` with SHA-256 verification.
pub fn ensure_model_downloaded(cache_dir: &Path) -> Result<(PathBuf, bool), SpikeError> {
    fs::create_dir_all(cache_dir)?;
    let model_path = cache_dir.join(MODEL_FILENAME);
    if model_path.exists() {
        let actual = sha256_file(&model_path)?;
        if actual == MODEL_SHA256 {
            return Ok((model_path, false));
        }
        eprintln!("[model] cached file checksum mismatch ({actual}), re-downloading fresh copy...");
        let _ = fs::remove_file(&model_path);
    }

    let part_path = cache_dir.join(format!("{MODEL_FILENAME}.{}.part", std::process::id()));
    eprintln!("[model] downloading {MODEL_URL} ...");
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(30)))
        .build()
        .into();
    let response = agent
        .get(MODEL_URL)
        .call()
        .map_err(|e| SpikeError::Http(e.to_string()))?;

    let total_bytes: Option<u64> = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok());

    let mut reader = response.into_body().into_reader();
    let mut writer = BufWriter::new(File::create(&part_path)?);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_pct: u64 = 0;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n])?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;

        if let Some(total) = total_bytes {
            let pct = (downloaded * 100) / total.max(1);
            if pct >= last_pct + 10 || downloaded == total {
                eprintln!(
                    "[model] progress: {:3}% ({:.1} / {:.1} MiB)",
                    pct,
                    downloaded as f64 / (1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0)
                );
                last_pct = pct;
            }
        }
    }
    writer.flush()?;
    drop(writer);

    let actual = hex_lower(&hasher.finalize());
    if actual != MODEL_SHA256 {
        let _ = fs::remove_file(&part_path);
        return Err(SpikeError::ChecksumMismatch {
            expected: MODEL_SHA256.to_owned(),
            actual,
        });
    }

    fs::rename(&part_path, &model_path)?;
    Ok((model_path, true))
}

#[derive(Debug, Clone)]
pub struct OrtTuning {
    pub intra_threads: usize,
    pub opt_level: u8,
    pub use_arena: bool,
    pub mem_pattern: bool,
    pub prepacking: bool,
    pub disable_optimizers: Option<String>,
}

impl Default for OrtTuning {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(4);
        // Physical cores (~logical/2 on SMT CPUs) avoid hyperthread thrashing.
        // Disabling ConstantFolding avoids a ~6 GiB session-load RAM explosion on
        // htdemucs_fp16weights.onnx; arena + mem_pattern runs ~2.9s/chunk at ~1.8 GiB peak
        // (1 chunk ~1.0 GiB; use use_arena=false for ~1.3 GiB Low-RAM mode).
        Self {
            intra_threads: (cores / 2).clamp(1, 8),
            opt_level: 3,
            use_arena: true,
            mem_pattern: true,
            prepacking: true,
            disable_optimizers: Some("ConstantFolding".to_owned()),
        }
    }
}

#[derive(Debug)]
pub struct SeparationReport {
    pub stems: [StereoBuffer; 4],
    pub session_load_ms: f64,
    pub inference_ms: f64,
    pub chunks: usize,
    pub input_specs: Vec<String>,
    pub output_specs: Vec<String>,
    pub reconstruction_snr_db: f64,
    pub max_abs_reconstruction_err: f32,
    pub rss_after_load_mib: Option<f64>,
    pub peak_rss_after_load_mib: Option<f64>,
    pub rss_after_infer_mib: Option<f64>,
    pub peak_rss_after_infer_mib: Option<f64>,
}

/// Run real HTDemucs 4-stem ONNX inference via `ort` (CPU Execution Provider).
pub fn separate_stems_onnx(
    model_path: &Path,
    audio_44k: &StereoBuffer,
    tuning: OrtTuning,
) -> Result<SeparationReport, SpikeError> {
    if audio_44k.sample_rate != DEMUCS_SAMPLE_RATE {
        return Err(SpikeError::Resample(format!(
            "HTDemucs requires {} Hz audio, got {} Hz",
            DEMUCS_SAMPLE_RATE, audio_44k.sample_rate
        )));
    }

    let opt = match tuning.opt_level {
        0 => GraphOptimizationLevel::Disable,
        1 => GraphOptimizationLevel::Level1,
        2 => GraphOptimizationLevel::Level2,
        _ => GraphOptimizationLevel::Level3,
    };

    let t_load = Instant::now();
    let env = ort::init()
        .with_name("stemforge-m0")
        .build()
        .map_err(|e| SpikeError::Ort(e.to_string()))?;
    let mut builder = Session::builder(&env)
        .map_err(|e| SpikeError::Ort(e.to_string()))?
        .with_execution_providers([CPU::default()
            .with_arena_allocator(tuning.use_arena)
            .build()])
        .map_err(|e| SpikeError::Ort(e.to_string()))?
        .with_optimization_level(opt)
        .map_err(|e| SpikeError::Ort(e.to_string()))?
        .with_memory_pattern(tuning.mem_pattern)
        .map_err(|e| SpikeError::Ort(e.to_string()))?
        .with_config_entry(
            "session.disable_prepacking",
            if tuning.prepacking { "0" } else { "1" },
        )
        .map_err(|e| SpikeError::Ort(e.to_string()))?
        .with_intra_threads(tuning.intra_threads.max(1))
        .map_err(|e| SpikeError::Ort(e.to_string()))?
        .with_inter_threads(1)
        .map_err(|e| SpikeError::Ort(e.to_string()))?;
    if let Some(disabled) = tuning.disable_optimizers.as_deref()
        && !disabled.is_empty()
    {
        builder = builder
            .with_config_entry("optimization.disable_specified_optimizers", disabled)
            .map_err(|e| SpikeError::Ort(e.to_string()))?;
    }
    let mut session = builder
        .commit_from_file(model_path)
        .map_err(|e| SpikeError::Ort(e.to_string()))?;
    let session_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let rss_after_load_mib = read_current_rss_mib();
    let peak_rss_after_load_mib = read_peak_rss_mib();

    let input_specs: Vec<String> = session
        .inputs()
        .iter()
        .map(|i| format!("{}: {}", i.name(), i.dtype()))
        .collect();
    let output_specs: Vec<String> = session
        .outputs()
        .iter()
        .map(|o| format!("{}: {}", o.name(), o.dtype()))
        .collect();

    let t_infer = Instant::now();
    let (stems, chunks) = run_chunked_ola(
        audio_44k,
        DEMUCS_SEGMENT_SAMPLES,
        DEMUCS_OVERLAP_SAMPLES,
        |chunk_in, idx, total| {
            let t_chunk = Instant::now();
            let tensor =
                TensorRef::from_array_view(([1usize, 2, DEMUCS_SEGMENT_SAMPLES], chunk_in))
                    .map_err(|e| SpikeError::Ort(e.to_string()))?;
            let outputs = session
                .run(ort::inputs![tensor])
                .map_err(|e| SpikeError::Ort(e.to_string()))?;
            if outputs.len() == 0 {
                return Err(SpikeError::InvalidTensorShape(
                    "ONNX model returned zero outputs".to_owned(),
                ));
            }
            let (shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| SpikeError::Ort(e.to_string()))?;
            let dims: &[i64] = shape;
            if dims != [1, 4, 2, DEMUCS_SEGMENT_SAMPLES as i64] {
                return Err(SpikeError::InvalidTensorShape(format!(
                    "expected [1, 4, 2, {}], got {:?}",
                    DEMUCS_SEGMENT_SAMPLES, dims
                )));
            }
            eprintln!(
                "[onnx] chunk {}/{} finished in {:.2} s",
                idx + 1,
                total,
                t_chunk.elapsed().as_secs_f64()
            );
            Ok(data.to_vec())
        },
    )?;
    let inference_ms = t_infer.elapsed().as_secs_f64() * 1000.0;
    let rss_after_infer_mib = read_current_rss_mib();
    let peak_rss_after_infer_mib = read_peak_rss_mib();

    // Reconstruction quality: compare sum(drums + bass + other + vocals) against original input
    let mut sig_energy = 0.0_f64;
    let mut err_energy = 0.0_f64;
    let mut max_err = 0.0_f32;
    for i in 0..audio_44k.frames() {
        let sum_l = stems[0].left[i] + stems[1].left[i] + stems[2].left[i] + stems[3].left[i];
        let sum_r = stems[0].right[i] + stems[1].right[i] + stems[2].right[i] + stems[3].right[i];
        let dl = sum_l - audio_44k.left[i];
        let dr = sum_r - audio_44k.right[i];
        sig_energy += f64::from(audio_44k.left[i]).powi(2) + f64::from(audio_44k.right[i]).powi(2);
        err_energy += f64::from(dl).powi(2) + f64::from(dr).powi(2);
        max_err = max_err.max(dl.abs()).max(dr.abs());
    }
    let reconstruction_snr_db = if err_energy > 1e-18 {
        10.0 * (sig_energy / err_energy).log10()
    } else {
        120.0
    };

    Ok(SeparationReport {
        stems,
        session_load_ms,
        inference_ms,
        chunks,
        input_specs,
        output_specs,
        reconstruction_snr_db,
        max_abs_reconstruction_err: max_err,
        rss_after_load_mib,
        peak_rss_after_load_mib,
        rss_after_infer_mib,
        peak_rss_after_infer_mib,
    })
}

#[derive(Debug)]
pub struct StretchReport {
    pub stretched_stems: [StereoBuffer; 4],
    pub mix: StereoBuffer,
    pub block_count: usize,
    pub avg_block_us: f64,
    pub max_block_us: f64,
    pub block_budget_us: f64,
}

/// Stretch & pitch-shift all 4 stereo stems simultaneously in 512-frame RT-sized blocks,
/// keeping drums un-transposed (`0 st`) and vocals formant-compensated.
pub fn stretch_and_mix_stems(
    stems: &[StereoBuffer; 4],
    speed: f64,
    pitch_semitones: f32,
) -> Result<StretchReport, SpikeError> {
    if !speed.is_finite() || !(0.5..=1.5).contains(&speed) {
        return Err(SpikeError::InvalidInput(format!(
            "speed must be finite and within 0.5..=1.5, got {speed}"
        )));
    }
    if !pitch_semitones.is_finite() || !(-6.0..=6.0).contains(&pitch_semitones) {
        return Err(SpikeError::InvalidInput(format!(
            "pitch_semitones must be finite and within -6.0..=6.0, got {pitch_semitones}"
        )));
    }
    let sr = stems[0].sample_rate;
    let in_frames_total = stems[0].frames();
    for (idx, stem) in stems.iter().enumerate() {
        if stem.left.len() != stem.right.len()
            || stem.frames() != in_frames_total
            || stem.sample_rate != sr
        {
            return Err(SpikeError::InvalidInput(format!(
                "stem[{idx}] has mismatched sample rate or channel lengths"
            )));
        }
    }
    let sr_f = sr as f32;
    let out_frames_total = ((in_frames_total as f64) / speed).round() as usize;

    let mut stretchers = [
        Stretcher::preset_default(2, sr_f, true, Some(100))?,
        Stretcher::preset_default(2, sr_f, true, Some(101))?,
        Stretcher::preset_default(2, sr_f, true, Some(102))?,
        Stretcher::preset_default(2, sr_f, true, Some(103))?,
    ];

    // Drums: time-stretch only (0 semitones)
    stretchers[0].set_transpose_semitones(0.0, 0.0);
    // Bass & Other: pitch shift
    stretchers[1].set_transpose_semitones(pitch_semitones, 8000.0 / sr_f);
    stretchers[2].set_transpose_semitones(pitch_semitones, 8000.0 / sr_f);
    // Vocals: pitch shift + natural formant preservation (normalized base freq!)
    stretchers[3].set_transpose_semitones(pitch_semitones, 8000.0 / sr_f);
    stretchers[3].set_formant_semitones(0.0, true);
    stretchers[3].set_formant_base_hz(220.0, sr_f);

    let block_out = 512usize;
    let mut out_l = [
        Vec::with_capacity(out_frames_total),
        Vec::with_capacity(out_frames_total),
        Vec::with_capacity(out_frames_total),
        Vec::with_capacity(out_frames_total),
    ];
    let mut out_r = [
        Vec::with_capacity(out_frames_total),
        Vec::with_capacity(out_frames_total),
        Vec::with_capacity(out_frames_total),
        Vec::with_capacity(out_frames_total),
    ];
    let mut mix_l = Vec::with_capacity(out_frames_total);
    let mut mix_r = Vec::with_capacity(out_frames_total);

    let mut tmp_l = vec![0.0_f32; block_out];
    let mut tmp_r = vec![0.0_f32; block_out];
    let mut sum_l = vec![0.0_f32; block_out];
    let mut sum_r = vec![0.0_f32; block_out];

    let mut src_pos_f = 0.0_f64;
    let mut src_pos_i = 0usize;
    let mut produced = 0usize;
    let mut block_count = 0usize;
    let mut total_us = 0.0_f64;
    let mut max_us = 0.0_f64;

    while produced < out_frames_total {
        let chunk_out = block_out.min(out_frames_total - produced);
        src_pos_f += (chunk_out as f64) * speed;
        let target_i = (src_pos_f.round() as usize).min(in_frames_total);
        let chunk_in = target_i.saturating_sub(src_pos_i);

        let t_block = Instant::now();
        sum_l[..chunk_out].fill(0.0);
        sum_r[..chunk_out].fill(0.0);

        for s in 0..4 {
            stretchers[s].process_stereo_planar(
                &stems[s].left[src_pos_i..src_pos_i + chunk_in],
                &stems[s].right[src_pos_i..src_pos_i + chunk_in],
                &mut tmp_l[..chunk_out],
                &mut tmp_r[..chunk_out],
            )?;
            out_l[s].extend_from_slice(&tmp_l[..chunk_out]);
            out_r[s].extend_from_slice(&tmp_r[..chunk_out]);
            for i in 0..chunk_out {
                sum_l[i] += tmp_l[i];
                sum_r[i] += tmp_r[i];
            }
        }
        let elapsed_us = t_block.elapsed().as_secs_f64() * 1_000_000.0;
        total_us += elapsed_us;
        max_us = max_us.max(elapsed_us);
        block_count += 1;

        mix_l.extend_from_slice(&sum_l[..chunk_out]);
        mix_r.extend_from_slice(&sum_r[..chunk_out]);
        src_pos_i += chunk_in;
        produced += chunk_out;
    }

    let [l0, l1, l2, l3] = out_l;
    let [r0, r1, r2, r3] = out_r;
    let block_budget_us = (block_out as f64 / f64::from(sr)) * 1_000_000.0;

    Ok(StretchReport {
        stretched_stems: [
            StereoBuffer {
                sample_rate: sr,
                left: l0,
                right: r0,
            },
            StereoBuffer {
                sample_rate: sr,
                left: l1,
                right: r1,
            },
            StereoBuffer {
                sample_rate: sr,
                left: l2,
                right: r2,
            },
            StereoBuffer {
                sample_rate: sr,
                left: l3,
                right: r3,
            },
        ],
        mix: StereoBuffer {
            sample_rate: sr,
            left: mix_l,
            right: mix_r,
        },
        block_count,
        avg_block_us: total_us / (block_count.max(1) as f64),
        max_block_us: max_us,
        block_budget_us,
    })
}

/// Read current resident set size (VmRSS) in MiB on Linux (`/proc/self/status`).
#[must_use]
pub fn read_current_rss_mib() -> Option<f64> {
    read_proc_status_mib("VmRSS:")
}

/// Read peak resident set size (VmHWM) in MiB on Linux (`/proc/self/status`).
#[must_use]
pub fn read_peak_rss_mib() -> Option<f64> {
    read_proc_status_mib("VmHWM:")
}

#[must_use]
fn read_proc_status_mib(prefix: &str) -> Option<f64> {
    #[cfg(target_os = "linux")]
    {
        let content = fs::read_to_string("/proc/self/status").ok()?;
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix(prefix) {
                let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb / 1024.0);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = prefix;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        std::env::temp_dir().join(format!("stemforge-m0-{tag}-{}-{nanos}", std::process::id()))
    }

    fn estimate_freq_goertzel(samples: &[f32], sr: f64, f_min: f64, f_max: f64) -> f64 {
        let n = samples.len();
        let windowed: Vec<f64> = samples
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let w = 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos());
                f64::from(x) * w
            })
            .collect();
        let mag = |freq: f64| -> f64 {
            let omega = std::f64::consts::TAU * freq / sr;
            let coeff = 2.0 * omega.cos();
            let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
            for &x in &windowed {
                let s0 = x + coeff * s1 - s2;
                s2 = s1;
                s1 = s0;
            }
            (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt()
        };
        let mut best_f = f_min;
        let mut best_m = -1.0_f64;
        let mut f = f_min;
        while f <= f_max {
            let m = mag(f);
            if m > best_m {
                best_m = m;
                best_f = f;
            }
            f += 0.25;
        }
        best_f
    }

    #[test]
    fn synthetic_wav_and_flac_decode_via_symphonia_and_resample_48k_to_44k1() {
        let dir = unique_temp_dir("decode-resample");
        fs::create_dir_all(&dir).unwrap();

        // Pure 440 Hz stereo sine at 48 kHz (1.0 s)
        let sr = 48_000u32;
        let frames = 48_000usize;
        let left: Vec<f32> = (0..frames)
            .map(|i| (std::f64::consts::TAU * 440.0 * i as f64 / f64::from(sr)).sin() as f32 * 0.7)
            .collect();
        let right: Vec<f32> = left.iter().map(|&v| v * 0.5).collect();
        let orig = StereoBuffer {
            sample_rate: sr,
            left,
            right,
        };

        let wav_path = dir.join("tone.wav");
        let flac_path = dir.join("tone.flac");
        write_wav_f32(&wav_path, &orig).unwrap();
        write_flac_i16(&flac_path, &orig).unwrap();

        for (label, path) in [("wav", &wav_path), ("flac", &flac_path)] {
            let decoded =
                decode_audio_file(path).unwrap_or_else(|e| panic!("{label} decode failed: {e}"));
            assert_eq!(decoded.sample_rate, 48_000, "{label}: sample rate mismatch");
            assert_eq!(decoded.frames(), frames, "{label}: frame count mismatch");

            // Sample-level fidelity on BOTH L and R channels (16-bit FLAC tol < 1e-4, f32 WAV < 1e-6)
            let tol = if label == "wav" { 1e-6 } else { 1e-4 };
            let max_err_l = decoded
                .left
                .iter()
                .zip(&orig.left)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_err_r = decoded
                .right
                .iter()
                .zip(&orig.right)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err_l < tol && max_err_r < tol,
                "{label}: sample fidelity failed (max_err_l={max_err_l}, max_err_r={max_err_r})"
            );

            let resampled = resample_stereo(&decoded, DEMUCS_SAMPLE_RATE).unwrap();
            assert_eq!(resampled.sample_rate, DEMUCS_SAMPLE_RATE);
            assert!(
                resampled.frames().abs_diff(44_100) < 64,
                "{label}: unexpected resampled frame count {}",
                resampled.frames()
            );

            for (ch_name, ch_buf) in [("L", &resampled.left), ("R", &resampled.right)] {
                let freq = estimate_freq_goertzel(
                    &ch_buf[4_096..20_480],
                    f64::from(DEMUCS_SAMPLE_RATE),
                    420.0,
                    460.0,
                );
                let cents = 1200.0 * (freq / 440.0).log2().abs();
                assert!(
                    cents < 2.0,
                    "{label}/{ch_name}: resampled pitch drifted to {freq:.2} Hz ({cents:.2} cents)"
                );
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn chunked_overlap_add_preserves_individual_stems_across_1_and_3_chunks() {
        let weights = [0.10_f32, 0.25, 0.35, 0.30];

        // Cover single-chunk (< 7.8s) AND 3-chunk middle-overlap (> 14s) geometries
        for (duration_secs, expected_chunks) in [(4.0_f64, 1usize), (15.0_f64, 3usize)] {
            let song = generate_synthetic_song(DEMUCS_SAMPLE_RATE, duration_secs);
            let (stems, chunks) = run_chunked_ola(
                &song,
                DEMUCS_SEGMENT_SAMPLES,
                DEMUCS_OVERLAP_SAMPLES,
                |chunk_in, _, _| {
                    let mut out = vec![0.0_f32; 4 * 2 * DEMUCS_SEGMENT_SAMPLES];
                    for (stem_idx, &w) in weights.iter().enumerate() {
                        let dst_start = stem_idx * 2 * DEMUCS_SEGMENT_SAMPLES;
                        for j in 0..(2 * DEMUCS_SEGMENT_SAMPLES) {
                            out[dst_start + j] = chunk_in[j] * w;
                        }
                    }
                    Ok(out)
                },
            )
            .unwrap();

            assert_eq!(
                chunks, expected_chunks,
                "duration={duration_secs}s chunk count"
            );
            let mut max_stem_err = 0.0_f32;
            for (stem_idx, &w) in weights.iter().enumerate() {
                for i in 0..song.frames() {
                    max_stem_err = max_stem_err
                        .max((stems[stem_idx].left[i] - song.left[i] * w).abs())
                        .max((stems[stem_idx].right[i] - song.right[i] * w).abs());
                }
            }
            assert!(
                max_stem_err < 1e-6,
                "duration={duration_secs}s per-stem OLA error exceeded tolerance: {max_stem_err}"
            );
        }
    }

    #[test]
    fn stretch_and_mix_stems_keeps_drums_untransposed_shifts_harmonics_and_matches_exact_sum() {
        let sr = DEMUCS_SAMPLE_RATE;
        let frames = (sr as usize) * 2;
        let make_sine = |hz: f64| -> StereoBuffer {
            let left: Vec<f32> = (0..frames)
                .map(|i| {
                    (std::f64::consts::TAU * hz * i as f64 / f64::from(sr)).sin() as f32 * 0.25
                })
                .collect();
            StereoBuffer {
                sample_rate: sr,
                right: left.clone(),
                left,
            }
        };

        // Give each stem a distinct pure pitch so we can verify per-stem transposition policy!
        let stems = [
            make_sine(440.0),  // drums: must stay at 440 Hz (0 st)
            make_sine(220.0),  // bass: must shift -2 st -> 196.0 Hz
            make_sine(330.0),  // other: must shift -2 st -> 293.66 Hz
            make_sine(523.25), // vocals: must shift -2 st -> 466.16 Hz
        ];

        let report = stretch_and_mix_stems(&stems, 0.80, -2.0).unwrap();
        let win_start = report.mix.frames() / 2;
        let win_end = win_start + 16_384;

        let drums_hz = estimate_freq_goertzel(
            &report.stretched_stems[0].left[win_start..win_end],
            f64::from(sr),
            350.0,
            500.0,
        );
        let other_hz = estimate_freq_goertzel(
            &report.stretched_stems[2].left[win_start..win_end],
            f64::from(sr),
            240.0,
            360.0,
        );
        assert!(
            1200.0 * (drums_hz / 440.0).log2().abs() < 10.0,
            "drums must remain untransposed at 440 Hz, got {drums_hz:.2} Hz"
        );
        let expected_other_hz = 330.0 * 2.0_f64.powf(-2.0 / 12.0);
        assert!(
            1200.0 * (other_hz / expected_other_hz).log2().abs() < 10.0,
            "harmonic stem must shift -2 st to {expected_other_hz:.2} Hz, got {other_hz:.2} Hz"
        );

        // Verify mix == exact sum of the 4 stretched stems
        let mut max_sum_err = 0.0_f32;
        for i in 0..report.mix.frames() {
            let sum_l = report
                .stretched_stems
                .iter()
                .map(|s| s.left[i])
                .sum::<f32>();
            let sum_r = report
                .stretched_stems
                .iter()
                .map(|s| s.right[i])
                .sum::<f32>();
            max_sum_err = max_sum_err
                .max((sum_l - report.mix.left[i]).abs())
                .max((sum_r - report.mix.right[i]).abs());
        }
        assert!(max_sum_err < 1e-6, "mix sum mismatch: {max_sum_err}");
    }
}
