//! Pure-Rust audio decoding (`symphonia`) and WAV/FLAC encoding (`hound`, `flacenc`).

use flacenc::component::BitRepr;
use flacenc::error::Verify;
use std::f32::consts::FRAC_1_SQRT_2;
use std::fs::{self, File};
use std::path::Path;
use stemforge_core::{AudioDecoder, AudioEncoder, CoreError, ExportFormat, StereoBuffer};
use symphonia::core::audio::{ChannelLabel, Channels, Position};
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

/// Maximum consecutive packet decode errors tolerated before aborting decode.
pub const MAX_CONSECUTIVE_DECODE_ERRORS: usize = 32;
/// Maximum consecutive demuxer reset requests tolerated before aborting decode.
pub const MAX_CONSECUTIVE_RESET_ERRORS: usize = 32;

/// Pure-Rust multi-format audio decoder backed by `symphonia 0.6.1`.
///
/// Supports WAV, FLAC, MP3, OGG/Vorbis, AAC/M4A, and ALAC with automatic
/// mono-to-stereo duplication and ITU-R BS.775-1 surround-to-stereo downmixing.
#[derive(Debug, Default, Clone, Copy)]
pub struct SymphoniaDecoder;

impl SymphoniaDecoder {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl AudioDecoder for SymphoniaDecoder {
    fn decode_file(&self, path: &Path) -> Result<StereoBuffer, CoreError> {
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
            .map_err(|e| CoreError::Decode(format!("probe failed: {e}")))?;

        let track = format
            .default_track(TrackType::Audio)
            .ok_or_else(|| CoreError::Decode("no audio track found".to_owned()))?;
        let track_id = track.id;

        let audio_params = match track.codec_params.as_ref() {
            Some(CodecParameters::Audio(params)) => params.clone(),
            _ => {
                return Err(CoreError::Decode(
                    "selected track is not an audio codec".to_owned(),
                ));
            }
        };

        let mut sample_rate = audio_params.sample_rate.unwrap_or(0);
        let mut decoder = symphonia::default::get_codecs()
            .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
            .map_err(|e| CoreError::Decode(format!("decoder init failed: {e}")))?;

        let mut left = Vec::new();
        let mut right = Vec::new();
        let mut scratch_planes: Vec<Vec<f32>> = Vec::new();
        let mut weights_scratch: Vec<(f32, f32)> = Vec::new();
        let mut decode_error_count = 0usize;
        let mut reset_error_count = 0usize;

        loop {
            let packet = match format.next_packet() {
                Ok(Some(packet)) => {
                    reset_error_count = 0;
                    packet
                }
                Ok(None) => break,
                Err(SymphoniaError::ResetRequired) => {
                    reset_error_count += 1;
                    if reset_error_count >= MAX_CONSECUTIVE_RESET_ERRORS {
                        return Err(CoreError::Decode(format!(
                            "exceeded {MAX_CONSECUTIVE_RESET_ERRORS} consecutive demuxer resets"
                        )));
                    }
                    decoder.reset();
                    continue;
                }
                Err(err) => return Err(CoreError::Decode(format!("demux error: {err}"))),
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
                    eprintln!(
                        "[symphonia] skipping corrupt packet ({decode_error_count}/{MAX_CONSECUTIVE_DECODE_ERRORS}): {msg}"
                    );
                    if decode_error_count >= MAX_CONSECUTIVE_DECODE_ERRORS {
                        return Err(CoreError::Decode(format!(
                            "exceeded {MAX_CONSECUTIVE_DECODE_ERRORS} consecutive decode errors: {msg}"
                        )));
                    }
                    continue;
                }
                Err(err) => return Err(CoreError::Decode(format!("decode error: {err}"))),
            };

            let spec = decoded.spec().clone();
            if sample_rate == 0 {
                sample_rate = spec.rate();
            }
            if decoded.frames() == 0 {
                continue;
            }

            decoded.copy_to_vecs_planar::<f32>(&mut scratch_planes);
            match scratch_planes.as_slice() {
                [] => {}
                [mono] => {
                    left.reserve(mono.len());
                    right.reserve(mono.len());
                    for &s in mono {
                        let clean = sanitize_sample(s);
                        left.push(clean);
                        right.push(clean);
                    }
                }
                [ch_l, ch_r] => {
                    let frames = ch_l.len().min(ch_r.len());
                    left.reserve(frames);
                    right.reserve(frames);
                    for (&l, &r) in ch_l[..frames].iter().zip(&ch_r[..frames]) {
                        left.push(sanitize_sample(l));
                        right.push(sanitize_sample(r));
                    }
                }
                planes => {
                    let frames = planes.iter().map(Vec::len).min().unwrap_or(0);
                    compute_downmix_weights(spec.channels(), planes.len(), &mut weights_scratch);
                    left.reserve(frames);
                    right.reserve(frames);
                    for i in 0..frames {
                        let mut sum_l = 0.0_f32;
                        let mut sum_r = 0.0_f32;
                        for (plane, &(w_l, w_r)) in planes.iter().zip(weights_scratch.iter()) {
                            let s = plane.get(i).copied().unwrap_or(0.0);
                            if s.is_finite() {
                                sum_l += s * w_l;
                                sum_r += s * w_r;
                            }
                        }
                        left.push(sum_l.clamp(-1.0, 1.0));
                        right.push(sum_r.clamp(-1.0, 1.0));
                    }
                }
            }
        }

        if sample_rate == 0 || left.is_empty() {
            return Err(CoreError::Decode(
                "decoded audio stream was empty or missing sample rate".to_owned(),
            ));
        }

        StereoBuffer::new(sample_rate, left, right)
    }
}

fn position_stereo_weights(pos: Position) -> (f32, f32) {
    if pos == Position::FRONT_LEFT {
        (1.0, 0.0)
    } else if pos == Position::FRONT_RIGHT {
        (0.0, 1.0)
    } else if pos == Position::FRONT_CENTER
        || pos == Position::REAR_CENTER
        || pos == Position::TOP_CENTER
        || pos == Position::TOP_FRONT_CENTER
        || pos == Position::TOP_REAR_CENTER
        || pos == Position::BOTTOM_FRONT_CENTER
    {
        (FRAC_1_SQRT_2, FRAC_1_SQRT_2)
    } else if pos == Position::LFE1 || pos == Position::LFE2 {
        (0.5, 0.5)
    } else if pos == Position::REAR_LEFT
        || pos == Position::SIDE_LEFT
        || pos == Position::FRONT_LEFT_CENTER
        || pos == Position::TOP_FRONT_LEFT
        || pos == Position::TOP_REAR_LEFT
        || pos == Position::TOP_SIDE_LEFT
        || pos == Position::BOTTOM_FRONT_LEFT
        || pos == Position::FRONT_LEFT_WIDE
    {
        (FRAC_1_SQRT_2, 0.0)
    } else if pos == Position::REAR_RIGHT
        || pos == Position::SIDE_RIGHT
        || pos == Position::FRONT_RIGHT_CENTER
        || pos == Position::TOP_FRONT_RIGHT
        || pos == Position::TOP_REAR_RIGHT
        || pos == Position::TOP_SIDE_RIGHT
        || pos == Position::BOTTOM_FRONT_RIGHT
        || pos == Position::FRONT_RIGHT_WIDE
    {
        (0.0, FRAC_1_SQRT_2)
    } else {
        (0.5, 0.5)
    }
}

/// Compute per-channel `(left_gain, right_gain)` downmix weights for `num_channels > 2`.
///
/// Uses explicit Symphonia speaker positions when available, standard SMPTE/WAVE
/// surround layouts (3.0, quad, 5.0, 5.1, 7.1) for discrete channels, and a balanced
/// power-normalized fold for arbitrary higher channel counts.
fn compute_downmix_weights(channels: &Channels, num_channels: usize, out: &mut Vec<(f32, f32)>) {
    out.clear();
    out.reserve(num_channels);

    match channels {
        Channels::Positioned(positions)
            if (positions.bits().count_ones() as usize) == num_channels =>
        {
            for pos in positions.iter() {
                out.push(position_stereo_weights(pos));
            }
            return;
        }
        Channels::Custom(labels) if labels.len() == num_channels => {
            for (idx, label) in labels.iter().enumerate() {
                match *label {
                    ChannelLabel::Positioned(pos) => out.push(position_stereo_weights(pos)),
                    _ => {
                        let norm = 1.0_f32 / ((num_channels as f32) * 0.5).sqrt();
                        if idx.is_multiple_of(2) {
                            out.push((norm, 0.0));
                        } else {
                            out.push((0.0, norm));
                        }
                    }
                }
            }
            return;
        }
        _ => {}
    }

    match num_channels {
        // 3.0: FL, FR, FC
        3 => out.extend_from_slice(&[(1.0, 0.0), (0.0, 1.0), (FRAC_1_SQRT_2, FRAC_1_SQRT_2)]),
        // Quad: FL, FR, BL, BR
        4 => out.extend_from_slice(&[
            (1.0, 0.0),
            (0.0, 1.0),
            (FRAC_1_SQRT_2, 0.0),
            (0.0, FRAC_1_SQRT_2),
        ]),
        // 5.0: FL, FR, FC, BL, BR
        5 => out.extend_from_slice(&[
            (1.0, 0.0),
            (0.0, 1.0),
            (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            (FRAC_1_SQRT_2, 0.0),
            (0.0, FRAC_1_SQRT_2),
        ]),
        // 5.1: FL, FR, FC, LFE, BL, BR
        6 => out.extend_from_slice(&[
            (1.0, 0.0),
            (0.0, 1.0),
            (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            (0.5, 0.5),
            (FRAC_1_SQRT_2, 0.0),
            (0.0, FRAC_1_SQRT_2),
        ]),
        // 7.1: FL, FR, FC, LFE, BL, BR, SL, SR
        8 => out.extend_from_slice(&[
            (1.0, 0.0),
            (0.0, 1.0),
            (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            (0.5, 0.5),
            (FRAC_1_SQRT_2, 0.0),
            (0.0, FRAC_1_SQRT_2),
            (FRAC_1_SQRT_2, 0.0),
            (0.0, FRAC_1_SQRT_2),
        ]),
        n => {
            // General fallback for arbitrary channel counts (e.g. 7ch or >8ch discrete stems).
            let norm = 1.0_f32 / ((n as f32) * 0.5).sqrt();
            let is_odd = !n.is_multiple_of(2);
            for ch in 0..n {
                if is_odd && ch + 1 == n {
                    out.push((FRAC_1_SQRT_2 * norm, FRAC_1_SQRT_2 * norm));
                } else if ch.is_multiple_of(2) {
                    out.push((norm, 0.0));
                } else {
                    out.push((0.0, norm));
                }
            }
        }
    }
}

/// Pure-Rust stereo audio encoder supporting 32-bit float WAV, 24-bit PCM WAV, and 16-bit FLAC.
#[derive(Debug, Default, Clone, Copy)]
pub struct StemForgeEncoder;

impl StemForgeEncoder {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl AudioEncoder for StemForgeEncoder {
    fn encode_file(
        &self,
        path: &Path,
        audio: &StereoBuffer,
        format: ExportFormat,
    ) -> Result<(), CoreError> {
        match format {
            ExportFormat::Wav32Float => encode_wav_f32(path, audio),
            ExportFormat::Wav24Pcm => encode_wav_i24(path, audio),
            ExportFormat::Flac16 => encode_flac_i16(path, audio),
        }
    }
}

#[inline]
fn sanitize_sample(sample: f32) -> f32 {
    if sample.is_finite() { sample } else { 0.0 }
}

fn encode_wav_f32(path: &Path, audio: &StereoBuffer) -> Result<(), CoreError> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: audio.sample_rate(),
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| CoreError::Encode(format!("WAV f32 create failed: {e}")))?;
    for (&l, &r) in audio.left().iter().zip(audio.right()) {
        writer
            .write_sample(sanitize_sample(l))
            .map_err(|e| CoreError::Encode(format!("WAV f32 write failed: {e}")))?;
        writer
            .write_sample(sanitize_sample(r))
            .map_err(|e| CoreError::Encode(format!("WAV f32 write failed: {e}")))?;
    }
    writer
        .finalize()
        .map_err(|e| CoreError::Encode(format!("WAV f32 finalize failed: {e}")))?;
    Ok(())
}

fn encode_wav_i24(path: &Path, audio: &StereoBuffer) -> Result<(), CoreError> {
    const MAX_I24: f64 = 8_388_607.0;
    const MIN_I24: f64 = -8_388_608.0;

    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: audio.sample_rate(),
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| CoreError::Encode(format!("WAV i24 create failed: {e}")))?;
    for (&l, &r) in audio.left().iter().zip(audio.right()) {
        let ql = (f64::from(sanitize_sample(l).clamp(-1.0, 1.0)) * MAX_I24)
            .round()
            .clamp(MIN_I24, MAX_I24) as i32;
        let qr = (f64::from(sanitize_sample(r).clamp(-1.0, 1.0)) * MAX_I24)
            .round()
            .clamp(MIN_I24, MAX_I24) as i32;
        writer
            .write_sample(ql)
            .map_err(|e| CoreError::Encode(format!("WAV i24 write failed: {e}")))?;
        writer
            .write_sample(qr)
            .map_err(|e| CoreError::Encode(format!("WAV i24 write failed: {e}")))?;
    }
    writer
        .finalize()
        .map_err(|e| CoreError::Encode(format!("WAV i24 finalize failed: {e}")))?;
    Ok(())
}

fn encode_flac_i16(path: &Path, audio: &StereoBuffer) -> Result<(), CoreError> {
    if audio.is_empty() {
        return Err(CoreError::Encode(
            "cannot encode empty audio buffer to FLAC".to_owned(),
        ));
    }

    let mut interleaved = Vec::with_capacity(audio.frames().saturating_mul(2));
    for (&l, &r) in audio.left().iter().zip(audio.right()) {
        let ql = (sanitize_sample(l).clamp(-1.0, 1.0) * 32_767.0).round() as i32;
        let qr = (sanitize_sample(r).clamp(-1.0, 1.0) * 32_767.0).round() as i32;
        interleaved.push(ql);
        interleaved.push(qr);
    }

    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| CoreError::Encode(format!("FLAC config verify failed: {e:?}")))?;
    let source =
        flacenc::source::MemSource::from_samples(&interleaved, 2, 16, audio.sample_rate() as usize);
    let mut stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| CoreError::Encode(format!("FLAC encode failed: {e:?}")))?;

    // RFC 9639 §8.2: fixed-blocksize FLAC streams must keep min_block_size == max_block_size
    // even when the trailing frame is shorter; `flacenc 0.5.1` lowers min_block_size on short
    // final frames, which strict decoders (including Symphonia 0.6.1) reject.
    stream
        .stream_info_mut()
        .set_block_sizes(config.block_size, config.block_size)
        .map_err(|e| CoreError::Encode(format!("FLAC stream info fixup failed: {e:?}")))?;

    let mut sink = flacenc::bitsink::ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| CoreError::Encode(format!("FLAC bitstream write failed: {e:?}")))?;
    fs::write(path, sink.as_slice())?;
    Ok(())
}
