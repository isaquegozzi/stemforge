//! Cross-platform CPAL (`0.18.2`) real-time audio output host wrapper.

use crate::mixer::{MAX_SUB_BLOCK, MixerHandle, MixerProcessor, SharedTelemetry};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, I24, Sample, SampleFormat, SizedSample, Stream, StreamConfig, U24};
use std::sync::Arc;
use stemforge_core::CoreError;

/// Active OS audio output stream driving a lock-free [`MixerProcessor`] on the
/// hardware audio callback thread.
pub struct AudioOutputHost {
    stream: Stream,
    sample_rate: u32,
    channels: u16,
    device_name: String,
}

impl AudioOutputHost {
    /// Open the OS default output audio device at its active sample rate, bind a
    /// lock-free [`MixerProcessor`] to the RT audio callback, and start playback (`stream.play()`).
    pub fn start_default() -> Result<(Self, MixerHandle), CoreError> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| CoreError::Dsp("no default audio output device available".to_owned()))?;

        let device_name = device
            .description()
            .map(|d| d.name().to_owned())
            .unwrap_or_else(|_| device.to_string());

        let supported_config = device.default_output_config().map_err(|e| {
            CoreError::Dsp(format!(
                "failed to query default output config for '{device_name}': {e}"
            ))
        })?;

        let sample_rate = supported_config.sample_rate();
        let channels = supported_config.channels();
        let sample_format = supported_config.sample_format();
        let stream_config: StreamConfig = supported_config.into();

        if channels == 0 {
            return Err(CoreError::Dsp(format!(
                "default output device '{device_name}' reported 0 channels"
            )));
        }

        let (processor, handle) = MixerProcessor::new(sample_rate)?;
        let telemetry = processor.shared_telemetry();

        let stream = match sample_format {
            SampleFormat::F32 => build_f32_stream(&device, stream_config, processor, telemetry)?,
            SampleFormat::F64 => {
                build_typed_stream::<f64>(&device, stream_config, processor, telemetry)?
            }
            SampleFormat::I16 => {
                build_typed_stream::<i16>(&device, stream_config, processor, telemetry)?
            }
            SampleFormat::I24 => {
                build_typed_stream::<I24>(&device, stream_config, processor, telemetry)?
            }
            SampleFormat::I32 => {
                build_typed_stream::<i32>(&device, stream_config, processor, telemetry)?
            }
            SampleFormat::U16 => {
                build_typed_stream::<u16>(&device, stream_config, processor, telemetry)?
            }
            SampleFormat::U24 => {
                build_typed_stream::<U24>(&device, stream_config, processor, telemetry)?
            }
            other => {
                return Err(CoreError::Dsp(format!(
                    "unsupported CPAL output sample format: {other:?}"
                )));
            }
        };

        // CPAL 0.18 creates streams paused; explicitly start the stream callback.
        stream
            .play()
            .map_err(|e| CoreError::Dsp(format!("failed to start audio output stream: {e}")))?;

        Ok((
            Self {
                stream,
                sample_rate,
                channels,
                device_name,
            },
            handle,
        ))
    }

    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[must_use]
    pub const fn channels(&self) -> u16 {
        self.channels
    }

    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Resume the underlying hardware audio stream.
    pub fn play(&self) -> Result<(), CoreError> {
        self.stream
            .play()
            .map_err(|e| CoreError::Dsp(format!("failed to play audio stream: {e}")))
    }

    /// Pause the underlying hardware audio stream.
    pub fn pause(&self) -> Result<(), CoreError> {
        self.stream
            .pause()
            .map_err(|e| CoreError::Dsp(format!("failed to pause audio stream: {e}")))
    }
}

fn build_f32_stream(
    device: &cpal::Device,
    config: StreamConfig,
    mut processor: MixerProcessor,
    telemetry: Arc<SharedTelemetry>,
) -> Result<Stream, CoreError> {
    let channels = usize::from(config.channels);
    let mut scratch_stereo = vec![0.0_f32; MAX_SUB_BLOCK * 2];

    device
        .build_output_stream(
            config,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
                if channels == 2 {
                    processor.render_interleaved(data);
                } else {
                    render_to_device_buffer(&mut processor, data, channels, &mut scratch_stereo);
                }
            },
            move |_err| {
                telemetry.increment_underruns();
            },
            None,
        )
        .map_err(|e| CoreError::Dsp(format!("failed to build f32 output stream: {e}")))
}

fn build_typed_stream<T>(
    device: &cpal::Device,
    config: StreamConfig,
    mut processor: MixerProcessor,
    telemetry: Arc<SharedTelemetry>,
) -> Result<Stream, CoreError>
where
    T: SizedSample + FromSample<f32>,
{
    let channels = usize::from(config.channels);
    let mut scratch_stereo = vec![0.0_f32; MAX_SUB_BLOCK * 2];

    device
        .build_output_stream(
            config,
            move |data: &mut [T], _: &cpal::OutputCallbackInfo| {
                render_to_device_buffer(&mut processor, data, channels, &mut scratch_stereo);
            },
            move |_err| {
                telemetry.increment_underruns();
            },
            None,
        )
        .map_err(|e| CoreError::Dsp(format!("failed to build output stream: {e}")))
}

/// Zero-allocation channel adaptation from stereo [`MixerProcessor`] into any device
/// channel layout (mono downmix, stereo pass-through, or >2ch with channels >= 2 silenced)
/// and any CPAL sample type `T`.
///
/// Accumulates max peaks across all sub-chunks of the device callback and publishes
/// telemetry once at callback end so meter peaks are never overwritten by a short final chunk.
pub fn render_to_device_buffer<T>(
    processor: &mut MixerProcessor,
    data: &mut [T],
    channels: usize,
    scratch_stereo: &mut [f32],
) where
    T: Sample + FromSample<f32>,
{
    if channels == 0 || scratch_stereo.len() < 2 {
        for s in data.iter_mut() {
            *s = T::EQUILIBRIUM;
        }
        return;
    }

    let max_chunk_frames = scratch_stereo.len() / 2;
    let total_frames = data.len() / channels;
    let mut frame_done = 0usize;
    let mut stem_peaks = [[0.0_f32; 2]; 4];
    let mut master_peaks = [0.0_f32; 2];

    if total_frames == 0 {
        processor.render_interleaved_accumulating(&mut [], &mut stem_peaks, &mut master_peaks);
    }

    while frame_done < total_frames {
        let chunk_frames = (total_frames - frame_done).min(max_chunk_frames);
        let stereo_slice = &mut scratch_stereo[..chunk_frames * 2];
        processor.render_interleaved_accumulating(stereo_slice, &mut stem_peaks, &mut master_peaks);

        for i in 0..chunk_frames {
            let l = stereo_slice[i * 2];
            let r = stereo_slice[i * 2 + 1];
            let dst_base = (frame_done + i) * channels;
            match channels {
                1 => {
                    if let Some(dst) = data.get_mut(dst_base) {
                        *dst = T::from_sample(0.5 * (l + r));
                    }
                }
                2 => {
                    if let Some(dst_l) = data.get_mut(dst_base) {
                        *dst_l = T::from_sample(l);
                    }
                    if let Some(dst_r) = data.get_mut(dst_base + 1) {
                        *dst_r = T::from_sample(r);
                    }
                }
                _ => {
                    if let Some(dst_l) = data.get_mut(dst_base) {
                        *dst_l = T::from_sample(l);
                    }
                    if let Some(dst_r) = data.get_mut(dst_base + 1) {
                        *dst_r = T::from_sample(r);
                    }
                    for ch in 2..channels {
                        if let Some(dst) = data.get_mut(dst_base + ch) {
                            *dst = T::EQUILIBRIUM;
                        }
                    }
                }
            }
        }
        frame_done += chunk_frames;
    }

    // Zero any trailing partial frame samples defensively.
    if let Some(rem) = data.get_mut(total_frames * channels..) {
        for s in rem.iter_mut() {
            *s = T::EQUILIBRIUM;
        }
    }

    processor.publish_telemetry(stem_peaks, master_peaks);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;
    use stemforge_core::{SeparatedTrack, StereoBuffer};

    fn goertzel_mag(samples: &[f32], sr: f64, freq_hz: f64) -> f64 {
        let n = samples.len();
        let omega = TAU * freq_hz / sr;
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

    #[test]
    fn device_channel_adaptation_downmixes_mono_isolates_stereo_and_converts_i16() {
        let sr = 44_100u32;
        let sr_f = f64::from(sr);
        let frames = 22_050usize; // 0.50 s, well beyond ~6,615-frame stretcher latency
        let left: Vec<f32> = (0..frames)
            .map(|i| ((TAU * 440.0 * i as f64 / sr_f).sin() * 0.6) as f32)
            .collect();
        let right: Vec<f32> = (0..frames)
            .map(|i| ((TAU * 660.0 * i as f64 / sr_f).sin() * 0.6) as f32)
            .collect();
        let stem = StereoBuffer::new(sr, left, right).unwrap();
        let silence = StereoBuffer::silence(sr, frames).unwrap();
        let track = Arc::new(
            SeparatedTrack::from_stems(
                1,
                "lr-tones".into(),
                [stem, silence.clone(), silence.clone(), silence],
                16,
            )
            .unwrap(),
        );

        let render_frames = 16_384usize;
        let win_start = 8_192usize;
        let mut scratch = vec![0.0_f32; MAX_SUB_BLOCK * 2];

        // 1) Mono f32 device: sums L (440 Hz) and R (660 Hz) at ~0.5x amplitude each
        let (mut proc_mono, mut handle_mono) = MixerProcessor::new(sr).unwrap();
        handle_mono.load_track(Arc::clone(&track)).unwrap();
        handle_mono.set_playing(true).unwrap();
        let mut mono_out = vec![0.0_f32; render_frames];
        render_to_device_buffer(&mut proc_mono, &mut mono_out, 1, &mut scratch);
        let mono_440 = goertzel_mag(&mono_out[win_start..], sr_f, 440.0);
        let mono_660 = goertzel_mag(&mono_out[win_start..], sr_f, 660.0);
        // Expected Hann-windowed Goertzel of 0.5 * 0.6 = 0.30 is ~0.075
        assert!(
            mono_440 > 0.055 && mono_660 > 0.055,
            "mono downmix missing 440/660 Hz: m440={mono_440:.4}, m660={mono_660:.4}"
        );
        assert!(
            (mono_440 - mono_660).abs() / mono_440.max(mono_660) < 0.15,
            "mono downmix unbalanced: m440={mono_440:.4}, m660={mono_660:.4}"
        );
        // Telemetry peaks accumulated across multi-chunk 16_384-frame callback must be strong
        let tel_mono = handle_mono.poll_telemetry();
        assert!(tel_mono.master_peaks[0] > 0.4 && tel_mono.master_peaks[1] > 0.4);

        // 2) 6-channel f32 device: ch 0 = 440 Hz, ch 1 = 660 Hz, ch 2..6 == exact 0.0
        let (mut proc_6ch, mut handle_6ch) = MixerProcessor::new(sr).unwrap();
        handle_6ch.load_track(Arc::clone(&track)).unwrap();
        handle_6ch.set_playing(true).unwrap();
        let mut out_6ch = vec![99.0_f32; render_frames * 6];
        render_to_device_buffer(&mut proc_6ch, &mut out_6ch, 6, &mut scratch);

        let mut ch0 = Vec::with_capacity(render_frames);
        let mut ch1 = Vec::with_capacity(render_frames);
        for f in 0..render_frames {
            ch0.push(out_6ch[f * 6]);
            ch1.push(out_6ch[f * 6 + 1]);
            for ch in 2..6 {
                assert_eq!(
                    out_6ch[f * 6 + ch],
                    0.0,
                    "extra f32 channel {ch} not zeroed"
                );
            }
        }
        let ch0_440 = goertzel_mag(&ch0[win_start..], sr_f, 440.0);
        let ch0_660 = goertzel_mag(&ch0[win_start..], sr_f, 660.0);
        let ch1_440 = goertzel_mag(&ch1[win_start..], sr_f, 440.0);
        let ch1_660 = goertzel_mag(&ch1[win_start..], sr_f, 660.0);
        assert!(
            ch0_440 > 0.11 && ch0_660 < 1e-3 && ch1_660 > 0.11 && ch1_440 < 1e-3,
            "6ch stereo routing broken: ch0=({ch0_440:.4},{ch0_660:.4}) ch1=({ch1_440:.4},{ch1_660:.4})"
        );

        // 3) 6-channel i16 device: non-zero scaled PCM on ch 0/1, exact 0i16 on ch 2..6
        let (mut proc_i16, mut handle_i16) = MixerProcessor::new(sr).unwrap();
        handle_i16.load_track(track).unwrap();
        handle_i16.set_playing(true).unwrap();
        let mut out_i16 = vec![i16::MAX; render_frames * 6];
        render_to_device_buffer(&mut proc_i16, &mut out_i16, 6, &mut scratch);

        let mut peak_l = 0i32;
        let mut peak_r = 0i32;
        let mut i16_ch0 = Vec::with_capacity(render_frames);
        let mut i16_ch1 = Vec::with_capacity(render_frames);
        for f in 0..render_frames {
            let sl = out_i16[f * 6];
            let sr_s = out_i16[f * 6 + 1];
            peak_l = peak_l.max(i32::from(sl).abs());
            peak_r = peak_r.max(i32::from(sr_s).abs());
            i16_ch0.push(f32::from(sl) / 32_768.0);
            i16_ch1.push(f32::from(sr_s) / 32_768.0);
            for ch in 2..6 {
                assert_eq!(
                    out_i16[f * 6 + ch],
                    0i16,
                    "extra i16 channel {ch} not zeroed"
                );
            }
        }
        assert!(
            peak_l > 12_000 && peak_r > 12_000,
            "i16 PCM peaks too low: peak_l={peak_l}, peak_r={peak_r}"
        );
        let i16_0_440 = goertzel_mag(&i16_ch0[win_start..], sr_f, 440.0);
        let i16_1_660 = goertzel_mag(&i16_ch1[win_start..], sr_f, 660.0);
        assert!(
            i16_0_440 > 0.11 && i16_1_660 > 0.11,
            "i16 tone fidelity failed: ch0_440={i16_0_440:.4}, ch1_660={i16_1_660:.4}"
        );
    }
}
