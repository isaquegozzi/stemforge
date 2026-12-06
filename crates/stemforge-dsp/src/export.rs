//! Offline 4-stem mix rendering and WAV/FLAC file export.

use crate::io::StemForgeEncoder;
use std::path::Path;
use stemforge_core::{
    AudioEncoder, CoreError, ExportFormat, LoopRegion, SeparatedTrack, StemChannelState, StemKind,
    StereoBuffer,
};
use stemforge_stretch::Stretcher;

const MIN_SPEED: f64 = 0.50;
const MAX_SPEED: f64 = 1.50;
const MIN_PITCH_ST: f32 = -6.0;
const MAX_PITCH_ST: f32 = 6.0;
const MIN_GAIN: f32 = 0.0;
const MAX_GAIN: f32 = 2.0;

/// Configuration for offline mix rendering and file export.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExportMixConfig {
    pub stems: [StemChannelState; 4],
    pub master_gain: f32,
    /// Playback speed ratio (`0.50..=1.50`).
    pub speed: f64,
    /// Pitch shift in semitones (`-6.0..=+6.0`).
    pub pitch_semitones: f32,
    /// Keep drums at `0.0 st` when `false` (default).
    pub transpose_drums: bool,
    /// Preserve natural vocal formants when transposing (default `true`).
    pub vocal_formant_preserve: bool,
    /// Optional A–B slice to export when `Some(r)` has `r.enabled && r.end_frame > r.start_frame`.
    pub loop_region: Option<LoopRegion>,
}

impl Default for ExportMixConfig {
    fn default() -> Self {
        Self {
            stems: [StemChannelState::default(); 4],
            master_gain: 1.0,
            speed: 1.0,
            pitch_semitones: 0.0,
            transpose_drums: false,
            vocal_formant_preserve: true,
            loop_region: None,
        }
    }
}

#[inline]
fn sanitize(v: f32) -> f32 {
    if v.is_finite() { v } else { 0.0 }
}

fn effective_stem_gains(stems: &[StemChannelState; 4]) -> [f32; 4] {
    let any_solo = stems.iter().any(|s| s.solo);
    let mut out = [0.0_f32; 4];
    for (dst, st) in out.iter_mut().zip(stems.iter()) {
        let active = if any_solo {
            st.solo && !st.mute
        } else {
            !st.mute
        };
        *dst = if active && st.gain.is_finite() {
            st.gain.clamp(MIN_GAIN, MAX_GAIN)
        } else {
            0.0
        };
    }
    out
}

/// Render an offline stereo mix of a [`SeparatedTrack`] honoring per-stem gain/mute/solo,
/// master gain, speed, pitch-shift, drums-lock, vocal formant preservation, and optional A–B loop slice.
pub fn render_offline_mix(
    track: &SeparatedTrack,
    config: &ExportMixConfig,
) -> Result<StereoBuffer, CoreError> {
    if !config.speed.is_finite() || config.speed <= 0.0 {
        return Err(CoreError::InvalidAudio(format!(
            "export speed must be finite and positive, got {}",
            config.speed
        )));
    }
    if !config.pitch_semitones.is_finite() {
        return Err(CoreError::InvalidAudio(format!(
            "export pitch_semitones must be finite, got {}",
            config.pitch_semitones
        )));
    }
    if !config.master_gain.is_finite() {
        return Err(CoreError::InvalidAudio(format!(
            "export master_gain must be finite, got {}",
            config.master_gain
        )));
    }

    let speed = config.speed.clamp(MIN_SPEED, MAX_SPEED);
    let pitch_st = config.pitch_semitones.clamp(MIN_PITCH_ST, MAX_PITCH_ST);
    let master_gain = config.master_gain.clamp(MIN_GAIN, MAX_GAIN);
    let stem_gains = effective_stem_gains(&config.stems);

    let total_frames = track.frames();
    let (start_frame, end_frame) = match config.loop_region {
        Some(region) if region.enabled => {
            let s = region.start_frame.min(total_frames);
            let e = region.end_frame.min(total_frames);
            if e > s { (s, e) } else { (0, total_frames) }
        }
        _ => (0, total_frames),
    };

    let sr = track.sample_rate();
    let in_frames = end_frame.saturating_sub(start_frame);
    if in_frames == 0 {
        return StereoBuffer::silence(sr, 0);
    }

    // Fast sample-accurate path when neither time-stretch nor pitch-shift is requested.
    if (speed - 1.0).abs() <= 1e-9 && pitch_st.abs() <= 1e-6 {
        let mut mix_l = vec![0.0_f32; in_frames];
        let mut mix_r = vec![0.0_f32; in_frames];
        for kind in StemKind::ALL {
            let g = stem_gains[kind.index()];
            if g <= 0.0 {
                continue;
            }
            let stem = track.stem(kind);
            let sl = stem
                .left()
                .get(start_frame..end_frame)
                .ok_or_else(|| CoreError::InvalidAudio("stem slice out of range".to_owned()))?;
            let sr_ch = stem
                .right()
                .get(start_frame..end_frame)
                .ok_or_else(|| CoreError::InvalidAudio("stem slice out of range".to_owned()))?;
            for i in 0..in_frames {
                mix_l[i] += sanitize(sl[i]) * g;
                mix_r[i] += sanitize(sr_ch[i]) * g;
            }
        }
        for i in 0..in_frames {
            mix_l[i] = sanitize(mix_l[i] * master_gain).clamp(-1.0, 1.0);
            mix_r[i] = sanitize(mix_r[i] * master_gain).clamp(-1.0, 1.0);
        }
        return StereoBuffer::new(sr, mix_l, mix_r);
    }

    // Time-stretched and/or pitch-shifted offline path with latency compensation.
    let sr_f = sr as f32;
    let tonality_limit = (8000.0 / sr_f).clamp(0.0, 0.5);
    let out_frames = ((in_frames as f64) / speed).round().max(1.0) as usize;
    let mut mix_l = vec![0.0_f32; out_frames];
    let mut mix_r = vec![0.0_f32; out_frames];

    const BLOCK_OUT: usize = 512;
    let max_zero_in = ((BLOCK_OUT as f64) * MAX_SPEED).ceil() as usize + 4;
    let zero_in = vec![0.0_f32; max_zero_in];
    let mut tmp_l = vec![0.0_f32; BLOCK_OUT];
    let mut tmp_r = vec![0.0_f32; BLOCK_OUT];

    for kind in StemKind::ALL {
        let idx = kind.index();
        let g = stem_gains[idx];
        if g <= 0.0 {
            continue;
        }

        let mut stretcher = Stretcher::preset_default(2, sr_f, false, Some(100 + idx as u32))
            .map_err(|e| CoreError::Dsp(format!("offline stretcher init failed: {e}")))?;

        match kind {
            StemKind::Drums => {
                if config.transpose_drums {
                    stretcher.set_transpose_semitones(pitch_st, tonality_limit);
                } else {
                    stretcher.set_transpose_semitones(0.0, 0.0);
                }
            }
            StemKind::Bass | StemKind::Other => {
                stretcher.set_transpose_semitones(pitch_st, tonality_limit);
            }
            StemKind::Vocals => {
                stretcher.set_transpose_semitones(pitch_st, tonality_limit);
                stretcher.set_formant_semitones(0.0, config.vocal_formant_preserve);
                stretcher.set_formant_base_hz(220.0, sr_f);
            }
        }

        let lead_skip = ((stretcher.input_latency() as f64) / speed).round() as usize
            + stretcher.output_latency();
        let stem = track.stem(kind);
        let in_l = stem
            .left()
            .get(start_frame..end_frame)
            .ok_or_else(|| CoreError::InvalidAudio("stem slice out of range".to_owned()))?;
        let in_r = stem
            .right()
            .get(start_frame..end_frame)
            .ok_or_else(|| CoreError::InvalidAudio("stem slice out of range".to_owned()))?;

        let mut src_pos_f = 0.0_f64;
        let mut src_pos_i = 0usize;
        let mut raw_produced = 0usize;
        let total_raw = out_frames + lead_skip;

        let mut accumulate = |block_l: &[f32], block_r: &[f32], raw_offset: usize| {
            let block_end = raw_offset + block_l.len();
            if block_end <= lead_skip {
                return;
            }
            let local_start = lead_skip.saturating_sub(raw_offset);
            let dst_start = (raw_offset + local_start).saturating_sub(lead_skip);
            let count = (block_l.len() - local_start).min(out_frames.saturating_sub(dst_start));
            for i in 0..count {
                mix_l[dst_start + i] += sanitize(block_l[local_start + i]) * g;
                mix_r[dst_start + i] += sanitize(block_r[local_start + i]) * g;
            }
        };

        // Phase 1: consume input audio for `out_frames` nominal stretched output frames.
        let mut main_done = 0usize;
        while main_done < out_frames {
            let chunk_out = BLOCK_OUT.min(out_frames - main_done);
            src_pos_f += (chunk_out as f64) * speed;
            let target_i = (src_pos_f.round() as usize).min(in_frames);
            let chunk_in = target_i.saturating_sub(src_pos_i);
            let slice_l = in_l.get(src_pos_i..src_pos_i + chunk_in).ok_or_else(|| {
                CoreError::InvalidAudio("offline input slice out of range".to_owned())
            })?;
            let slice_r = in_r.get(src_pos_i..src_pos_i + chunk_in).ok_or_else(|| {
                CoreError::InvalidAudio("offline input slice out of range".to_owned())
            })?;

            stretcher
                .process_stereo_planar(
                    slice_l,
                    slice_r,
                    &mut tmp_l[..chunk_out],
                    &mut tmp_r[..chunk_out],
                )
                .map_err(|e| CoreError::Dsp(format!("offline stretch failed: {e}")))?;

            accumulate(&tmp_l[..chunk_out], &tmp_r[..chunk_out], raw_produced);
            src_pos_i += chunk_in;
            main_done += chunk_out;
            raw_produced += chunk_out;
        }

        // Phase 2: drain STFT latency tail via zero-padded `process_stereo_planar` chunks.
        // Avoid calling `flush_stereo_planar` in a loop because Signalsmith Stretch's `flush()`
        // unconditionally resets internal STFT state on the first call, wiping the remainder
        // of the latency tail (~108–170 ms) to silence.
        let mut tail_in_f = 0.0_f64;
        let mut tail_in_i = 0usize;
        while raw_produced < total_raw {
            let chunk_out = BLOCK_OUT.min(total_raw - raw_produced);
            tail_in_f += (chunk_out as f64) * speed;
            let target_tail_i = tail_in_f.round() as usize;
            let chunk_in = target_tail_i.saturating_sub(tail_in_i).min(zero_in.len());
            tail_in_i = target_tail_i;

            stretcher
                .process_stereo_planar(
                    &zero_in[..chunk_in],
                    &zero_in[..chunk_in],
                    &mut tmp_l[..chunk_out],
                    &mut tmp_r[..chunk_out],
                )
                .map_err(|e| CoreError::Dsp(format!("offline stretch tail drain failed: {e}")))?;
            accumulate(&tmp_l[..chunk_out], &tmp_r[..chunk_out], raw_produced);
            raw_produced += chunk_out;
        }
    }

    for i in 0..out_frames {
        mix_l[i] = sanitize(mix_l[i] * master_gain).clamp(-1.0, 1.0);
        mix_r[i] = sanitize(mix_r[i] * master_gain).clamp(-1.0, 1.0);
    }

    StereoBuffer::new(sr, mix_l, mix_r)
}

/// Render an offline mix of `track` and encode it directly to `path` in `format`.
pub fn export_mix_to_file(
    track: &SeparatedTrack,
    config: &ExportMixConfig,
    path: &Path,
    format: ExportFormat,
) -> Result<(), CoreError> {
    let mix = render_offline_mix(track, config)?;
    StemForgeEncoder::new().encode_file(path, &mix, format)
}

/// Render and encode a single isolated stem (`Drums`, `Bass`, `Other`, or `Vocals`)
/// honoring `config`'s speed, pitch, drums-lock, vocal formant preservation, loop slice,
/// and master/stem gain.
pub fn export_single_stem_to_file(
    track: &SeparatedTrack,
    stem: StemKind,
    config: &ExportMixConfig,
    path: &Path,
    format: ExportFormat,
) -> Result<(), CoreError> {
    let mut solo_config = *config;
    for kind in StemKind::ALL {
        let idx = kind.index();
        if kind == stem {
            solo_config.stems[idx].solo = true;
            solo_config.stems[idx].mute = false;
        } else {
            solo_config.stems[idx].solo = false;
            solo_config.stems[idx].mute = true;
        }
    }
    export_mix_to_file(track, &solo_config, path, format)
}
