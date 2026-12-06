//! High-quality offline FFT sample-rate conversion via `rubato 5.1.0`.

use audioadapter_buffers::direct::SequentialSliceOfSlices;
use rubato::{Fft, FixedSync, Resampler};
use stemforge_core::{CoreError, StereoBuffer};

/// Resample a planar stereo audio buffer to `target_sr` Hz via `rubato`'s FFT resampler.
pub fn resample_stereo(input: &StereoBuffer, target_sr: u32) -> Result<StereoBuffer, CoreError> {
    if target_sr == 0 {
        return Err(CoreError::InvalidAudio(
            "target_sr must be greater than zero".to_owned(),
        ));
    }
    if input.sample_rate() == target_sr {
        return Ok(input.clone());
    }
    if input.is_empty() {
        return StereoBuffer::silence(target_sr, 0);
    }

    let mut resampler = Fft::<f32>::new(
        input.sample_rate() as usize,
        target_sr as usize,
        1024,
        2,
        FixedSync::Both,
    )
    .map_err(|e| CoreError::Resample(format!("resampler init failed: {e}")))?;

    let in_len = input.frames();
    let needed_out = resampler.process_all_needed_output_len(in_len);

    let in_slices: [&[f32]; 2] = [input.left(), input.right()];
    let mut out_left = vec![0.0_f32; needed_out];
    let mut out_right = vec![0.0_f32; needed_out];
    let mut out_slices: [&mut [f32]; 2] = [&mut out_left, &mut out_right];

    let in_adapter = SequentialSliceOfSlices::new(&in_slices, 2, in_len)
        .map_err(|e| CoreError::Resample(format!("input adapter failed: {e}")))?;
    let mut out_adapter = SequentialSliceOfSlices::new_mut(&mut out_slices, 2, needed_out)
        .map_err(|e| CoreError::Resample(format!("output adapter failed: {e}")))?;

    let (_, produced) = resampler
        .process_all_into_buffer(&in_adapter, &mut out_adapter, in_len, None)
        .map_err(|e| CoreError::Resample(format!("FFT resample failed: {e}")))?;

    out_left.truncate(produced);
    out_right.truncate(produced);

    StereoBuffer::new(target_sr, out_left, out_right)
}

/// Resample all 4 separated stereo stems (`[Drums, Bass, Other, Vocals]`) to `target_sr` Hz.
pub fn resample_stems(
    stems: &[StereoBuffer; 4],
    target_sr: u32,
) -> Result<[StereoBuffer; 4], CoreError> {
    Ok([
        resample_stereo(&stems[0], target_sr)?,
        resample_stereo(&stems[1], target_sr)?,
        resample_stereo(&stems[2], target_sr)?,
        resample_stereo(&stems[3], target_sr)?,
    ])
}
