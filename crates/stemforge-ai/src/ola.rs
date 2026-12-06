//! Quarter-segment linear overlap-add (OLA) windowing and chunked 4-stem synthesis
//! matching `StemSplit/demucs-onnx` (`[1, 2, segment_len] -> [1, 4, 2, segment_len]`).

use std::sync::atomic::{AtomicBool, Ordering};
use stemforge_core::{CoreError, StereoBuffer};

const NUM_STEMS: usize = 4;
const NUM_CHANNELS: usize = 2;

/// Build a symmetric linear fade-in / fade-out overlap-add window of length `segment_len`.
///
/// When `overlap == 0` or `2 * overlap > segment_len`, returns a flat unity window.
#[must_use]
pub fn build_ola_window(segment_len: usize, overlap: usize) -> Vec<f32> {
    let mut win = vec![1.0_f32; segment_len];
    if overlap == 0 || overlap.saturating_mul(2) > segment_len {
        return win;
    }
    let denom = overlap as f32;
    for i in 0..overlap {
        let ramp = (i as f32 + 0.5) / denom;
        if let Some(slot) = win.get_mut(i) {
            *slot = ramp;
        }
        if let Some(slot) = win.get_mut(segment_len - 1 - i) {
            *slot = ramp;
        }
    }
    win
}

/// Compute chunk start offsets for overlap-add processing of `total_frames` samples.
pub fn compute_chunk_offsets(
    total_frames: usize,
    segment_len: usize,
    overlap: usize,
) -> Result<Vec<usize>, CoreError> {
    if segment_len == 0 || overlap >= segment_len {
        return Err(CoreError::InvalidAudio(format!(
            "invalid OLA geometry: segment_len={segment_len}, overlap={overlap}"
        )));
    }
    if total_frames == 0 {
        return Ok(Vec::new());
    }
    let stride = segment_len - overlap;
    let mut offsets = Vec::new();
    let mut pos = 0usize;
    loop {
        offsets.push(pos);
        if pos.saturating_add(segment_len) >= total_frames {
            break;
        }
        pos = pos.saturating_add(stride);
    }
    Ok(offsets)
}

/// Chunk planar stereo audio into overlapping segments, execute `infer_chunk` on each
/// planar `[2 * segment_len]` block (returning `[4 * 2 * segment_len]` stems), and
/// overlap-add the 4 separated stems back to the exact original length.
///
/// Returns `(stems, total_chunks)` where `stems` follows `[Drums, Bass, Other, Vocals]`.
pub fn run_chunked_ola<F>(
    input: &StereoBuffer,
    segment_len: usize,
    overlap: usize,
    cancel: &AtomicBool,
    mut infer_chunk: F,
) -> Result<([StereoBuffer; 4], usize), CoreError>
where
    F: FnMut(&[f32], usize, usize) -> Result<Vec<f32>, CoreError>,
{
    let offsets = compute_chunk_offsets(input.frames(), segment_len, overlap)?;
    let chunk_in_len = NUM_CHANNELS.checked_mul(segment_len).ok_or_else(|| {
        CoreError::InvalidAudio(format!("OLA segment_len overflow: {segment_len}"))
    })?;
    let expected_out_len = NUM_STEMS.checked_mul(chunk_in_len).ok_or_else(|| {
        CoreError::InvalidAudio(format!("OLA output length overflow: {segment_len}"))
    })?;

    if cancel.load(Ordering::Relaxed) {
        return Err(CoreError::Cancelled);
    }

    let total = input.frames();
    let sr = input.sample_rate();
    if total == 0 {
        return Ok((
            [
                StereoBuffer::new(sr, Vec::new(), Vec::new())?,
                StereoBuffer::new(sr, Vec::new(), Vec::new())?,
                StereoBuffer::new(sr, Vec::new(), Vec::new())?,
                StereoBuffer::new(sr, Vec::new(), Vec::new())?,
            ],
            0,
        ));
    }

    let total_chunks = offsets.len();
    let window = build_ola_window(segment_len, overlap);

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
    let mut chunk_in = vec![0.0_f32; chunk_in_len];

    for (chunk_idx, &offset) in offsets.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::Cancelled);
        }

        let clen = (total - offset).min(segment_len);
        chunk_in.fill(0.0);

        let src_l = input.left().get(offset..offset + clen).ok_or_else(|| {
            CoreError::InvalidAudio("left channel slice out of bounds during OLA".to_owned())
        })?;
        let src_r = input.right().get(offset..offset + clen).ok_or_else(|| {
            CoreError::InvalidAudio("right channel slice out of bounds during OLA".to_owned())
        })?;
        let dst_in_l = chunk_in.get_mut(..clen).ok_or_else(|| {
            CoreError::InvalidAudio("OLA chunk left input buffer out of bounds".to_owned())
        })?;
        dst_in_l.copy_from_slice(src_l);
        let dst_in_r = chunk_in
            .get_mut(segment_len..segment_len + clen)
            .ok_or_else(|| {
                CoreError::InvalidAudio("OLA chunk right input buffer out of bounds".to_owned())
            })?;
        dst_in_r.copy_from_slice(src_r);

        let stems_flat = infer_chunk(&chunk_in, chunk_idx, total_chunks)?;
        if stems_flat.len() != expected_out_len {
            return Err(CoreError::Inference(format!(
                "expected {expected_out_len} floats ([1, 4, 2, {segment_len}]), got {}",
                stems_flat.len()
            )));
        }

        let win_slice = window.get(..clen).ok_or_else(|| {
            CoreError::InvalidAudio("OLA window shorter than chunk length".to_owned())
        })?;
        let w_dst = weight.get_mut(offset..offset + clen).ok_or_else(|| {
            CoreError::InvalidAudio("OLA weight accumulator out of bounds".to_owned())
        })?;
        for (acc_w, &w) in w_dst.iter_mut().zip(win_slice) {
            *acc_w += w;
        }

        for (stem_idx, (stem_l, stem_r)) in out_l.iter_mut().zip(out_r.iter_mut()).enumerate() {
            let base_l = (stem_idx * NUM_CHANNELS) * segment_len;
            let base_r = (stem_idx * NUM_CHANNELS + 1) * segment_len;
            let stem_src_l = stems_flat.get(base_l..base_l + clen).ok_or_else(|| {
                CoreError::Inference("OLA output left slice out of bounds".to_owned())
            })?;
            let stem_src_r = stems_flat.get(base_r..base_r + clen).ok_or_else(|| {
                CoreError::Inference("OLA output right slice out of bounds".to_owned())
            })?;
            let stem_dst_l = stem_l.get_mut(offset..offset + clen).ok_or_else(|| {
                CoreError::InvalidAudio("OLA stem left accumulator out of bounds".to_owned())
            })?;
            let stem_dst_r = stem_r.get_mut(offset..offset + clen).ok_or_else(|| {
                CoreError::InvalidAudio("OLA stem right accumulator out of bounds".to_owned())
            })?;

            for ((acc, &s), &w) in stem_dst_l.iter_mut().zip(stem_src_l).zip(win_slice) {
                *acc += s * w;
            }
            for ((acc, &s), &w) in stem_dst_r.iter_mut().zip(stem_src_r).zip(win_slice) {
                *acc += s * w;
            }
        }
    }

    for (stem_l, stem_r) in out_l.iter_mut().zip(out_r.iter_mut()) {
        for ((l, r), &w) in stem_l.iter_mut().zip(stem_r.iter_mut()).zip(&weight) {
            let inv_w = 1.0 / w.max(1e-8);
            *l *= inv_w;
            *r *= inv_w;
        }
    }

    let [l0, l1, l2, l3] = out_l;
    let [r0, r1, r2, r3] = out_r;
    Ok((
        [
            StereoBuffer::new(sr, l0, r0)?,
            StereoBuffer::new(sr, l1, r1)?,
            StereoBuffer::new(sr, l2, r2)?,
            StereoBuffer::new(sr, l3, r3)?,
        ],
        total_chunks,
    ))
}
