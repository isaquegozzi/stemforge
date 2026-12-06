//! Model manifests describing downloadable ONNX stem-separation weights and
//! their verified tensor geometry and integrity hashes.

/// Static descriptor for a downloadable ONNX stem-separation model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelManifest {
    pub id: &'static str,
    pub display_name: &'static str,
    pub url: &'static str,
    pub filename: &'static str,
    pub sha256: &'static str,
    pub expected_bytes: u64,
    pub sample_rate: u32,
    pub segment_samples: usize,
    pub overlap_samples: usize,
    pub license_notice: &'static str,
}

impl ModelManifest {
    /// Non-overlapping hop size between consecutive overlap-add chunks.
    #[must_use]
    pub const fn stride_samples(&self) -> usize {
        self.segment_samples.saturating_sub(self.overlap_samples)
    }
}

/// Phase 0 live-verified HTDemucs 4-stem (`drums`, `bass`, `other`, `vocals`) FP16-weight ONNX model.
///
/// Tensor contract verified against `ort =2.0.0-rc.15` (ORT v1.31):
/// - Input:  `f32[1, 2, 343980]` (7.8 s stereo planar @ 44.1 kHz)
/// - Output: `f32[1, 4, 2, 343980]` (`[Drums, Bass, Other, Vocals]`)
pub const HTDEMUCS_4S_FP16: ModelManifest = ModelManifest {
    id: "htdemucs-4s-fp16",
    display_name: "HTDemucs 4-Stem (FP16 Weights)",
    url: "https://huggingface.co/StemSplitio/htdemucs-onnx/resolve/main/htdemucs_fp16weights.onnx",
    filename: "htdemucs_fp16weights.onnx",
    sha256: "d05c269d0178d2a72ad484b10b11dd370193fc923201c3b27a99f848745db70a",
    expected_bytes: 165_612_636,
    sample_rate: 44_100,
    segment_samples: 343_980,
    overlap_samples: 85_995,
    license_notice: "ONNX export by StemSplitio (MIT). Pretrained HTDemucs weights by Meta Research (facebookresearch/demucs, trained on MUSDB18-HQ) are provided for research and personal non-commercial use.",
};
