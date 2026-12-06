use thiserror::Error;

/// Canonical error type shared across all StemForge crate boundaries.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid audio data or invariant violation: {0}")]
    InvalidAudio(String),
    #[error("unsupported or corrupt media: {0}")]
    Decode(String),
    #[error("audio encoding failed: {0}")]
    Encode(String),
    #[error("resampling failed: {0}")]
    Resample(String),
    #[error("model download or checksum verification failed: {0}")]
    Model(String),
    #[error("ONNX inference failed: {0}")]
    Inference(String),
    #[error("DSP processing failed: {0}")]
    Dsp(String),
    #[error("operation cancelled by caller")]
    Cancelled,
}
