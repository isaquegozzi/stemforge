//! ONNX Runtime HTDemucs 4-stem separator implementing [`stemforge_core::StemSeparator`].

use crate::manifest::{HTDEMUCS_4S_FP16, ModelManifest};
use crate::ola::{compute_chunk_offsets, run_chunked_ola};
use crate::store::detect_recommended_memory_profile;
use ort::environment::Environment;
use ort::ep::{CPU, ExecutionProviderDispatch};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use stemforge_core::{
    CoreError, ExecutionBackend, MemoryProfile, SeparationProgress, SeparationStage, StemSeparator,
    StereoBuffer,
};

/// Process-global ORT environment (`ort =2.0.0-rc.15` enforces a single environment per process).
static ORT_ENV: Mutex<Option<Environment>> = Mutex::new(None);

fn shared_ort_environment() -> Result<Environment, CoreError> {
    let mut guard = ORT_ENV
        .lock()
        .map_err(|_| CoreError::Inference("ONNX Runtime environment mutex poisoned".to_owned()))?;
    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }
    let env = ort::init()
        .with_name("stemforge-ai")
        .build()
        .map_err(|err| {
            CoreError::Inference(format!(
                "failed to initialize ONNX Runtime environment: {err}"
            ))
        })?;
    *guard = Some(env.clone());
    Ok(env)
}

fn default_physical_intra_threads() -> usize {
    let logical = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(4);
    (logical / 2).clamp(1, 8)
}

/// Configuration for [`OrtStemSeparator`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeparatorConfig {
    pub backend: ExecutionBackend,
    pub memory_profile: MemoryProfile,
    pub intra_threads: Option<usize>,
    pub manifest: ModelManifest,
    pub model_path: PathBuf,
}

impl SeparatorConfig {
    /// Build a safe default configuration for `model_path`:
    /// - `ExecutionBackend::Cpu` (verified faster than real-time, avoids DirectML bug & CoreML compile delay)
    /// - Automatic [`MemoryProfile`] via [`detect_recommended_memory_profile`]
    /// - Physical core heuristic `(logical / 2).clamp(1, 8)`
    /// - [`HTDEMUCS_4S_FP16`] manifest
    #[must_use]
    pub fn default_for_model(model_path: PathBuf) -> Self {
        Self {
            backend: ExecutionBackend::Cpu,
            memory_profile: detect_recommended_memory_profile(),
            intra_threads: Some(default_physical_intra_threads()),
            manifest: HTDEMUCS_4S_FP16,
            model_path,
        }
    }

    /// Resolve effective intra-op thread count (`>= 1`).
    #[must_use]
    pub fn resolved_intra_threads(&self) -> usize {
        self.intra_threads
            .unwrap_or_else(default_physical_intra_threads)
            .max(1)
    }
}

fn build_execution_provider(
    backend: ExecutionBackend,
    use_arena: bool,
) -> ExecutionProviderDispatch {
    match backend {
        ExecutionBackend::Cpu => {}
        ExecutionBackend::Cuda => {
            eprintln!(
                "[stemforge-ai] CUDA execution backend requested, but CUDA feature is not enabled in this build; falling back to CPU execution provider."
            );
        }
        ExecutionBackend::CoreMl => {
            eprintln!(
                "[stemforge-ai] CoreML execution backend requested, but CoreML feature is not enabled in this build; falling back to CPU execution provider."
            );
        }
    }
    CPU::default().with_arena_allocator(use_arena).build()
}

/// Lazily initialized ONNX Runtime HTDemucs 4-stem separator.
///
/// Applies Phase 0 verified ORT memory tuning (`GraphOptimizationLevel::Level3`,
/// `optimization.disable_specified_optimizers = "ConstantFolding"`, `inter_threads = 1`,
/// arena/memory-pattern toggled by [`MemoryProfile`]) to avoid the ~8 GiB session-load
/// RAM spike on FP16-weight HTDemucs models.
pub struct OrtStemSeparator {
    config: SeparatorConfig,
    session: Option<Session>,
}

impl OrtStemSeparator {
    /// Construct a separator with a lazily loaded ONNX session (zero disk I/O until first `separate`).
    #[must_use]
    pub fn new(config: SeparatorConfig) -> Self {
        Self {
            config,
            session: None,
        }
    }

    #[must_use]
    pub fn config(&self) -> &SeparatorConfig {
        &self.config
    }

    /// Returns `true` when an ONNX Runtime session is currently resident in memory.
    #[must_use]
    pub fn is_session_loaded(&self) -> bool {
        self.session.is_some()
    }

    /// Release the cached ONNX Runtime session to free RAM while idle.
    pub fn unload_session(&mut self) {
        self.session = None;
    }

    fn ensure_session_loaded(&mut self) -> Result<&mut Session, CoreError> {
        if self.session.is_none() {
            let env = shared_ort_environment()?;
            let use_arena = matches!(self.config.memory_profile, MemoryProfile::Balanced);
            let intra_threads = self.config.resolved_intra_threads();
            let ep = build_execution_provider(self.config.backend, use_arena);

            let session = Session::builder(&env)
                .map_err(|err| {
                    CoreError::Inference(format!("failed to create ONNX session builder: {err}"))
                })?
                .with_execution_providers([ep])
                .map_err(|err| {
                    CoreError::Inference(format!("failed to configure execution provider: {err}"))
                })?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|err| {
                    CoreError::Inference(format!("failed to set graph optimization level: {err}"))
                })?
                .with_memory_pattern(use_arena)
                .map_err(|err| {
                    CoreError::Inference(format!("failed to configure ORT memory pattern: {err}"))
                })?
                .with_config_entry("session.disable_prepacking", "0")
                .map_err(|err| {
                    CoreError::Inference(format!("failed to configure ORT prepacking: {err}"))
                })?
                .with_config_entry(
                    "optimization.disable_specified_optimizers",
                    "ConstantFolding",
                )
                .map_err(|err| {
                    CoreError::Inference(format!(
                        "failed to disable ConstantFolding optimizer: {err}"
                    ))
                })?
                .with_intra_threads(intra_threads)
                .map_err(|err| {
                    CoreError::Inference(format!("failed to set ORT intra-op threads: {err}"))
                })?
                .with_inter_threads(1)
                .map_err(|err| {
                    CoreError::Inference(format!("failed to set ORT inter-op threads: {err}"))
                })?
                .commit_from_file(&self.config.model_path)
                .map_err(|err| {
                    CoreError::Inference(format!(
                        "failed to load ONNX model '{}': {err}",
                        self.config.model_path.display()
                    ))
                })?;

            self.session = Some(session);
        }

        self.session.as_mut().ok_or_else(|| {
            CoreError::Inference("ONNX session was unexpectedly unavailable after load".to_owned())
        })
    }
}

impl StemSeparator for OrtStemSeparator {
    fn separate(
        &mut self,
        input_44k: &StereoBuffer,
        cancel: &AtomicBool,
        on_progress: &mut dyn FnMut(SeparationProgress),
    ) -> Result<[StereoBuffer; 4], CoreError> {
        let manifest = self.config.manifest;

        if input_44k.sample_rate() != manifest.sample_rate {
            return Err(CoreError::InvalidAudio(format!(
                "model '{}' requires {} Hz stereo input, got {} Hz",
                manifest.id,
                manifest.sample_rate,
                input_44k.sample_rate()
            )));
        }

        let offsets = compute_chunk_offsets(
            input_44k.frames(),
            manifest.segment_samples,
            manifest.overlap_samples,
        )?;
        let total_chunks = offsets.len();

        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::Cancelled);
        }

        if input_44k.is_empty() {
            on_progress(SeparationProgress {
                completed_chunks: 0,
                total_chunks: 0,
                stage: SeparationStage::Finalizing,
            });
            let sr = input_44k.sample_rate();
            return Ok([
                StereoBuffer::new(sr, Vec::new(), Vec::new())?,
                StereoBuffer::new(sr, Vec::new(), Vec::new())?,
                StereoBuffer::new(sr, Vec::new(), Vec::new())?,
                StereoBuffer::new(sr, Vec::new(), Vec::new())?,
            ]);
        }

        if self.session.is_none() {
            on_progress(SeparationProgress {
                completed_chunks: 0,
                total_chunks,
                stage: SeparationStage::LoadingSession,
            });
        }

        let session = self.ensure_session_loaded()?;

        if cancel.load(Ordering::Relaxed) {
            return Err(CoreError::Cancelled);
        }

        on_progress(SeparationProgress {
            completed_chunks: 0,
            total_chunks,
            stage: SeparationStage::InferringChunks,
        });

        let segment_samples = manifest.segment_samples;
        let overlap_samples = manifest.overlap_samples;
        let expected_segment_i64 = i64::try_from(segment_samples).map_err(|_| {
            CoreError::InvalidAudio(format!(
                "segment_samples {segment_samples} exceeds i64::MAX"
            ))
        })?;

        let (stems, chunks_done) = run_chunked_ola(
            input_44k,
            segment_samples,
            overlap_samples,
            cancel,
            |chunk_in, chunk_idx, total| {
                let tensor = TensorRef::from_array_view(([1usize, 2, segment_samples], chunk_in))
                    .map_err(|err| {
                    CoreError::Inference(format!("failed to wrap input tensor: {err}"))
                })?;
                let outputs = session.run(ort::inputs![tensor]).map_err(|err| {
                    CoreError::Inference(format!(
                        "ONNX inference failed on chunk {}/{total}: {err}",
                        chunk_idx + 1
                    ))
                })?;

                if outputs.len() == 0 {
                    return Err(CoreError::Inference(
                        "ONNX model returned zero outputs".to_owned(),
                    ));
                }
                let first_output = outputs.values().next().ok_or_else(|| {
                    CoreError::Inference("ONNX model returned zero outputs".to_owned())
                })?;

                let (shape, data) = first_output.try_extract_tensor::<f32>().map_err(|err| {
                    CoreError::Inference(format!("failed to extract f32 output tensor: {err}"))
                })?;

                let dims: &[i64] = shape;
                if dims != [1, 4, 2, expected_segment_i64] {
                    return Err(CoreError::Inference(format!(
                        "unexpected ONNX output tensor shape: expected [1, 4, 2, {expected_segment_i64}], got {dims:?}"
                    )));
                }

                on_progress(SeparationProgress {
                    completed_chunks: chunk_idx + 1,
                    total_chunks: total,
                    stage: SeparationStage::InferringChunks,
                });

                Ok(data.to_vec())
            },
        )?;

        on_progress(SeparationProgress {
            completed_chunks: chunks_done,
            total_chunks,
            stage: SeparationStage::Finalizing,
        });

        Ok(stems)
    }
}
