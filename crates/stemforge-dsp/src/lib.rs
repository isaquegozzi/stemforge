//! StemForge real-time 4-stem DSP engine, pure-Rust audio I/O, FFT resampler,
//! zero-allocation metronome, offline mix exporter, and CPAL output host.

pub mod export;
pub mod host;
pub mod io;
pub mod metronome;
pub mod mixer;
pub mod resample;

pub use export::{
    ExportMixConfig, export_mix_to_file, export_single_stem_to_file, render_offline_mix,
};
pub use host::{AudioOutputHost, render_to_device_buffer};
pub use io::{
    MAX_CONSECUTIVE_DECODE_ERRORS, MAX_CONSECUTIVE_RESET_ERRORS, StemForgeEncoder, SymphoniaDecoder,
};
pub use metronome::{
    DOWNBEAT_DURATION_SEC, DOWNBEAT_FREQ_HZ, MetronomeSynth, REGULAR_BEAT_DURATION_SEC,
    REGULAR_BEAT_FREQ_HZ,
};
pub use mixer::{
    DEFAULT_COMMAND_CAPACITY, DEFAULT_RETIRED_CAPACITY, MAX_SUB_BLOCK, MixerHandle, MixerProcessor,
    create_mixer,
};
pub use resample::{resample_stems, resample_stereo};
