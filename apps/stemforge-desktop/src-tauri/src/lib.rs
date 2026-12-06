//! StemForge Tauri 2 desktop backend: lock-free 60 Hz binary telemetry streaming,
//! async worker orchestration for model download / ONNX stem separation / offline export,
//! and typed IPC commands bound to [`state::AppBackend`].

pub mod state;
pub mod telemetry;

use crate::state::{
    AppBackend, DownloadProgressEvent, ExportRequestDto, ModelStatusDto, PipelineProgressEvent,
    TrackLoadedDto,
};
use crate::telemetry::encode_telemetry_packet;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use stemforge_core::{ChordEvent, ChordQuality, PitchClass, StemKind};
use tauri::State;
use tauri::ipc::{Channel, InvokeResponseBody};

/// ~60 Hz binary telemetry frame interval while active playback or meter decay runs (16 ms).
const TELEMETRY_ACTIVE_INTERVAL: Duration = Duration::from_millis(16);
/// Low-overhead off-RT resource drain interval when paused and completely silent (64 ms).
const TELEMETRY_IDLE_INTERVAL: Duration = Duration::from_millis(64);
/// Minimum peak amplitude considered visually non-zero for live stereo meters.
const METER_ACTIVE_EPSILON: f32 = 1e-4;

type TelemetryChannelSlot = Arc<Mutex<Option<Channel<InvokeResponseBody>>>>;

#[tauri::command]
fn get_model_status(state: State<'_, Arc<AppBackend>>) -> Result<ModelStatusDto, String> {
    state.get_model_status().map_err(|err| err.to_string())
}

#[tauri::command]
async fn download_model(
    state: State<'_, Arc<AppBackend>>,
    on_progress: Channel<DownloadProgressEvent>,
) -> Result<ModelStatusDto, String> {
    let backend = Arc::clone(state.inner());
    tauri::async_runtime::spawn_blocking(move || {
        backend
            .download_model(&mut |ev| {
                let _ = on_progress.send(ev);
            })
            .map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| format!("model download task failed: {err}"))?
}

#[tauri::command]
async fn load_and_separate_file(
    state: State<'_, Arc<AppBackend>>,
    path: String,
    on_progress: Channel<PipelineProgressEvent>,
) -> Result<TrackLoadedDto, String> {
    let backend = Arc::clone(state.inner());
    tauri::async_runtime::spawn_blocking(move || {
        backend
            .load_and_separate_file(Path::new(&path), &mut |ev| {
                let _ = on_progress.send(ev);
            })
            .map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| format!("stem separation task failed: {err}"))?
}

#[tauri::command]
fn cancel_active_job(state: State<'_, Arc<AppBackend>>) -> Result<(), String> {
    state.cancel_active_job().map_err(|err| err.to_string())
}

#[tauri::command]
fn subscribe_telemetry(
    state: State<'_, TelemetryChannelSlot>,
    channel: Channel<InvokeResponseBody>,
) -> Result<(), String> {
    let mut guard = state
        .lock()
        .map_err(|_| "telemetry channel slot mutex poisoned".to_owned())?;
    *guard = Some(channel);
    Ok(())
}

#[tauri::command]
fn set_playing(state: State<'_, Arc<AppBackend>>, playing: bool) -> Result<(), String> {
    state.set_playing(playing).map_err(|err| err.to_string())
}

#[tauri::command]
fn seek_frame(state: State<'_, Arc<AppBackend>>, frame: u64) -> Result<(), String> {
    state.seek_frame(frame).map_err(|err| err.to_string())
}

#[tauri::command]
fn set_stem_state(
    state: State<'_, Arc<AppBackend>>,
    stem: StemKind,
    gain: f32,
    mute: bool,
    solo: bool,
) -> Result<(), String> {
    state
        .set_stem_state(stem, gain, mute, solo)
        .map_err(|err| err.to_string())
}

#[tauri::command]
fn set_master_gain(state: State<'_, Arc<AppBackend>>, gain: f32) -> Result<(), String> {
    state.set_master_gain(gain).map_err(|err| err.to_string())
}

#[tauri::command]
fn set_speed(state: State<'_, Arc<AppBackend>>, speed: f64) -> Result<(), String> {
    state.set_speed(speed).map_err(|err| err.to_string())
}

#[tauri::command]
fn set_pitch_semitones(state: State<'_, Arc<AppBackend>>, semitones: f32) -> Result<(), String> {
    state
        .set_pitch_semitones(semitones)
        .map_err(|err| err.to_string())
}

#[tauri::command]
fn set_transpose_drums(state: State<'_, Arc<AppBackend>>, transpose: bool) -> Result<(), String> {
    state
        .set_transpose_drums(transpose)
        .map_err(|err| err.to_string())
}

#[tauri::command]
fn set_vocal_formant_preserve(
    state: State<'_, Arc<AppBackend>>,
    preserve: bool,
) -> Result<(), String> {
    state
        .set_vocal_formant_preserve(preserve)
        .map_err(|err| err.to_string())
}

#[tauri::command]
fn set_loop_region(
    state: State<'_, Arc<AppBackend>>,
    enabled: bool,
    start_frame: u64,
    end_frame: u64,
) -> Result<(), String> {
    state
        .set_loop_region(enabled, start_frame, end_frame)
        .map_err(|err| err.to_string())
}

#[tauri::command]
fn set_metronome(
    state: State<'_, Arc<AppBackend>>,
    enabled: bool,
    gain: f32,
) -> Result<(), String> {
    state
        .set_metronome(enabled, gain)
        .map_err(|err| err.to_string())
}

#[tauri::command]
fn apply_chord_override(
    state: State<'_, Arc<AppBackend>>,
    index: usize,
    root: Option<PitchClass>,
    quality: ChordQuality,
    bass: Option<PitchClass>,
) -> Result<Vec<ChordEvent>, String> {
    state
        .apply_chord_override(index, root, quality, bass)
        .map_err(|err| err.to_string())
}

#[tauri::command]
fn revert_chord_override(
    state: State<'_, Arc<AppBackend>>,
    index: usize,
) -> Result<Vec<ChordEvent>, String> {
    state
        .revert_chord_override(index)
        .map_err(|err| err.to_string())
}

#[tauri::command]
async fn export_audio(
    state: State<'_, Arc<AppBackend>>,
    request: ExportRequestDto,
) -> Result<String, String> {
    let backend = Arc::clone(state.inner());
    tauri::async_runtime::spawn_blocking(move || {
        backend
            .export_audio(&request)
            .map_err(|err| err.to_string())
    })
    .await
    .map_err(|err| format!("audio export task failed: {err}"))?
}

fn spawn_telemetry_thread(
    backend: Arc<AppBackend>,
    telemetry_slot: TelemetryChannelSlot,
    stop: Arc<AtomicBool>,
) -> Option<JoinHandle<()>> {
    match thread::Builder::new()
        .name("stemforge-telemetry".to_owned())
        .spawn(move || {
            let mut last_channel_id: Option<u32> = None;
            let mut last_state: Option<(u64, usize, bool, u64)> = None;
            let mut last_had_signal = false;

            while !stop.load(Ordering::Relaxed) {
                let snapshot = backend.poll_and_drain_telemetry();
                let subscribed = telemetry_slot.lock().ok().and_then(|guard| guard.clone());
                let has_signal = snapshot.master_peaks[0] > METER_ACTIVE_EPSILON
                    || snapshot.master_peaks[1] > METER_ACTIVE_EPSILON
                    || snapshot
                        .stem_peaks
                        .iter()
                        .any(|p| p[0] > METER_ACTIVE_EPSILON || p[1] > METER_ACTIVE_EPSILON);
                let current_state = (
                    snapshot.track_id,
                    snapshot.playhead_frame,
                    snapshot.is_playing,
                    snapshot.underrun_count,
                );

                if let Some(channel) = subscribed {
                    let channel_changed = last_channel_id != Some(channel.id());
                    let state_changed = last_state != Some(current_state);
                    // Stream at 60 Hz during playback or live meter decay, and emit one clean
                    // zeroed frame right after audio settles; skip redundant idle IPC spam.
                    let should_send = channel_changed
                        || state_changed
                        || snapshot.is_playing
                        || has_signal
                        || last_had_signal;

                    if should_send {
                        let packet = encode_telemetry_packet(&snapshot);
                        if channel
                            .send(InvokeResponseBody::Raw(packet.to_vec()))
                            .is_err()
                        {
                            if let Ok(mut guard) = telemetry_slot.lock()
                                && guard.as_ref().is_some_and(|ch| ch.id() == channel.id())
                            {
                                *guard = None;
                            }
                            last_channel_id = None;
                        } else {
                            last_channel_id = Some(channel.id());
                            last_state = Some(current_state);
                            last_had_signal = has_signal;
                        }
                    }
                } else {
                    last_channel_id = None;
                }

                let sleep_for = if snapshot.is_playing || has_signal {
                    TELEMETRY_ACTIVE_INTERVAL
                } else {
                    TELEMETRY_IDLE_INTERVAL
                };
                thread::sleep(sleep_for);
            }
        }) {
        Ok(handle) => Some(handle),
        Err(err) => {
            eprintln!("[stemforge] failed to spawn 60 Hz telemetry thread: {err}");
            None
        }
    }
}

/// Launch the StemForge Tauri 2 desktop application.
pub fn run() {
    let backend = match AppBackend::new() {
        Ok(backend) => Arc::new(backend),
        Err(err) => {
            eprintln!("[stemforge] failed to initialize audio/AI backend: {err}");
            return;
        }
    };
    let telemetry_slot: TelemetryChannelSlot = Arc::new(Mutex::new(None));

    let app = match tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(Arc::clone(&backend))
        .manage(Arc::clone(&telemetry_slot))
        .invoke_handler(tauri::generate_handler![
            get_model_status,
            download_model,
            load_and_separate_file,
            cancel_active_job,
            subscribe_telemetry,
            set_playing,
            seek_frame,
            set_stem_state,
            set_master_gain,
            set_speed,
            set_pitch_semitones,
            set_transpose_drums,
            set_vocal_formant_preserve,
            set_loop_region,
            set_metronome,
            apply_chord_override,
            revert_chord_override,
            export_audio,
        ])
        .build(tauri::generate_context!())
    {
        Ok(app) => app,
        Err(err) => {
            eprintln!("[stemforge] failed to build Tauri application: {err}");
            return;
        }
    };

    let stop_telemetry = Arc::new(AtomicBool::new(false));
    let mut telemetry_thread = spawn_telemetry_thread(
        Arc::clone(&backend),
        Arc::clone(&telemetry_slot),
        Arc::clone(&stop_telemetry),
    );

    app.run(move |_app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            let _ = backend.cancel_active_job();
            stop_telemetry.store(true, Ordering::SeqCst);
            if let Ok(mut guard) = telemetry_slot.lock() {
                *guard = None;
            }
            if let Some(handle) = telemetry_thread.take() {
                let _ = handle.join();
            }
        }
    });
}
