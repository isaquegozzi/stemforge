import { Channel, invoke, isTauri } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open, save } from "@tauri-apps/plugin-dialog";
import {
  STEM_ORDER,
  createEmptyTelemetry,
  decodeTelemetryPacket,
  encodeTelemetryPacket,
  type AudioTelemetryPacket,
  type BeatGrid,
  type ChordEvent,
  type ChordQuality,
  type DownloadProgressEvent,
  type ExportFormat,
  type ExportRequestDto,
  type LoopRegionState,
  type ModelStatusDto,
  type PipelineProgressEvent,
  type PitchClass,
  type RawTelemetryPayload,
  type StemChannelState,
  type StemKind,
  type TrackLoadedDto,
  type WaveformPeaksDto,
} from "./types";

const DEMO_MODEL_BYTES = 165_612_636; // 157.94 MiB exact HTDemucs ONNX weights size

export function isTauriRuntime(): boolean {
  try {
    return typeof window !== "undefined" && isTauri();
  } catch {
    return false;
  }
}

// --- Deterministic Browser Demo Engine (used ONLY outside Tauri runtime) ---

function buildDemoPeaks(
  seed: number,
  bucketCount: number,
  framesPerBucket: number,
  mode: "drums" | "bass" | "other" | "vocals",
): WaveformPeaksDto {
  const min: number[] = new Array<number>(bucketCount);
  const max: number[] = new Array<number>(bucketCount);

  for (let i = 0; i < bucketCount; i++) {
    const t = i / bucketCount;
    const beatPhase = (t * 64) % 1;
    const barPhase = (t * 16) % 1;
    const pseudo = Math.abs(Math.sin(i * 12.9898 + seed * 78.233));

    let env = 0.2;
    if (mode === "drums") {
      const kick = Math.exp(-beatPhase * 14) * 0.88;
      const snare =
        barPhase > 0.24 && barPhase < 0.34
          ? 0.78
          : barPhase > 0.74 && barPhase < 0.84
            ? 0.84
            : 0;
      const hat = ((t * 128) % 1 < 0.18 ? 0.25 : 0.08) * (0.6 + pseudo * 0.4);
      env = Math.min(0.98, Math.max(kick, snare, hat));
    } else if (mode === "bass") {
      const pulse = 0.45 + 0.38 * Math.sin(t * Math.PI * 32) ** 2;
      const groove = 0.65 + 0.35 * Math.cos(t * Math.PI * 8);
      env = Math.min(0.92, pulse * groove * (0.8 + pseudo * 0.2));
    } else if (mode === "other") {
      const pad = 0.35 + 0.35 * Math.sin(t * Math.PI * 16 + 0.6) ** 2;
      const shimmer = 0.15 * Math.sin(t * Math.PI * 64 + seed);
      env = Math.min(0.86, Math.max(0.12, pad + shimmer + pseudo * 0.14));
    } else {
      const phrase =
        (t > 0.06 && t < 0.44) || (t > 0.5 && t < 0.92)
          ? 0.52 + 0.34 * Math.sin(t * Math.PI * 24) ** 2
          : 0.04;
      env = Math.min(0.9, phrase * (0.75 + pseudo * 0.25));
    }

    const asym = 0.92 + 0.08 * Math.cos(i * 0.37 + seed);
    max[i] = Number((env * asym).toFixed(4));
    min[i] = Number((-env * (2 - asym)).toFixed(4));
  }

  return { framesPerBucket, min, max };
}

export function createDemoTrack(
  title = "Midnight Session (Interactive Preview)",
): TrackLoadedDto {
  const sampleRate = 44_100;
  const durationSecs = 32.0;
  const frames = Math.round(sampleRate * durationSecs);
  const bucketCount = 640;
  const framesPerBucket = Math.floor(frames / bucketCount);

  const beatTimes: number[] = [];
  const downbeats: number[] = [];
  for (let b = 0; b < 64; b++) {
    beatTimes.push(b * 0.5); // 120 BPM
    if (b % 4 === 0) {
      downbeats.push(b);
    }
  }

  const beatGrid: BeatGrid = {
    bpm: 120.0,
    time_signature_num: 4,
    beat_times_sec: beatTimes,
    downbeat_indices: downbeats,
  };

  const progression: Array<{
    root: PitchClass | null;
    quality: ChordQuality;
    bass: PitchClass | null;
    confidence: number;
  }> = [
    { root: "C", quality: "Major", bass: null, confidence: 0.96 },
    { root: "C", quality: "Major", bass: "E", confidence: 0.93 },
    { root: "F", quality: "Major7", bass: null, confidence: 0.94 },
    { root: "G", quality: "Major", bass: "B", confidence: 0.92 },
    { root: "A", quality: "Minor7", bass: null, confidence: 0.95 },
    { root: "C", quality: "Major", bass: "G", confidence: 0.9 },
    { root: "D", quality: "Minor7", bass: null, confidence: 0.94 },
    { root: "G", quality: "Dominant7", bass: null, confidence: 0.97 },
    { root: "C", quality: "Major", bass: null, confidence: 0.95 },
    { root: "E", quality: "Dominant7", bass: "Gs", confidence: 0.89 },
    { root: "A", quality: "Minor", bass: null, confidence: 0.96 },
    { root: "F", quality: "Major", bass: "A", confidence: 0.91 },
    { root: "C", quality: "Major", bass: "E", confidence: 0.93 },
    { root: "D", quality: "Minor7", bass: null, confidence: 0.94 },
    { root: "G", quality: "Sus4", bass: null, confidence: 0.88 },
    { root: "C", quality: "Major", bass: null, confidence: 0.98 },
  ];

  const chords: ChordEvent[] = progression.map((item, idx) => ({
    start_sec: idx * 2.0,
    end_sec: (idx + 1) * 2.0,
    root: item.root,
    quality: item.quality,
    bass: item.bass,
    confidence: item.confidence,
    user_edited: false,
  }));

  return {
    id: 1,
    title,
    sampleRate,
    frames,
    durationSecs,
    peaks: [
      buildDemoPeaks(1, bucketCount, framesPerBucket, "drums"),
      buildDemoPeaks(2, bucketCount, framesPerBucket, "bass"),
      buildDemoPeaks(3, bucketCount, framesPerBucket, "other"),
      buildDemoPeaks(4, bucketCount, framesPerBucket, "vocals"),
    ],
    keyRoot: "C",
    keyIsMinor: false,
    beatGrid,
    chords,
  };
}

class BrowserDemoBackend {
  modelCached = true;
  track: TrackLoadedDto = createDemoTrack();
  originalChords: ChordEvent[] = this.track.chords.map((c) => ({ ...c }));
  isPlaying = false;
  playheadFrame = 0;
  speed = 1.0;
  pitchSemitones = 0;
  transposeDrums = false;
  vocalFormantPreserve = true;
  masterGain = 1.0;
  metronomeEnabled = false;
  metronomeGain = 0.5;
  loop: LoopRegionState = { enabled: false, startFrame: 0, endFrame: 0 };
  stems: Record<StemKind, StemChannelState> = {
    Drums: { gain: 1.0, mute: false, solo: false },
    Bass: { gain: 1.0, mute: false, solo: false },
    Other: { gain: 1.0, mute: false, solo: false },
    Vocals: { gain: 1.0, mute: false, solo: false },
  };
  cancelled = false;
  private listeners = new Set<(packet: AudioTelemetryPacket) => void>();
  private timerId: number | null = null;
  private lastTickMs = 0;

  ensureTicker(): void {
    if (this.timerId !== null || typeof window === "undefined") {
      return;
    }
    this.lastTickMs = performance.now();
    this.timerId = window.setInterval(() => {
      const now = performance.now();
      const dtSec = Math.min(0.1, (now - this.lastTickMs) / 1000);
      this.lastTickMs = now;

      if (this.isPlaying && this.track.frames > 0) {
        this.playheadFrame += Math.round(
          dtSec * this.track.sampleRate * this.speed,
        );
        if (
          this.loop.enabled &&
          this.loop.endFrame > this.loop.startFrame &&
          this.playheadFrame >= this.loop.endFrame
        ) {
          this.playheadFrame = this.loop.startFrame;
        } else if (this.playheadFrame >= this.track.frames) {
          this.playheadFrame = 0;
        }
      }

      const packet = this.synthesizeTelemetryPacket();
      // Round-trip through the real 64-byte binary wire format so browser preview
      // exercises the exact same DataView decoder as Tauri IPC.
      const encoded = encodeTelemetryPacket(packet);
      const decoded = decodeTelemetryPacket(encoded);
      if (decoded) {
        for (const listener of this.listeners) {
          listener(decoded);
        }
      }
    }, 1000 / 60);
  }

  private synthesizeTelemetryPacket(): AudioTelemetryPacket {
    const anySolo = STEM_ORDER.some((k) => this.stems[k].solo);
    const stemPeaks: [
      [number, number],
      [number, number],
      [number, number],
      [number, number],
    ] = [
      [0, 0],
      [0, 0],
      [0, 0],
      [0, 0],
    ];
    let mixL = 0;
    let mixR = 0;

    if (this.isPlaying && this.track.frames > 0) {
      const norm = this.playheadFrame / this.track.frames;
      for (let idx = 0; idx < 4; idx++) {
        const kind = STEM_ORDER[idx] ?? "Drums";
        const st = this.stems[kind];
        const audible = !st.mute && (!anySolo || st.solo);
        const peaks = this.track.peaks[idx];
        if (!peaks) continue;
        const bucketIdx = Math.min(
          peaks.max.length - 1,
          Math.max(0, Math.floor(norm * peaks.max.length)),
        );
        const raw = Math.max(
          Math.abs(peaks.max[bucketIdx] ?? 0),
          Math.abs(peaks.min[bucketIdx] ?? 0),
        );
        const level = audible ? Math.min(1.25, raw * st.gain) : 0;
        const stereoJitter = 0.94 + 0.06 * Math.sin(norm * 240 + idx * 1.7);
        const l = level * stereoJitter;
        const r = level * (2 - stereoJitter);
        stemPeaks[idx] = [l, r];
        mixL += l * 0.42;
        mixR += r * 0.42;
      }
    }

    const masterL = Math.min(1.25, mixL * this.masterGain);
    const masterR = Math.min(1.25, mixR * this.masterGain);

    return {
      trackId: this.track.id,
      playheadFrame: this.playheadFrame,
      flags: this.isPlaying ? 1 : 0,
      isPlaying: this.isPlaying,
      underrunCount: 0,
      stemPeaks,
      masterPeaks: [masterL, masterR],
    };
  }

  subscribe(listener: (packet: AudioTelemetryPacket) => void): () => void {
    this.listeners.add(listener);
    this.ensureTicker();
    return () => {
      this.listeners.delete(listener);
      if (this.listeners.size === 0 && this.timerId !== null) {
        window.clearInterval(this.timerId);
        this.timerId = null;
      }
    };
  }
}

let demoBackendSingleton: BrowserDemoBackend | null = null;
function demoBackend(): BrowserDemoBackend {
  if (!demoBackendSingleton) {
    demoBackendSingleton = new BrowserDemoBackend();
  }
  return demoBackendSingleton;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

// --- Public Typed API Matching the Frozen Tauri 2 IPC Contract 100% ---

export async function getModelStatus(): Promise<ModelStatusDto> {
  if (!isTauriRuntime()) {
    const demo = demoBackend();
    return {
      cached: demo.modelCached,
      modelName: "htdemucs_4s_v4.onnx",
      expectedBytes: DEMO_MODEL_BYTES,
      cachePath: "local-cache/stemforge/models/htdemucs_4s_v4.onnx",
      licenseNotice:
        "HTDemucs weights (MIT / Meta Research) run 100% locally via ONNX Runtime — zero cloud uploads.",
      memoryProfile: "Balanced (~1.8 GiB peak)",
      audioReady: true,
      deviceSampleRate: 44_100,
    };
  }
  return invoke<ModelStatusDto>("get_model_status");
}

export async function downloadModel(
  onProgress: (event: DownloadProgressEvent) => void,
): Promise<ModelStatusDto> {
  if (!isTauriRuntime()) {
    const demo = demoBackend();
    demo.cancelled = false;
    const steps = 20;
    for (let i = 1; i <= steps; i++) {
      if (demo.cancelled) {
        throw new Error("Model download cancelled by user.");
      }
      await sleep(75);
      const percent = (i / steps) * 100;
      onProgress({
        downloadedBytes: Math.round((DEMO_MODEL_BYTES * i) / steps),
        totalBytes: DEMO_MODEL_BYTES,
        percent,
      });
    }
    demo.modelCached = true;
    return getModelStatus();
  }

  const channel = new Channel<DownloadProgressEvent>();
  channel.onmessage = onProgress;
  return invoke<ModelStatusDto>("download_model", { onProgress: channel });
}

export async function loadAndSeparateFile(
  path: string,
  onProgress: (event: PipelineProgressEvent) => void,
): Promise<TrackLoadedDto> {
  if (!isTauriRuntime()) {
    const demo = demoBackend();
    demo.cancelled = false;
    const totalChunks = 8;
    const fileLabel =
      path.split(/[\\/]/).pop()?.replace(/\.[^.]+$/, "") || "Studio Session";

    onProgress({
      stage: "decoding",
      percent: 8,
      completedChunks: 0,
      totalChunks,
      message: "Decoding stereo PCM to 44.1 kHz...",
    });
    await sleep(160);

    for (let chunk = 1; chunk <= totalChunks; chunk++) {
      if (demo.cancelled) {
        throw new Error("Separation cancelled by user.");
      }
      await sleep(110);
      onProgress({
        stage: "separating",
        percent: 15 + (chunk / totalChunks) * 70,
        completedChunks: chunk,
        totalChunks,
        message: `Separating HTDemucs stems (${chunk} / ${totalChunks} chunks)...`,
      });
    }

    onProgress({
      stage: "analyzingChords",
      percent: 94,
      completedChunks: totalChunks,
      totalChunks,
      message: "Extracting drum beat grid, bass F0, and slash chords...",
    });
    await sleep(150);

    const next = createDemoTrack(fileLabel);
    next.id = demo.track.id + 1;
    demo.track = next;
    demo.originalChords = next.chords.map((c) => ({ ...c }));
    demo.playheadFrame = 0;
    demo.isPlaying = false;
    return next;
  }

  const channel = new Channel<PipelineProgressEvent>();
  channel.onmessage = onProgress;
  return invoke<TrackLoadedDto>("load_and_separate_file", {
    path,
    onProgress: channel,
  });
}

export async function cancelActiveJob(): Promise<void> {
  if (!isTauriRuntime()) {
    demoBackend().cancelled = true;
    return;
  }
  await invoke<void>("cancel_active_job");
}

// Serialize Tauri telemetry channel registration so React StrictMode unmount/remount
// cycles can never complete out of order and overwrite a newer active channel.
let telemetryRegistrationQueue: Promise<void> = Promise.resolve();

export async function subscribeTelemetry(
  onPacket: (packet: AudioTelemetryPacket) => void,
): Promise<() => void> {
  if (!isTauriRuntime()) {
    return demoBackend().subscribe(onPacket);
  }

  let active = true;
  const channel = new Channel<RawTelemetryPayload>();
  channel.onmessage = (payload) => {
    if (!active) {
      return;
    }
    const decoded = decodeTelemetryPacket(payload);
    if (decoded) {
      onPacket(decoded);
    }
  };

  const registration = telemetryRegistrationQueue
    .catch(() => {})
    .then(async () => {
      if (!active) {
        return;
      }
      await invoke<void>("subscribe_telemetry", { channel });
    });
  telemetryRegistrationQueue = registration.catch(() => {});
  await registration;

  return () => {
    active = false;
    channel.onmessage = () => {};
  };
}

export async function setPlaying(playing: boolean): Promise<void> {
  if (!isTauriRuntime()) {
    demoBackend().isPlaying = playing;
    return;
  }
  await invoke<void>("set_playing", { playing });
}

export async function seekFrame(frame: number): Promise<void> {
  const clamped = Math.max(0, Math.round(frame));
  if (!isTauriRuntime()) {
    const demo = demoBackend();
    demo.playheadFrame = Math.min(demo.track.frames, clamped);
    return;
  }
  await invoke<void>("seek_frame", { frame: clamped });
}

export async function setStemState(
  stem: StemKind,
  gain: number,
  mute: boolean,
  solo: boolean,
): Promise<void> {
  if (!isTauriRuntime()) {
    demoBackend().stems[stem] = { gain, mute, solo };
    return;
  }
  await invoke<void>("set_stem_state", { stem, gain, mute, solo });
}

export async function setMasterGain(gain: number): Promise<void> {
  if (!isTauriRuntime()) {
    demoBackend().masterGain = gain;
    return;
  }
  await invoke<void>("set_master_gain", { gain });
}

export async function setSpeed(speed: number): Promise<void> {
  if (!isTauriRuntime()) {
    demoBackend().speed = speed;
    return;
  }
  await invoke<void>("set_speed", { speed });
}

export async function setPitchSemitones(semitones: number): Promise<void> {
  if (!isTauriRuntime()) {
    demoBackend().pitchSemitones = semitones;
    return;
  }
  await invoke<void>("set_pitch_semitones", { semitones });
}

export async function setTransposeDrums(transpose: boolean): Promise<void> {
  if (!isTauriRuntime()) {
    demoBackend().transposeDrums = transpose;
    return;
  }
  await invoke<void>("set_transpose_drums", { transpose });
}

export async function setVocalFormantPreserve(
  preserve: boolean,
): Promise<void> {
  if (!isTauriRuntime()) {
    demoBackend().vocalFormantPreserve = preserve;
    return;
  }
  await invoke<void>("set_vocal_formant_preserve", { preserve });
}

export async function setLoopRegion(
  enabled: boolean,
  startFrame: number,
  endFrame: number,
): Promise<void> {
  const start = Math.max(0, Math.round(startFrame));
  const end = Math.max(start, Math.round(endFrame));
  if (!isTauriRuntime()) {
    demoBackend().loop = { enabled, startFrame: start, endFrame: end };
    return;
  }
  await invoke<void>("set_loop_region", {
    enabled,
    startFrame: start,
    endFrame: end,
  });
}

export async function setMetronome(
  enabled: boolean,
  gain: number,
): Promise<void> {
  if (!isTauriRuntime()) {
    const demo = demoBackend();
    demo.metronomeEnabled = enabled;
    demo.metronomeGain = gain;
    return;
  }
  await invoke<void>("set_metronome", { enabled, gain });
}

export async function applyChordOverride(
  index: number,
  root: PitchClass | null,
  quality: ChordQuality,
  bass: PitchClass | null,
): Promise<ChordEvent[]> {
  if (!isTauriRuntime()) {
    const demo = demoBackend();
    const existing = demo.track.chords[index];
    if (!existing) {
      return demo.track.chords.slice();
    }
    const updated: ChordEvent = {
      ...existing,
      root: quality === "NoChord" ? null : root,
      quality,
      bass: quality === "NoChord" ? null : bass,
      user_edited: true,
    };
    demo.track.chords[index] = updated;
    return demo.track.chords.slice();
  }
  return invoke<ChordEvent[]>("apply_chord_override", {
    index,
    root,
    quality,
    bass,
  });
}

export async function revertChordOverride(
  index: number,
): Promise<ChordEvent[]> {
  if (!isTauriRuntime()) {
    const demo = demoBackend();
    const orig = demo.originalChords[index];
    if (!orig) {
      return demo.track.chords.slice();
    }
    const restored: ChordEvent = { ...orig, user_edited: false };
    demo.track.chords[index] = restored;
    return demo.track.chords.slice();
  }
  return invoke<ChordEvent[]>("revert_chord_override", {
    index,
  });
}

export async function exportAudio(request: ExportRequestDto): Promise<string> {
  if (!isTauriRuntime()) {
    await sleep(320);
    return request.outputPath;
  }
  return invoke<string>("export_audio", { request });
}

export async function openAudioFileDialog(): Promise<string | null> {
  if (!isTauriRuntime()) {
    return "preview-session.wav";
  }
  const selected = await open({
    title: "Open Audio Track",
    multiple: false,
    directory: false,
    filters: [
      {
        name: "Audio Files",
        extensions: ["mp3", "wav", "flac", "ogg", "m4a", "aac", "aiff"],
      },
    ],
  });
  if (typeof selected === "string" && selected.length > 0) {
    return selected;
  }
  return null;
}

export async function saveExportFileDialog(
  defaultFileName: string,
  format: ExportFormat,
): Promise<string | null> {
  const isFlac = format === "Flac16";
  const ext = isFlac ? "flac" : "wav";
  const suggested = defaultFileName.endsWith(`.${ext}`)
    ? defaultFileName
    : `${defaultFileName}.${ext}`;

  if (!isTauriRuntime()) {
    return suggested;
  }

  const chosen = await save({
    title: "Export StemForge Audio",
    defaultPath: suggested,
    filters: [
      {
        name: isFlac ? "FLAC Lossless Audio" : "WAV Audio",
        extensions: [ext],
      },
    ],
  });
  return typeof chosen === "string" && chosen.length > 0 ? chosen : null;
}

export async function subscribeFileDrop(handlers: {
  onHover: (hovering: boolean) => void;
  onDrop: (path: string) => void;
}): Promise<() => void> {
  if (!isTauriRuntime()) {
    const onDragOver = (e: DragEvent) => {
      e.preventDefault();
      handlers.onHover(true);
    };
    const onDragLeave = (e: DragEvent) => {
      if (e.relatedTarget === null) {
        handlers.onHover(false);
      }
    };
    const onDrop = (e: DragEvent) => {
      e.preventDefault();
      handlers.onHover(false);
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        handlers.onDrop(file.name);
      }
    };
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }

  const unlisten = await getCurrentWebview().onDragDropEvent((event) => {
    const payload = event.payload;
    if (payload.type === "enter" || payload.type === "over") {
      handlers.onHover(true);
    } else if (payload.type === "leave") {
      handlers.onHover(false);
    } else if (payload.type === "drop") {
      handlers.onHover(false);
      const firstPath = payload.paths[0];
      if (firstPath) {
        handlers.onDrop(firstPath);
      }
    }
  });
  return unlisten;
}

export { createEmptyTelemetry };
