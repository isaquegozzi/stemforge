export type StemKind = "Drums" | "Bass" | "Other" | "Vocals";

export const STEM_ORDER: readonly StemKind[] = [
  "Drums",
  "Bass",
  "Other",
  "Vocals",
] as const;

export interface StemVisualMeta {
  readonly kind: StemKind;
  readonly index: 0 | 1 | 2 | 3;
  readonly label: string;
  readonly shortLabel: string;
  readonly color: string;
  readonly glow: string;
  readonly mutedColor: string;
  readonly badgeBg: string;
  readonly exportTarget: ExportTargetDto;
}

export const STEM_META: readonly [
  StemVisualMeta,
  StemVisualMeta,
  StemVisualMeta,
  StemVisualMeta,
] = [
  {
    kind: "Drums",
    index: 0,
    label: "Drums",
    shortLabel: "DRM",
    color: "#f59e0b",
    glow: "#fbbf24",
    mutedColor: "rgba(245, 158, 11, 0.22)",
    badgeBg: "rgba(245, 158, 11, 0.16)",
    exportTarget: "drums",
  },
  {
    kind: "Bass",
    index: 1,
    label: "Bass",
    shortLabel: "BAS",
    color: "#a855f7",
    glow: "#c084fc",
    mutedColor: "rgba(168, 85, 247, 0.22)",
    badgeBg: "rgba(168, 85, 247, 0.16)",
    exportTarget: "bass",
  },
  {
    kind: "Other",
    index: 2,
    label: "Other",
    shortLabel: "OTH",
    color: "#22d3ee",
    glow: "#67e8f9",
    mutedColor: "rgba(34, 211, 238, 0.22)",
    badgeBg: "rgba(34, 211, 238, 0.16)",
    exportTarget: "other",
  },
  {
    kind: "Vocals",
    index: 3,
    label: "Vocals",
    shortLabel: "VOX",
    color: "#10b981",
    glow: "#34d399",
    mutedColor: "rgba(16, 185, 129, 0.22)",
    badgeBg: "rgba(16, 185, 129, 0.16)",
    exportTarget: "vocals",
  },
] as const;

export type PitchClass =
  | "C"
  | "Cs"
  | "D"
  | "Ds"
  | "E"
  | "F"
  | "Fs"
  | "G"
  | "Gs"
  | "A"
  | "As"
  | "B";

export const PITCH_CLASSES: readonly PitchClass[] = [
  "C",
  "Cs",
  "D",
  "Ds",
  "E",
  "F",
  "Fs",
  "G",
  "Gs",
  "A",
  "As",
  "B",
] as const;

export type ChordQuality =
  | "Major"
  | "Minor"
  | "Dominant7"
  | "Major7"
  | "Minor7"
  | "Diminished"
  | "Augmented"
  | "Sus2"
  | "Sus4"
  | "Power5"
  | "NoChord";

export const CHORD_QUALITIES: readonly ChordQuality[] = [
  "Major",
  "Minor",
  "Dominant7",
  "Major7",
  "Minor7",
  "Diminished",
  "Augmented",
  "Sus2",
  "Sus4",
  "Power5",
  "NoChord",
] as const;

export type ExportFormat = "Wav32Float" | "Wav24Pcm" | "Flac16";

export type ExportTargetDto = "mix" | "drums" | "bass" | "other" | "vocals";

/** Matches `stemforge_core::ChordEvent` snake_case serialization verbatim. */
export interface ChordEvent {
  start_sec: number;
  end_sec: number;
  root: PitchClass | null;
  quality: ChordQuality;
  bass: PitchClass | null;
  confidence: number;
  user_edited: boolean;
}

/** Matches `stemforge_core::BeatGrid` snake_case serialization verbatim. */
export interface BeatGrid {
  bpm: number;
  time_signature_num: number;
  beat_times_sec: number[];
  downbeat_indices: number[];
}

export interface ModelStatusDto {
  cached: boolean;
  modelName: string;
  expectedBytes: number;
  cachePath: string;
  licenseNotice: string;
  memoryProfile: string;
  audioReady: boolean;
  deviceSampleRate: number;
}

export interface DownloadProgressEvent {
  downloadedBytes: number;
  totalBytes: number | null;
  percent: number;
}

export interface PipelineProgressEvent {
  stage: string;
  percent: number;
  completedChunks: number;
  totalChunks: number;
  message: string;
}

export interface WaveformPeaksDto {
  framesPerBucket: number;
  min: number[];
  max: number[];
}

export interface TrackLoadedDto {
  id: number;
  title: string;
  sampleRate: number;
  frames: number;
  durationSecs: number;
  peaks: [
    WaveformPeaksDto,
    WaveformPeaksDto,
    WaveformPeaksDto,
    WaveformPeaksDto,
  ];
  keyRoot: PitchClass;
  keyIsMinor: boolean;
  beatGrid: BeatGrid;
  chords: ChordEvent[];
}

export interface ExportRequestDto {
  outputPath: string;
  format: ExportFormat;
  target: ExportTargetDto;
  includeLoopOnly: boolean;
}

export interface StemChannelState {
  gain: number;
  mute: boolean;
  solo: boolean;
}

export interface LoopRegionState {
  enabled: boolean;
  startFrame: number;
  endFrame: number;
}

/** Exact size in bytes of the frozen 60 Hz binary telemetry frame from `src-tauri`. */
export const TELEMETRY_PACKET_BYTES = 64;

export type RawTelemetryPayload = ArrayBuffer | Uint8Array | readonly number[];

export interface AudioTelemetryPacket {
  trackId: number;
  playheadFrame: number;
  flags: number;
  isPlaying: boolean;
  underrunCount: number;
  /** Stereo peak pairs ordered `[Drums, Bass, Other, Vocals]`. */
  stemPeaks: [
    [number, number],
    [number, number],
    [number, number],
    [number, number],
  ];
  masterPeaks: [number, number];
}

export function createEmptyTelemetry(): AudioTelemetryPacket {
  return {
    trackId: 0,
    playheadFrame: 0,
    flags: 0,
    isPlaying: false,
    underrunCount: 0,
    stemPeaks: [
      [0, 0],
      [0, 0],
      [0, 0],
      [0, 0],
    ],
    masterPeaks: [0, 0],
  };
}

/**
 * Decode a 64-byte little-endian binary telemetry frame emitted at 60 Hz by `src-tauri`.
 * Gracefully handles `ArrayBuffer`, `Uint8Array` (including slices with non-zero byteOffset),
 * and serialized `number[]` payloads.
 */
export function decodeTelemetryPacket(
  data: RawTelemetryPayload,
): AudioTelemetryPacket | null {
  let view: DataView;

  if (data instanceof ArrayBuffer) {
    if (data.byteLength < TELEMETRY_PACKET_BYTES) {
      return null;
    }
    view = new DataView(data);
  } else if (data instanceof Uint8Array) {
    if (data.byteLength < TELEMETRY_PACKET_BYTES) {
      return null;
    }
    view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  } else if (Array.isArray(data)) {
    if (data.length < TELEMETRY_PACKET_BYTES) {
      return null;
    }
    const bytes = new Uint8Array(TELEMETRY_PACKET_BYTES);
    for (let i = 0; i < TELEMETRY_PACKET_BYTES; i++) {
      bytes[i] = (data[i] ?? 0) & 0xff;
    }
    view = new DataView(bytes.buffer);
  } else {
    return null;
  }

  const trackId = Number(view.getBigUint64(0, true));
  const playheadFrame = Number(view.getBigUint64(8, true));
  const flags = view.getUint32(16, true);
  const underrunCount = view.getUint32(20, true);

  return {
    trackId,
    playheadFrame,
    flags,
    isPlaying: (flags & 1) !== 0,
    underrunCount,
    stemPeaks: [
      [view.getFloat32(24, true), view.getFloat32(28, true)],
      [view.getFloat32(32, true), view.getFloat32(36, true)],
      [view.getFloat32(40, true), view.getFloat32(44, true)],
      [view.getFloat32(48, true), view.getFloat32(52, true)],
    ],
    masterPeaks: [view.getFloat32(56, true), view.getFloat32(60, true)],
  };
}

/**
 * Encode a 64-byte little-endian binary telemetry frame matching the frozen IPC layout.
 * Used by standalone browser demo playback and unit tests.
 */
export function encodeTelemetryPacket(
  packet: AudioTelemetryPacket,
): ArrayBuffer {
  const buffer = new ArrayBuffer(TELEMETRY_PACKET_BYTES);
  const view = new DataView(buffer);

  view.setBigUint64(0, BigInt(Math.max(0, Math.trunc(packet.trackId))), true);
  view.setBigUint64(
    8,
    BigInt(Math.max(0, Math.trunc(packet.playheadFrame))),
    true,
  );
  const flags = packet.isPlaying ? packet.flags | 1 : packet.flags & ~1;
  view.setUint32(16, flags >>> 0, true);
  view.setUint32(20, Math.max(0, Math.trunc(packet.underrunCount)) >>> 0, true);

  view.setFloat32(24, packet.stemPeaks[0][0], true);
  view.setFloat32(28, packet.stemPeaks[0][1], true);
  view.setFloat32(32, packet.stemPeaks[1][0], true);
  view.setFloat32(36, packet.stemPeaks[1][1], true);
  view.setFloat32(40, packet.stemPeaks[2][0], true);
  view.setFloat32(44, packet.stemPeaks[2][1], true);
  view.setFloat32(48, packet.stemPeaks[3][0], true);
  view.setFloat32(52, packet.stemPeaks[3][1], true);
  view.setFloat32(56, packet.masterPeaks[0], true);
  view.setFloat32(60, packet.masterPeaks[1], true);

  return buffer;
}
