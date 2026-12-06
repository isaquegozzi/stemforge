import {
  PITCH_CLASSES,
  type ChordEvent,
  type ChordQuality,
  type PitchClass,
} from "./types";

const SHARP_NAMES: Record<PitchClass, string> = {
  C: "C",
  Cs: "C#",
  D: "D",
  Ds: "D#",
  E: "E",
  F: "F",
  Fs: "F#",
  G: "G",
  Gs: "G#",
  A: "A",
  As: "A#",
  B: "B",
};

const FLAT_NAMES: Record<PitchClass, string> = {
  C: "C",
  Cs: "Db",
  D: "D",
  Ds: "Eb",
  E: "E",
  F: "F",
  Fs: "Gb",
  G: "G",
  Gs: "Ab",
  A: "A",
  As: "Bb",
  B: "B",
};

const QUALITY_SUFFIX: Record<ChordQuality, string> = {
  Major: "",
  Minor: "m",
  Dominant7: "7",
  Major7: "maj7",
  Minor7: "m7",
  Diminished: "dim",
  Augmented: "aug",
  Sus2: "sus2",
  Sus4: "sus4",
  Power5: "5",
  NoChord: "N",
};

export const QUALITY_LABELS: Record<ChordQuality, string> = {
  Major: "Maj",
  Minor: "m",
  Dominant7: "7",
  Major7: "maj7",
  Minor7: "m7",
  Diminished: "dim",
  Augmented: "aug",
  Sus2: "sus2",
  Sus4: "sus4",
  Power5: "5",
  NoChord: "N",
};

const PITCH_INDEX: Record<PitchClass, number> = {
  C: 0,
  Cs: 1,
  D: 2,
  Ds: 3,
  E: 4,
  F: 5,
  Fs: 6,
  G: 7,
  Gs: 8,
  A: 9,
  As: 10,
  B: 11,
};

/** Transpose a pitch class by arbitrary positive or negative semitones (Euclidean mod 12). */
export function transposePitchClass(
  pc: PitchClass,
  semitones: number,
): PitchClass {
  const rounded = Math.round(semitones);
  const idx = (((PITCH_INDEX[pc] + rounded) % 12) + 12) % 12;
  return PITCH_CLASSES[idx] ?? "C";
}

export function pitchClassName(
  pc: PitchClass,
  preferFlats = false,
): string {
  return preferFlats ? FLAT_NAMES[pc] : SHARP_NAMES[pc];
}

export function chordQualitySuffix(quality: ChordQuality): string {
  return QUALITY_SUFFIX[quality];
}

export interface FormattedChordParts {
  rootText: string;
  suffixText: string;
  bassText: string | null;
  isNoChord: boolean;
}

/**
 * Split a formatted chord symbol into root, quality suffix, and optional slash bass
 * after live transposition so UI components can style slash bass distinctly.
 */
export function formatChordParts(
  chord: Pick<ChordEvent, "root" | "quality" | "bass">,
  transposeSemitones = 0,
  preferFlats = false,
): FormattedChordParts {
  if (chord.root === null || chord.quality === "NoChord") {
    return {
      rootText: "N",
      suffixText: "",
      bassText: null,
      isNoChord: true,
    };
  }

  const shiftedRoot = transposePitchClass(chord.root, transposeSemitones);
  const shiftedBass =
    chord.bass !== null
      ? transposePitchClass(chord.bass, transposeSemitones)
      : null;

  return {
    rootText: pitchClassName(shiftedRoot, preferFlats),
    suffixText: chordQualitySuffix(chord.quality),
    bassText:
      shiftedBass !== null && shiftedBass !== shiftedRoot
        ? pitchClassName(shiftedBass, preferFlats)
        : null,
    isNoChord: false,
  };
}

/**
 * Format a musician-readable chord symbol with live transposition and enharmonic preference.
 * Mirrors `stemforge_core::ChordEvent::transposed(s).display_symbol(prefer_flats)`.
 */
export function formatChordSymbol(
  chord: Pick<ChordEvent, "root" | "quality" | "bass">,
  transposeSemitones = 0,
  preferFlats = false,
): string {
  const parts = formatChordParts(chord, transposeSemitones, preferFlats);
  if (parts.isNoChord) {
    return "N";
  }
  return parts.bassText !== null
    ? `${parts.rootText}${parts.suffixText}/${parts.bassText}`
    : `${parts.rootText}${parts.suffixText}`;
}

export function formatKeyLabel(
  keyRoot: PitchClass,
  keyIsMinor: boolean,
  transposeSemitones = 0,
  preferFlats = false,
): string {
  const shifted = transposePitchClass(keyRoot, transposeSemitones);
  return `${pitchClassName(shifted, preferFlats)} ${keyIsMinor ? "Minor" : "Major"}`;
}

/** Binary search for the active chord index at `timeSec` (`-1` when none matches). */
export function findActiveChordIndex(
  chords: readonly ChordEvent[],
  timeSec: number,
): number {
  if (chords.length === 0 || !Number.isFinite(timeSec) || timeSec < 0) {
    return -1;
  }

  let lo = 0;
  let hi = chords.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const item = chords[mid];
    if (!item) {
      return -1;
    }
    if (timeSec < item.start_sec) {
      hi = mid - 1;
    } else if (timeSec >= item.end_sec) {
      lo = mid + 1;
    } else {
      return mid;
    }
  }

  const last = chords[chords.length - 1];
  if (last && timeSec >= last.start_sec && timeSec <= last.end_sec + 0.05) {
    return chords.length - 1;
  }
  return -1;
}

/** Format seconds into `MM:SS.t` studio timecode (tenths of a second). */
export function formatTimecode(seconds: number): string {
  const safe = Number.isFinite(seconds) && seconds > 0 ? seconds : 0;
  const totalTenths = Math.floor(safe * 10);
  const tenths = totalTenths % 10;
  const totalSeconds = Math.floor(totalTenths / 10);
  const secs = totalSeconds % 60;
  const mins = Math.floor(totalSeconds / 60);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

/** Format byte sizes into MiB with 2 decimals (e.g. `157.94 MiB`). */
export function formatMiB(bytes: number): string {
  const mib = Math.max(0, bytes) / (1024 * 1024);
  return `${mib.toFixed(2)} MiB`;
}
