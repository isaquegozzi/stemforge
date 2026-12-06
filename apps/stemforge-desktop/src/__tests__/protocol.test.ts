import { describe, expect, it } from "vitest";
import {
  findActiveChordIndex,
  formatChordSymbol,
  formatKeyLabel,
  formatMiB,
  formatTimecode,
  transposePitchClass,
} from "../chords";
import {
  TELEMETRY_PACKET_BYTES,
  decodeTelemetryPacket,
  encodeTelemetryPacket,
  type AudioTelemetryPacket,
  type ChordEvent,
} from "../types";

describe("64-byte binary telemetry protocol", () => {
  it("decodes exact little-endian 64-byte ArrayBuffer telemetry packets", () => {
    const buffer = new ArrayBuffer(TELEMETRY_PACKET_BYTES);
    const view = new DataView(buffer);

    view.setBigUint64(0, 42n, true); // trackId
    view.setBigUint64(8, 1_323_000n, true); // playheadFrame (30s @ 44.1kHz)
    view.setUint32(16, 0b0001, true); // flags: bit 0 = isPlaying
    view.setUint32(20, 3, true); // underrunCount

    // 8 stem peaks: [drumsL, drumsR, bassL, bassR, otherL, otherR, vocalsL, vocalsR]
    const stemFloats = [0.85, 0.75, 0.625, 0.5, 0.375, 0.25, 0.9, 0.95];
    stemFloats.forEach((v, idx) => view.setFloat32(24 + idx * 4, v, true));

    // 2 master peaks: [masterL, masterR]
    view.setFloat32(56, 0.92, true);
    view.setFloat32(60, 0.88, true);

    const decoded = decodeTelemetryPacket(buffer);
    expect(decoded).not.toBeNull();
    expect(decoded!.trackId).toBe(42);
    expect(decoded!.playheadFrame).toBe(1_323_000);
    expect(decoded!.flags).toBe(1);
    expect(decoded!.isPlaying).toBe(true);
    expect(decoded!.underrunCount).toBe(3);

    expect(decoded!.stemPeaks[0][0]).toBeCloseTo(0.85, 5);
    expect(decoded!.stemPeaks[0][1]).toBeCloseTo(0.75, 5);
    expect(decoded!.stemPeaks[1][0]).toBeCloseTo(0.625, 5);
    expect(decoded!.stemPeaks[1][1]).toBeCloseTo(0.5, 5);
    expect(decoded!.stemPeaks[2][0]).toBeCloseTo(0.375, 5);
    expect(decoded!.stemPeaks[2][1]).toBeCloseTo(0.25, 5);
    expect(decoded!.stemPeaks[3][0]).toBeCloseTo(0.9, 5);
    expect(decoded!.stemPeaks[3][1]).toBeCloseTo(0.95, 5);

    expect(decoded!.masterPeaks[0]).toBeCloseTo(0.92, 5);
    expect(decoded!.masterPeaks[1]).toBeCloseTo(0.88, 5);
  });

  it("decodes Uint8Array slices with non-zero byteOffset and plain number[] payloads", () => {
    const sample: AudioTelemetryPacket = {
      trackId: 7,
      playheadFrame: 88_200,
      flags: 0,
      isPlaying: false,
      underrunCount: 0,
      stemPeaks: [
        [0.1, 0.2],
        [0.3, 0.4],
        [0.5, 0.6],
        [0.7, 0.8],
      ],
      masterPeaks: [0.65, 0.72],
    };

    const raw = encodeTelemetryPacket(sample);

    // Embed inside a larger buffer with non-zero byteOffset
    const padded = new Uint8Array(TELEMETRY_PACKET_BYTES + 16);
    padded.set(new Uint8Array(raw), 8);
    const slice = padded.subarray(8, 8 + TELEMETRY_PACKET_BYTES);

    const fromSlice = decodeTelemetryPacket(slice);
    expect(fromSlice).not.toBeNull();
    expect(fromSlice!.trackId).toBe(7);
    expect(fromSlice!.playheadFrame).toBe(88_200);
    expect(fromSlice!.isPlaying).toBe(false);
    expect(fromSlice!.stemPeaks[3][1]).toBeCloseTo(0.8, 5);
    expect(fromSlice!.masterPeaks[1]).toBeCloseTo(0.72, 5);

    // Plain number[] serialization fallback
    const numberArray = Array.from(new Uint8Array(raw));
    const fromArray = decodeTelemetryPacket(numberArray);
    expect(fromArray).not.toBeNull();
    expect(fromArray!.trackId).toBe(7);
    expect(fromArray!.playheadFrame).toBe(88_200);
    expect(fromArray!.stemPeaks[1][0]).toBeCloseTo(0.3, 5);
    expect(fromArray!.masterPeaks[0]).toBeCloseTo(0.65, 5);
  });

  it("rejects truncated payloads gracefully by returning null", () => {
    expect(decodeTelemetryPacket(new ArrayBuffer(63))).toBeNull();
    expect(decodeTelemetryPacket(new Uint8Array(12))).toBeNull();
    expect(decodeTelemetryPacket([1, 2, 3])).toBeNull();
  });
});

describe("pitch class transposition & slash-chord symbol formatting", () => {
  it("transposes pitch classes accurately across positive, negative, and octave offsets", () => {
    expect(transposePitchClass("C", -1)).toBe("B");
    expect(transposePitchClass("C", 12)).toBe("C");
    expect(transposePitchClass("C", -12)).toBe("C");
    expect(transposePitchClass("E", -4)).toBe("C");
    expect(transposePitchClass("A", 3)).toBe("C");
    expect(transposePitchClass("G", -6)).toBe("Cs");
  });

  it("formats triads, sevenths, slash chords, sharp/flat enharmonics, and NoChord", () => {
    const cOverE: ChordEvent = {
      start_sec: 0,
      end_sec: 2,
      root: "C",
      quality: "Major",
      bass: "E",
      confidence: 0.95,
      user_edited: false,
    };

    expect(formatChordSymbol(cOverE, 0, false)).toBe("C/E");
    expect(formatChordSymbol(cOverE, 2, false)).toBe("D/F#");
    expect(formatChordSymbol(cOverE, -2, true)).toBe("Bb/D");
    expect(formatChordSymbol(cOverE, -2, false)).toBe("A#/D");

    const dMinor7: ChordEvent = {
      start_sec: 2,
      end_sec: 4,
      root: "D",
      quality: "Minor7",
      bass: null,
      confidence: 0.91,
      user_edited: false,
    };
    expect(formatChordSymbol(dMinor7, 0, false)).toBe("Dm7");
    expect(formatChordSymbol(dMinor7, -1, true)).toBe("Dbm7");
    expect(formatChordSymbol(dMinor7, -1, false)).toBe("C#m7");

    // Redundant bass equal to root omits slash notation
    const g7SameBass: ChordEvent = {
      start_sec: 4,
      end_sec: 6,
      root: "G",
      quality: "Dominant7",
      bass: "G",
      confidence: 0.9,
      user_edited: true,
    };
    expect(formatChordSymbol(g7SameBass, 0, false)).toBe("G7");
    expect(formatChordSymbol(g7SameBass, 3, true)).toBe("Bb7");

    // NoChord always renders "N" regardless of transposition or root/bass
    const noChord: ChordEvent = {
      start_sec: 6,
      end_sec: 8,
      root: null,
      quality: "NoChord",
      bass: null,
      confidence: 0.5,
      user_edited: false,
    };
    expect(formatChordSymbol(noChord, 4, true)).toBe("N");
    expect(
      formatChordSymbol({ ...cOverE, quality: "NoChord" }, -3, false),
    ).toBe("N");
  });

  it("formats transposed key labels, timecodes, MiB sizes, and active chord lookup", () => {
    expect(formatKeyLabel("C", false, 0, false)).toBe("C Major");
    expect(formatKeyLabel("A", true, -2, false)).toBe("G Minor");
    expect(formatKeyLabel("C", false, -2, true)).toBe("Bb Major");

    expect(formatTimecode(0)).toBe("00:00.0");
    expect(formatTimecode(65.49)).toBe("01:05.4");
    expect(formatMiB(165_612_096)).toBe("157.94 MiB");

    const chords: ChordEvent[] = [
      {
        start_sec: 0,
        end_sec: 2,
        root: "C",
        quality: "Major",
        bass: null,
        confidence: 0.9,
        user_edited: false,
      },
      {
        start_sec: 2,
        end_sec: 4,
        root: "G",
        quality: "Major",
        bass: "B",
        confidence: 0.92,
        user_edited: false,
      },
      {
        start_sec: 4,
        end_sec: 6,
        root: "A",
        quality: "Minor7",
        bass: null,
        confidence: 0.94,
        user_edited: false,
      },
    ];
    expect(findActiveChordIndex(chords, 0)).toBe(0);
    expect(findActiveChordIndex(chords, 1.99)).toBe(0);
    expect(findActiveChordIndex(chords, 2.0)).toBe(1);
    expect(findActiveChordIndex(chords, 5.5)).toBe(2);
    expect(findActiveChordIndex(chords, 9.0)).toBe(-1);
  });
});
