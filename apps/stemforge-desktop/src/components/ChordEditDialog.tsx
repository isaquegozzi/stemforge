import { useEffect, useId, useRef, useState } from "react";
import { RotateCcw, X } from "lucide-react";
import {
  QUALITY_LABELS,
  formatChordSymbol,
  formatTimecode,
  pitchClassName,
} from "../chords";
import {
  CHORD_QUALITIES,
  PITCH_CLASSES,
  type ChordEvent,
  type ChordQuality,
  type PitchClass,
} from "../types";

interface ChordEditDialogProps {
  open: boolean;
  chordIndex: number | null;
  chord: ChordEvent | null;
  pitchSemitones: number;
  preferFlats: boolean;
  onClose: () => void;
  onSave: (
    index: number,
    root: PitchClass | null,
    quality: ChordQuality,
    bass: PitchClass | null,
  ) => Promise<void>;
  onRevert: (index: number) => Promise<void>;
}

export function ChordEditDialog({
  open,
  chordIndex,
  chord,
  pitchSemitones,
  preferFlats,
  onClose,
  onSave,
  onRevert,
}: ChordEditDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();

  const [root, setRoot] = useState<PitchClass | null>("C");
  const [quality, setQuality] = useState<ChordQuality>("Major");
  const [bass, setBass] = useState<PitchClass | null>(null);
  const [busy, setBusy] = useState(false);

  // Sync draft state whenever a chord is selected
  useEffect(() => {
    if (open && chord) {
      setRoot(chord.root ?? "C");
      setQuality(chord.quality);
      setBass(chord.bass);
      setBusy(false);
    }
  }, [open, chord, chordIndex]);

  // Open/close native <dialog> via showModal()
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) {
      return;
    }
    if (open) {
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open]);

  const handleNativeClose = () => {
    const dialog = dialogRef.current;
    if (dialog) {
      dialog.returnValue = "";
    }
    onClose();
  };

  const previewChord = {
    root: quality === "NoChord" ? null : root,
    quality,
    bass: quality === "NoChord" ? null : bass,
  };

  const originalPreview = formatChordSymbol(previewChord, 0, preferFlats);
  const transposedPreview = formatChordSymbol(
    previewChord,
    pitchSemitones,
    preferFlats,
  );

  const handleSave = async () => {
    if (chordIndex === null || busy) {
      return;
    }
    setBusy(true);
    try {
      const effectiveRoot = quality === "NoChord" ? null : (root ?? "C");
      const effectiveBass =
        quality === "NoChord" || bass === effectiveRoot ? null : bass;
      await onSave(chordIndex, effectiveRoot, quality, effectiveBass);
      dialogRef.current?.close();
    } finally {
      setBusy(false);
    }
  };

  const handleRevert = async () => {
    if (chordIndex === null || busy) {
      return;
    }
    setBusy(true);
    try {
      await onRevert(chordIndex);
      dialogRef.current?.close();
    } finally {
      setBusy(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      onCancel={(e) => {
        if (busy) {
          e.preventDefault();
        }
      }}
      onClose={handleNativeClose}
    >
      <div className="flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div>
            <h1 id={titleId} className="text-base font-bold text-slate-100">
              Edit Chord
            </h1>
            {chord && (
              <p className="font-mono-tabular mt-0.5 text-xs text-slate-400">
                {formatTimecode(chord.start_sec)} –{" "}
                {formatTimecode(chord.end_sec)}
                {" · "}
                Confidence {Math.round(chord.confidence * 100)}%
              </p>
            )}
          </div>

          <button
            type="button"
            disabled={busy}
            onClick={() => dialogRef.current?.close()}
            aria-label="Close chord editor"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100 disabled:opacity-40"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        {/* Body */}
        <div className="space-y-4 p-5">
          {/* Live Symbol Preview */}
          <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-[#090c14] px-4 py-3">
            <div>
              <span className="block text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                Chord Symbol (Original Pitch)
              </span>
              <span className="mt-0.5 block text-3xl font-bold tracking-tight text-white">
                {originalPreview}
              </span>
            </div>

            {pitchSemitones !== 0 && (
              <div className="text-right">
                <span className="block text-[10px] font-semibold tracking-wider text-cyan-400 uppercase">
                  At{" "}
                  {pitchSemitones > 0 ? `+${pitchSemitones}` : pitchSemitones}{" "}
                  st
                </span>
                <span className="mt-0.5 block text-2xl font-bold text-cyan-300">
                  {transposedPreview}
                </span>
              </div>
            )}
          </div>

          {/* Root Picker */}
          <div>
            <span className="mb-1.5 block text-xs font-semibold text-slate-300">
              Root Note
            </span>
            <div className="grid grid-cols-6 gap-1.5">
              {PITCH_CLASSES.map((pc) => {
                const selected = quality !== "NoChord" && root === pc;
                return (
                  <button
                    key={pc}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => {
                      setRoot(pc);
                      if (quality === "NoChord") {
                        setQuality("Major");
                      }
                    }}
                    className={`rounded-lg border py-1.5 text-xs font-semibold transition ${
                      selected
                        ? "border-cyan-400 bg-cyan-400/20 text-cyan-200"
                        : "border-slate-800 bg-[#0c101b] text-slate-300 hover:border-slate-600 hover:text-white"
                    }`}
                  >
                    {pitchClassName(pc, preferFlats)}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Quality Picker */}
          <div>
            <span className="mb-1.5 block text-xs font-semibold text-slate-300">
              Quality
            </span>
            <div className="grid grid-cols-4 gap-1.5 sm:grid-cols-6">
              {CHORD_QUALITIES.map((q) => {
                const selected = quality === q;
                return (
                  <button
                    key={q}
                    type="button"
                    aria-pressed={selected}
                    onClick={() => setQuality(q)}
                    className={`rounded-lg border py-1.5 text-xs font-semibold transition ${
                      selected
                        ? "border-cyan-400 bg-cyan-400/20 text-cyan-200"
                        : "border-slate-800 bg-[#0c101b] text-slate-300 hover:border-slate-600 hover:text-white"
                    }`}
                  >
                    {QUALITY_LABELS[q]}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Slash Bass Picker */}
          <div>
            <span className="mb-1.5 block text-xs font-semibold text-slate-300">
              Slash Bass Note{" "}
              <span className="font-normal text-slate-500">
                (e.g. C/E, G/B)
              </span>
            </span>
            <div className="grid grid-cols-7 gap-1.5">
              <button
                type="button"
                disabled={quality === "NoChord"}
                aria-pressed={bass === null && quality !== "NoChord"}
                onClick={() => setBass(null)}
                className={`rounded-lg border py-1.5 text-xs font-semibold transition ${
                  bass === null && quality !== "NoChord"
                    ? "border-emerald-400/70 bg-emerald-500/15 text-emerald-200"
                    : "border-slate-800 bg-[#0c101b] text-slate-400 hover:border-slate-600 hover:text-white"
                } disabled:opacity-40`}
              >
                Root
              </button>
              {PITCH_CLASSES.map((pc) => {
                const selected = quality !== "NoChord" && bass === pc;
                return (
                  <button
                    key={pc}
                    type="button"
                    disabled={quality === "NoChord"}
                    aria-pressed={selected}
                    onClick={() => setBass(pc === root ? null : pc)}
                    className={`rounded-lg border py-1.5 text-xs font-semibold transition ${
                      selected
                        ? "border-cyan-400 bg-cyan-400/20 text-cyan-200"
                        : "border-slate-800 bg-[#0c101b] text-slate-300 hover:border-slate-600 hover:text-white"
                    } disabled:opacity-40`}
                  >
                    /{pitchClassName(pc, preferFlats)}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between gap-2 border-t border-slate-800 bg-[#0e1320] px-5 py-3.5">
          <div>
            {chord?.user_edited && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleRevert()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-xs font-semibold text-amber-300 transition hover:bg-amber-500/20 disabled:opacity-40"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                Revert to Auto
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => dialogRef.current?.close()}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-slate-300 transition hover:border-slate-500 hover:text-white"
            >
              Cancel
            </button>
            <button
              type="button"
              autoFocus
              disabled={busy}
              onClick={() => void handleSave()}
              className="rounded-lg bg-cyan-400 px-4 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-50"
            >
              {busy ? "Saving..." : "Save Chord"}
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
