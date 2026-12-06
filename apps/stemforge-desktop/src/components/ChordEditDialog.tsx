import {
  useEffect,
  useId,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
} from "react";
import {
  QUALITY_LABELS,
  formatChordParts,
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
import { CloseIcon, ResetIcon } from "./Icons";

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
  const pointerDownOnBackdropRef = useRef(false);
  const titleId = useId();

  const [root, setRoot] = useState<PitchClass | null>("C");
  const [quality, setQuality] = useState<ChordQuality>("Major");
  const [bass, setBass] = useState<PitchClass | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (open && chord) {
      setRoot(chord.root ?? "C");
      setQuality(chord.quality);
      setBass(chord.bass);
      setBusy(false);
    }
  }, [open, chord, chordIndex]);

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

  // Light-dismiss fallback for engines without native `<dialog closedby>` (e.g. WebKitGTK/Safari)
  const handleDialogPointerDown = (e: ReactMouseEvent<HTMLDialogElement>) => {
    pointerDownOnBackdropRef.current = e.target === dialogRef.current;
  };

  const handleDialogClick = (e: ReactMouseEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    const startedOnBackdrop = pointerDownOnBackdropRef.current;
    pointerDownOnBackdropRef.current = false;
    if (
      !dialog ||
      busy ||
      !startedOnBackdrop ||
      "closedBy" in HTMLDialogElement.prototype ||
      e.target !== dialog
    ) {
      return;
    }
    const rect = dialog.getBoundingClientRect();
    const inside =
      rect.top <= e.clientY &&
      e.clientY <= rect.top + rect.height &&
      rect.left <= e.clientX &&
      e.clientX <= rect.left + rect.width;
    if (!inside) {
      dialog.close();
    }
  };

  const previewChord = {
    root: quality === "NoChord" ? null : root,
    quality,
    bass: quality === "NoChord" ? null : bass,
  };
  const origParts = formatChordParts(previewChord, 0, preferFlats);
  const shiftedParts = formatChordParts(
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
      {...({ closedby: busy ? "none" : "any" } as Record<string, string>)}
      aria-labelledby={titleId}
      onPointerDown={handleDialogPointerDown}
      onClick={handleDialogClick}
      onCancel={(e) => {
        if (busy) {
          e.preventDefault();
        }
      }}
      onClose={handleNativeClose}
    >
      <div className="flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-4">
          <div>
            <h1
              id={titleId}
              className="text-[15px] font-semibold text-[var(--text-primary)]"
            >
              Edit Chord
            </h1>
            {chord && (
              <p className="font-mono-tabular mt-0.5 text-[11px] text-[var(--text-muted)]">
                {formatTimecode(chord.start_sec)} –{" "}
                {formatTimecode(chord.end_sec)} ·{" "}
                {Math.round(chord.confidence * 100)}% confidence
              </p>
            )}
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={() => dialogRef.current?.close()}
            aria-label="Close chord editor"
            className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--text-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] disabled:opacity-40"
          >
            <CloseIcon className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="space-y-5 p-5">
          {/* Live Symbol Preview */}
          <div className="flex items-center justify-between rounded-xl bg-[var(--bg-elevated)] px-4 py-3">
            <div>
              <span className="block text-[10px] font-semibold tracking-[0.08em] text-[var(--text-muted)] uppercase">
                Base Pitch
              </span>
              <div className="mt-1 flex items-baseline">
                <span className="text-3xl font-bold tracking-tight text-[var(--text-primary)]">
                  {origParts.rootText}
                </span>
                {origParts.suffixText && (
                  <span className="text-xl font-medium text-[var(--text-secondary)]">
                    {origParts.suffixText}
                  </span>
                )}
                {origParts.bassText && (
                  <span className="text-2xl font-bold text-[var(--accent)]">
                    /{origParts.bassText}
                  </span>
                )}
              </div>
            </div>

            {pitchSemitones !== 0 && (
              <div className="text-right">
                <span className="block text-[10px] font-semibold tracking-[0.08em] text-[var(--accent)] uppercase">
                  At {pitchSemitones > 0 ? `+${pitchSemitones}` : pitchSemitones}{" "}
                  st
                </span>
                <div className="mt-1 flex items-baseline justify-end">
                  <span className="text-2xl font-bold text-[var(--text-primary)]">
                    {shiftedParts.rootText}
                  </span>
                  {shiftedParts.suffixText && (
                    <span className="text-base font-medium text-[var(--text-secondary)]">
                      {shiftedParts.suffixText}
                    </span>
                  )}
                  {shiftedParts.bassText && (
                    <span className="text-xl font-bold text-[var(--accent)]">
                      /{shiftedParts.bassText}
                    </span>
                  )}
                </div>
              </div>
            )}
          </div>

          {/* Root Picker */}
          <div>
            <span className="mb-2 block text-[11px] font-semibold text-[var(--text-secondary)]">
              Root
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
                        ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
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
            <span className="mb-2 block text-[11px] font-semibold text-[var(--text-secondary)]">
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
                        ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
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
            <span className="mb-2 block text-[11px] font-semibold text-[var(--text-secondary)]">
              Slash Bass{" "}
              <span className="font-normal text-[var(--text-muted)]">
                (optional inversion, e.g. C/E)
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
                    ? "border-[var(--border-strong)] bg-[var(--bg-active)] text-[var(--text-primary)]"
                    : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-muted)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                } disabled:opacity-35`}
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
                        ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                    } disabled:opacity-35`}
                  >
                    /{pitchClassName(pc, preferFlats)}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between gap-2 border-t border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-5 py-3.5">
          <div>
            {chord?.user_edited && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleRevert()}
                className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-medium text-[var(--warn)] transition hover:bg-[var(--warn-soft)] disabled:opacity-40"
              >
                <ResetIcon className="h-3.5 w-3.5" />
                Revert to Auto
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => dialogRef.current?.close()}
              className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] disabled:opacity-40"
            >
              Cancel
            </button>
            <button
              type="button"
              autoFocus
              disabled={busy}
              onClick={() => void handleSave()}
              className="rounded-lg bg-[var(--accent)] px-4 py-1.5 text-xs font-semibold text-[var(--accent-contrast)] transition hover:bg-[var(--accent-hover)] disabled:opacity-50"
            >
              {busy ? "Saving..." : "Apply"}
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
}
