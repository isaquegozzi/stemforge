import {
  useEffect,
  useId,
  useRef,
  useState,
  type MouseEvent as ReactMouseEvent,
} from "react";
import { formatTimecode } from "../chords";
import {
  STEM_META,
  type ExportFormat,
  type ExportTargetDto,
  type LoopRegionState,
  type StemKind,
} from "../types";
import { CloseIcon, ExportIcon, StemIcon } from "./Icons";

interface ExportDialogProps {
  open: boolean;
  trackTitle: string;
  loopRegion: LoopRegionState;
  sampleRate: number;
  onClose: () => void;
  onExport: (options: {
    target: ExportTargetDto;
    format: ExportFormat;
    includeLoopOnly: boolean;
  }) => Promise<boolean>;
}

const TARGET_OPTIONS: ReadonlyArray<{
  value: ExportTargetDto;
  label: string;
  desc: string;
  stemKind: StemKind | null;
  colorVar: string;
}> = [
  {
    value: "mix",
    label: "Full Mix",
    desc: "Active faders, mute/solo, speed & pitch",
    stemKind: null,
    colorVar: "var(--accent)",
  },
  ...STEM_META.map((m) => ({
    value: m.exportTarget,
    label: m.label,
    desc: `Isolated ${m.label.toLowerCase()}`,
    stemKind: m.kind,
    colorVar: m.cssVar,
  })),
];

const FORMAT_OPTIONS: ReadonlyArray<{
  value: ExportFormat;
  label: string;
  detail: string;
}> = [
  {
    value: "Wav32Float",
    label: "WAV 32-bit",
    detail: "Float headroom",
  },
  {
    value: "Wav24Pcm",
    label: "WAV 24-bit",
    detail: "Studio PCM",
  },
  {
    value: "Flac16",
    label: "FLAC 16-bit",
    detail: "Lossless compact",
  },
];

export function ExportDialog({
  open,
  trackTitle,
  loopRegion,
  sampleRate,
  onClose,
  onExport,
}: ExportDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const pointerDownOnBackdropRef = useRef(false);
  const titleId = useId();
  const loopCheckboxId = useId();

  const [target, setTarget] = useState<ExportTargetDto>("mix");
  const [format, setFormat] = useState<ExportFormat>("Wav24Pcm");
  const [includeLoopOnly, setIncludeLoopOnly] = useState(false);
  const [exporting, setExporting] = useState(false);

  const hasValidLoop = loopRegion.endFrame > loopRegion.startFrame;

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) {
      return;
    }
    if (open) {
      if (!hasValidLoop) {
        setIncludeLoopOnly(false);
      }
      if (!dialog.open) {
        dialog.showModal();
      }
    } else if (dialog.open) {
      dialog.close();
    }
  }, [open, hasValidLoop]);

  const handleNativeClose = () => {
    const dialog = dialogRef.current;
    if (dialog) {
      dialog.returnValue = "";
    }
    onClose();
  };

  // Light-dismiss fallback for engines without native `<dialog closedby>`
  const handleDialogPointerDown = (e: ReactMouseEvent<HTMLDialogElement>) => {
    pointerDownOnBackdropRef.current = e.target === dialogRef.current;
  };

  const handleDialogClick = (e: ReactMouseEvent<HTMLDialogElement>) => {
    const dialog = dialogRef.current;
    const startedOnBackdrop = pointerDownOnBackdropRef.current;
    pointerDownOnBackdropRef.current = false;
    if (
      !dialog ||
      exporting ||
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

  const handleSubmit = async () => {
    if (exporting) {
      return;
    }
    setExporting(true);
    try {
      const exported = await onExport({
        target,
        format,
        includeLoopOnly: hasValidLoop && includeLoopOnly,
      });
      if (exported) {
        dialogRef.current?.close();
      }
    } finally {
      setExporting(false);
    }
  };

  const loopStartSec = loopRegion.startFrame / Math.max(1, sampleRate);
  const loopEndSec = loopRegion.endFrame / Math.max(1, sampleRate);

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: exporting ? "none" : "any" } as Record<string, string>)}
      aria-labelledby={titleId}
      onPointerDown={handleDialogPointerDown}
      onClick={handleDialogClick}
      onCancel={(e) => {
        if (exporting) {
          e.preventDefault();
        }
      }}
      onClose={handleNativeClose}
    >
      <div className="flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-4">
          <div className="min-w-0">
            <h1
              id={titleId}
              className="text-[15px] font-semibold text-[var(--text-primary)]"
            >
              Export Audio
            </h1>
            <p className="mt-0.5 truncate text-xs text-[var(--text-muted)]">
              {trackTitle}
            </p>
          </div>
          <button
            type="button"
            disabled={exporting}
            onClick={() => dialogRef.current?.close()}
            aria-label="Close export dialog"
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-[var(--text-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] disabled:opacity-40"
          >
            <CloseIcon className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="space-y-5 p-5">
          {/* Export Target */}
          <fieldset>
            <legend className="mb-2 text-[11px] font-semibold text-[var(--text-secondary)]">
              Source
            </legend>
            <div className="grid grid-cols-2 gap-1.5">
              {TARGET_OPTIONS.map((opt) => {
                const selected = target === opt.value;
                return (
                  <label
                    key={opt.value}
                    className={`flex cursor-pointer items-center gap-2.5 rounded-lg border px-3 py-2.5 transition has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-[var(--accent)] ${
                      selected
                        ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] hover:border-[var(--border-strong)]"
                    } ${opt.value === "mix" ? "col-span-2" : ""}`}
                  >
                    <input
                      type="radio"
                      name="export-target"
                      value={opt.value}
                      checked={selected}
                      disabled={exporting}
                      onChange={() => setTarget(opt.value)}
                      className="sr-only"
                    />
                    <span
                      className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md"
                      style={{
                        color: opt.colorVar,
                        backgroundColor: `color-mix(in srgb, ${opt.colorVar} 14%, transparent)`,
                      }}
                    >
                      {opt.stemKind ? (
                        <StemIcon kind={opt.stemKind} className="h-3.5 w-3.5" />
                      ) : (
                        <ExportIcon className="h-3.5 w-3.5" />
                      )}
                    </span>
                    <span className="min-w-0">
                      <span className="block text-xs font-semibold text-[var(--text-primary)]">
                        {opt.label}
                      </span>
                      <span className="block truncate text-[11px] text-[var(--text-muted)]">
                        {opt.desc}
                      </span>
                    </span>
                  </label>
                );
              })}
            </div>
          </fieldset>

          {/* Format Selection */}
          <fieldset>
            <legend className="mb-2 text-[11px] font-semibold text-[var(--text-secondary)]">
              Format
            </legend>
            <div className="grid grid-cols-3 gap-1.5">
              {FORMAT_OPTIONS.map((opt) => {
                const selected = format === opt.value;
                return (
                  <label
                    key={opt.value}
                    className={`flex cursor-pointer flex-col rounded-lg border px-3 py-2 transition has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-[var(--accent)] ${
                      selected
                        ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] hover:border-[var(--border-strong)]"
                    }`}
                  >
                    <input
                      type="radio"
                      name="export-format"
                      value={opt.value}
                      checked={selected}
                      disabled={exporting}
                      onChange={() => setFormat(opt.value)}
                      className="sr-only"
                    />
                    <span className="text-xs font-semibold text-[var(--text-primary)]">
                      {opt.label}
                    </span>
                    <span className="mt-0.5 text-[10px] text-[var(--text-muted)]">
                      {opt.detail}
                    </span>
                  </label>
                );
              })}
            </div>
          </fieldset>

          {/* A-B Loop Range Option */}
          <label
            htmlFor={loopCheckboxId}
            className={`flex items-center gap-2.5 rounded-lg bg-[var(--bg-elevated)] px-3.5 py-2.5 text-xs ${
              hasValidLoop
                ? "cursor-pointer text-[var(--text-primary)]"
                : "cursor-not-allowed text-[var(--text-muted)]"
            }`}
          >
            <input
              id={loopCheckboxId}
              type="checkbox"
              checked={hasValidLoop && includeLoopOnly}
              disabled={!hasValidLoop || exporting}
              onChange={(e) => setIncludeLoopOnly(e.target.checked)}
              style={{ accentColor: "var(--accent)" }}
              className="h-4 w-4 rounded"
            />
            <span>
              <span className="font-medium">Export A–B loop only</span>
              <span className="font-mono-tabular ml-2 text-[11px] text-[var(--text-muted)]">
                {hasValidLoop
                  ? `${formatTimecode(loopStartSec)} – ${formatTimecode(loopEndSec)}`
                  : "no loop range set"}
              </span>
            </span>
          </label>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 border-t border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-5 py-3.5">
          <button
            type="button"
            disabled={exporting}
            onClick={() => dialogRef.current?.close()}
            className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] disabled:opacity-40"
          >
            Cancel
          </button>
          <button
            type="button"
            autoFocus
            disabled={exporting}
            onClick={() => void handleSubmit()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-4 py-1.5 text-xs font-semibold text-[var(--accent-contrast)] transition hover:bg-[var(--accent-hover)] disabled:opacity-50"
          >
            <ExportIcon className="h-3.5 w-3.5" />
            {exporting ? "Rendering..." : "Choose File & Export"}
          </button>
        </div>
      </div>
    </dialog>
  );
}
