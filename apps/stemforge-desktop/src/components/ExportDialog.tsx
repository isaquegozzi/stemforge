import { useEffect, useId, useRef, useState } from "react";
import { Download, Loader2, X } from "lucide-react";
import { formatTimecode } from "../chords";
import {
  STEM_META,
  type ExportFormat,
  type ExportTargetDto,
  type LoopRegionState,
} from "../types";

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
  dotColor: string;
}> = [
  {
    value: "mix",
    label: "Full Mix",
    desc: "Active faders, mute/solo, speed & pitch",
    dotColor: "#e2e8f0",
  },
  ...STEM_META.map((m) => ({
    value: m.exportTarget,
    label: m.label,
    desc: `Isolated ${m.label.toLowerCase()} stem`,
    dotColor: m.color,
  })),
];

const FORMAT_OPTIONS: ReadonlyArray<{
  value: ExportFormat;
  label: string;
  detail: string;
}> = [
  {
    value: "Wav32Float",
    label: "WAV 32-bit Float",
    detail: "Maximum headroom for DAWs",
  },
  {
    value: "Wav24Pcm",
    label: "WAV 24-bit PCM",
    detail: "Studio mastering standard",
  },
  {
    value: "Flac16",
    label: "FLAC 16-bit Lossless",
    detail: "Compact lossless archive",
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
      aria-labelledby={titleId}
      onCancel={(e) => {
        if (exporting) {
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
              Export Audio
            </h1>
            <p className="mt-0.5 max-w-[380px] truncate text-xs text-slate-400">
              {trackTitle}
            </p>
          </div>
          <button
            type="button"
            disabled={exporting}
            onClick={() => dialogRef.current?.close()}
            aria-label="Close export dialog"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100 disabled:opacity-40"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        {/* Body */}
        <div className="space-y-4 p-5">
          {/* Export Target */}
          <fieldset>
            <legend className="mb-2 text-xs font-semibold text-slate-300">
              Export Target
            </legend>
            <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
              {TARGET_OPTIONS.map((opt) => {
                const selected = target === opt.value;
                return (
                  <label
                    key={opt.value}
                    className={`flex cursor-pointer items-center gap-2.5 rounded-lg border px-3 py-2 transition has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-cyan-400 ${
                      selected
                        ? "border-cyan-400 bg-cyan-400/12"
                        : "border-slate-800 bg-[#0c101b] hover:border-slate-600"
                    } ${opt.value === "mix" ? "sm:col-span-2" : ""}`}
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
                      className="h-2.5 w-2.5 shrink-0 rounded-full"
                      style={{ backgroundColor: opt.dotColor }}
                      aria-hidden="true"
                    />
                    <span className="min-w-0">
                      <span className="block text-xs font-semibold text-slate-100">
                        {opt.label}
                      </span>
                      <span className="block truncate text-[11px] text-slate-400">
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
            <legend className="mb-2 text-xs font-semibold text-slate-300">
              Audio Format
            </legend>
            <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-3">
              {FORMAT_OPTIONS.map((opt) => {
                const selected = format === opt.value;
                return (
                  <label
                    key={opt.value}
                    className={`flex cursor-pointer flex-col rounded-lg border px-3 py-2 transition has-[:focus-visible]:outline-2 has-[:focus-visible]:outline-offset-2 has-[:focus-visible]:outline-cyan-400 ${
                      selected
                        ? "border-cyan-400 bg-cyan-400/12"
                        : "border-slate-800 bg-[#0c101b] hover:border-slate-600"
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
                    <span className="text-xs font-semibold text-slate-100">
                      {opt.label}
                    </span>
                    <span className="mt-0.5 text-[10px] text-slate-400">
                      {opt.detail}
                    </span>
                  </label>
                );
              })}
            </div>
          </fieldset>

          {/* A-B Loop Range Option */}
          <div className="rounded-lg border border-slate-800 bg-[#090c14] px-3.5 py-2.5">
            <label
              htmlFor={loopCheckboxId}
              className={`flex items-center gap-2.5 text-xs ${
                hasValidLoop
                  ? "cursor-pointer text-slate-200"
                  : "cursor-not-allowed text-slate-500"
              }`}
            >
              <input
                id={loopCheckboxId}
                type="checkbox"
                checked={hasValidLoop && includeLoopOnly}
                disabled={!hasValidLoop || exporting}
                onChange={(e) => setIncludeLoopOnly(e.target.checked)}
                className="h-4 w-4 rounded border-slate-600"
              />
              <span>
                <span className="font-semibold">Export A–B Loop Only</span>
                <span className="font-mono-tabular ml-2 text-[11px] text-slate-400">
                  {hasValidLoop
                    ? `${formatTimecode(loopStartSec)} – ${formatTimecode(loopEndSec)}`
                    : "(set a loop region first)"}
                </span>
              </span>
            </label>
          </div>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 border-t border-slate-800 bg-[#0e1320] px-5 py-3.5">
          <button
            type="button"
            disabled={exporting}
            onClick={() => dialogRef.current?.close()}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-slate-300 transition hover:border-slate-500 hover:text-white disabled:opacity-40"
          >
            Cancel
          </button>
          <button
            type="button"
            autoFocus
            disabled={exporting}
            onClick={() => void handleSubmit()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-400 px-4 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-50"
          >
            {exporting ? (
              <>
                <Loader2
                  className="h-3.5 w-3.5 animate-spin"
                  aria-hidden="true"
                />
                Rendering...
              </>
            ) : (
              <>
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Choose Destination &amp; Export
              </>
            )}
          </button>
        </div>
      </div>
    </dialog>
  );
}
