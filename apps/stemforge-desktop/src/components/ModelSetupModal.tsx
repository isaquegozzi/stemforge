import { useEffect, useId, useRef } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  HardDrive,
  ShieldCheck,
  X,
} from "lucide-react";
import { formatMiB } from "../chords";
import type { DownloadProgressEvent, ModelStatusDto } from "../types";

interface ModelSetupModalProps {
  open: boolean;
  modelStatus: ModelStatusDto | null;
  downloading: boolean;
  progress: DownloadProgressEvent | null;
  error: string | null;
  onStartDownload: () => void;
  onCancelDownload: () => void;
  onClose: () => void;
}

export function ModelSetupModal({
  open,
  modelStatus,
  downloading,
  progress,
  error,
  onStartDownload,
  onCancelDownload,
  onClose,
}: ModelSetupModalProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();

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

  const expectedBytes = modelStatus?.expectedBytes ?? 165_612_636;
  const cached = modelStatus?.cached ?? false;
  const pct = Math.min(100, Math.max(0, progress?.percent ?? 0));
  const totalBytes = progress?.totalBytes ?? expectedBytes;

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      onCancel={(e) => {
        if (downloading) {
          e.preventDefault();
        }
      }}
      onClose={handleNativeClose}
    >
      <div className="flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-cyan-500/15 text-cyan-400">
              <Cpu className="h-4 w-4" aria-hidden="true" />
            </div>
            <div>
              <h1 id={titleId} className="text-base font-bold text-slate-100">
                Local AI Stem Engine Setup
              </h1>
              <p className="text-xs text-slate-400">
                HTDemucs 4-Stem ONNX · 100% Offline Inference
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={downloading}
            onClick={() => dialogRef.current?.close()}
            aria-label="Close model setup modal"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100 disabled:opacity-40"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </div>

        {/* Body */}
        <div className="space-y-4 p-5">
          {/* Status Card */}
          <div
            className={`flex items-start gap-3 rounded-xl border p-3.5 ${
              cached
                ? "border-emerald-500/35 bg-emerald-500/10"
                : "border-amber-500/35 bg-amber-500/10"
            }`}
          >
            {cached ? (
              <CheckCircle2
                className="mt-0.5 h-5 w-5 shrink-0 text-emerald-400"
                aria-hidden="true"
              />
            ) : (
              <Download
                className="mt-0.5 h-5 w-5 shrink-0 text-amber-400"
                aria-hidden="true"
              />
            )}
            <div className="min-w-0 text-xs">
              <p className="font-semibold text-slate-100">
                {cached
                  ? "HTDemucs ONNX weights verified and ready locally"
                  : `One-time download required (${formatMiB(expectedBytes)})`}
              </p>
              <p className="mt-1 leading-relaxed text-slate-300">
                {cached
                  ? "All stem separation runs entirely on your machine with zero cloud uploads or subscriptions."
                  : "StemForge downloads the open-source HTDemucs ONNX weights once to your local cache, verifies its SHA-256 checksum, and runs offline forever."}
              </p>
            </div>
          </div>

          {/* Model Metadata */}
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <div className="rounded-lg border border-slate-800 bg-[#090c14] p-3">
              <span className="flex items-center gap-1.5 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                <HardDrive className="h-3 w-3 text-cyan-400" aria-hidden="true" />
                Model Package
              </span>
              <p className="font-mono-tabular mt-1 font-semibold text-slate-200">
                {modelStatus?.modelName ?? "htdemucs_4s_v4.onnx"}
              </p>
              <p className="font-mono-tabular mt-0.5 text-[11px] text-slate-400">
                {formatMiB(expectedBytes)} · SHA-256 verified
              </p>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#090c14] p-3">
              <span className="flex items-center gap-1.5 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                <ShieldCheck
                  className="h-3 w-3 text-emerald-400"
                  aria-hidden="true"
                />
                Runtime Profile
              </span>
              <p className="mt-1 font-semibold text-slate-200">
                {modelStatus?.memoryProfile ?? "Balanced"}
              </p>
              <p className="font-mono-tabular mt-0.5 text-[11px] text-slate-400">
                Audio:{" "}
                {modelStatus === null
                  ? "Initializing"
                  : modelStatus.audioReady
                    ? `${modelStatus.deviceSampleRate} Hz Ready`
                    : "Offline"}
              </p>
            </div>
          </div>

          {modelStatus?.cachePath && (
            <div className="rounded-lg border border-slate-800/80 bg-[#090c14] px-3 py-2">
              <span className="block text-[10px] font-semibold tracking-wider text-slate-500 uppercase">
                Local Cache Path
              </span>
              <p className="font-mono-tabular mt-0.5 truncate text-[11px] text-slate-300">
                {modelStatus.cachePath}
              </p>
            </div>
          )}

          {/* Download Progress */}
          {downloading && (
            <div className="space-y-2 rounded-xl border border-cyan-500/30 bg-cyan-500/5 p-3.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-cyan-300">
                  {pct >= 99
                    ? "Verifying SHA-256 checksum..."
                    : "Downloading HTDemucs ONNX weights..."}
                </span>
                <span className="font-mono-tabular font-bold text-slate-100">
                  {pct.toFixed(1)}%
                </span>
              </div>

              <div className="h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-[width] duration-150"
                  style={{ width: `${pct}%` }}
                />
              </div>

              <progress value={pct} max={100} className="sr-only">
                {pct.toFixed(1)}%
              </progress>

              <p className="font-mono-tabular text-[11px] text-slate-400">
                {formatMiB(progress?.downloadedBytes ?? 0)} /{" "}
                {formatMiB(totalBytes)}
              </p>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200"
            >
              {error}
            </div>
          )}

          {/* License Notice */}
          <p className="text-[11px] leading-relaxed text-slate-400">
            {modelStatus?.licenseNotice ??
              "HTDemucs weights (MIT / Meta Research) are downloaded on demand and executed locally via ONNX Runtime."}
          </p>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 border-t border-slate-800 bg-[#0e1320] px-5 py-3.5">
          {downloading ? (
            <button
              type="button"
              onClick={onCancelDownload}
              className="rounded-lg border border-rose-500/50 bg-rose-500/15 px-4 py-1.5 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25"
            >
              Cancel Download
            </button>
          ) : cached ? (
            <button
              type="button"
              autoFocus
              onClick={() => dialogRef.current?.close()}
              className="rounded-lg bg-cyan-400 px-4 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300"
            >
              Done
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={() => dialogRef.current?.close()}
                className="rounded-lg border border-slate-700 bg-slate-900 px-3.5 py-1.5 text-xs font-semibold text-slate-300 transition hover:border-slate-500 hover:text-white"
              >
                Later
              </button>
              <button
                type="button"
                autoFocus
                onClick={onStartDownload}
                className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-400 px-4 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300"
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                Download Model ({formatMiB(expectedBytes)})
              </button>
            </>
          )}
        </div>
      </div>
    </dialog>
  );
}
