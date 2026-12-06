import { useEffect, useId, useRef, type MouseEvent as ReactMouseEvent } from "react";
import { formatMiB } from "../chords";
import type { DownloadProgressEvent, ModelStatusDto } from "../types";
import { CheckCircleIcon, CloseIcon, EngineIcon, ExportIcon } from "./Icons";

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
  const pointerDownOnBackdropRef = useRef(false);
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
      downloading ||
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

  const expectedBytes = modelStatus?.expectedBytes ?? 165_612_636;
  const cached = modelStatus?.cached ?? false;
  const pct = Math.min(100, Math.max(0, progress?.percent ?? 0));
  const totalBytes = progress?.totalBytes ?? expectedBytes;

  return (
    <dialog
      ref={dialogRef}
      {...({ closedby: downloading ? "none" : "any" } as Record<string, string>)}
      aria-labelledby={titleId}
      onPointerDown={handleDialogPointerDown}
      onClick={handleDialogClick}
      onCancel={(e) => {
        if (downloading) {
          e.preventDefault();
        }
      }}
      onClose={handleNativeClose}
    >
      <div className="flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-[var(--accent-soft)] text-[var(--accent)]">
              <EngineIcon className="h-4 w-4" />
            </span>
            <div>
              <h1
                id={titleId}
                className="text-[15px] font-semibold text-[var(--text-primary)]"
              >
                Local AI Engine
              </h1>
              <p className="text-[11px] text-[var(--text-muted)]">
                HTDemucs 4-Stem ONNX · 100% Offline
              </p>
            </div>
          </div>

          <button
            type="button"
            disabled={downloading}
            onClick={() => dialogRef.current?.close()}
            aria-label="Close model setup modal"
            className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--text-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] disabled:opacity-40"
          >
            <CloseIcon className="h-4 w-4" />
          </button>
        </div>

        {/* Body */}
        <div className="space-y-4 p-5">
          {/* Status Banner */}
          <div
            className="flex items-start gap-3 rounded-xl px-3.5 py-3 text-xs"
            style={{
              backgroundColor: cached ? "var(--ok-soft)" : "var(--warn-soft)",
            }}
          >
            <span
              className="mt-0.5 shrink-0"
              style={{ color: cached ? "var(--ok)" : "var(--warn)" }}
            >
              {cached ? (
                <CheckCircleIcon className="h-4 w-4" />
              ) : (
                <ExportIcon className="h-4 w-4" />
              )}
            </span>
            <div className="min-w-0">
              <p className="font-semibold text-[var(--text-primary)]">
                {cached
                  ? "Weights verified and ready offline"
                  : `One-time download (${formatMiB(expectedBytes)})`}
              </p>
              <p className="mt-0.5 leading-relaxed text-[var(--text-secondary)]">
                {cached
                  ? "All stem separation and chord analysis execute locally with zero cloud uploads."
                  : "StemForge downloads the HTDemucs ONNX weights once, verifies the SHA-256 hash, and runs locally forever."}
              </p>
            </div>
          </div>

          {/* Runtime Specs */}
          <dl className="grid grid-cols-2 gap-2.5 text-xs">
            <div className="rounded-lg bg-[var(--bg-elevated)] px-3 py-2.5">
              <dt className="text-[10px] font-semibold tracking-[0.06em] text-[var(--text-muted)] uppercase">
                Model
              </dt>
              <dd className="font-mono-tabular mt-1 truncate font-semibold text-[var(--text-primary)]">
                {modelStatus?.modelName ?? "HTDemucs 4-Stems"}
              </dd>
              <dd className="font-mono-tabular mt-0.5 text-[11px] text-[var(--text-muted)]">
                {formatMiB(expectedBytes)} · SHA-256
              </dd>
            </div>

            <div className="rounded-lg bg-[var(--bg-elevated)] px-3 py-2.5">
              <dt className="text-[10px] font-semibold tracking-[0.06em] text-[var(--text-muted)] uppercase">
                System
              </dt>
              <dd className="mt-1 font-semibold text-[var(--text-primary)]">
                {modelStatus?.memoryProfile ?? "Balanced"} profile
              </dd>
              <dd className="font-mono-tabular mt-0.5 text-[11px] text-[var(--text-muted)]">
                Audio:{" "}
                {modelStatus === null
                  ? "Initializing"
                  : modelStatus.audioReady
                    ? `${(modelStatus.deviceSampleRate / 1000).toFixed(1)} kHz Ready`
                    : "Offline"}
              </dd>
            </div>
          </dl>

          {modelStatus?.cachePath && (
            <div className="rounded-lg bg-[var(--bg-elevated)] px-3 py-2">
              <span className="block text-[10px] font-semibold tracking-[0.06em] text-[var(--text-muted)] uppercase">
                Cache Location
              </span>
              <p className="font-mono-tabular mt-0.5 truncate text-[11px] text-[var(--text-secondary)]">
                {modelStatus.cachePath}
              </p>
            </div>
          )}

          {/* Download Progress */}
          {downloading && (
            <div className="space-y-2 rounded-xl bg-[var(--bg-elevated)] p-3.5">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-[var(--text-primary)]">
                  {pct >= 99
                    ? "Verifying SHA-256 checksum..."
                    : "Downloading weights..."}
                </span>
                <span className="font-mono-tabular font-semibold text-[var(--accent)]">
                  {pct.toFixed(1)}%
                </span>
              </div>

              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-recessed)]">
                <div
                  className="h-full rounded-full bg-[var(--accent)] transition-[width] duration-150"
                  style={{ width: `${pct}%` }}
                />
              </div>

              <progress value={pct} max={100} className="sr-only">
                {pct.toFixed(1)}%
              </progress>

              <p className="font-mono-tabular text-[11px] text-[var(--text-muted)]">
                {formatMiB(progress?.downloadedBytes ?? 0)} /{" "}
                {formatMiB(totalBytes)}
              </p>
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-lg bg-[var(--danger-soft)] px-3.5 py-2.5 text-xs text-[var(--danger)]"
            >
              {error}
            </div>
          )}

          <p className="text-[11px] leading-relaxed text-[var(--text-muted)]">
            {modelStatus?.licenseNotice ??
              "HTDemucs weights (MIT / Meta Research) are downloaded on demand and run locally via ONNX Runtime."}
          </p>
        </div>

        {/* Footer */}
        <div className="flex items-center justify-end gap-2 border-t border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-5 py-3.5">
          {downloading ? (
            <button
              type="button"
              onClick={onCancelDownload}
              className="rounded-lg bg-[var(--danger-soft)] px-4 py-1.5 text-xs font-semibold text-[var(--danger)] transition hover:opacity-85"
            >
              Cancel Download
            </button>
          ) : cached ? (
            <button
              type="button"
              autoFocus
              onClick={() => dialogRef.current?.close()}
              className="rounded-lg bg-[var(--accent)] px-4 py-1.5 text-xs font-semibold text-[var(--accent-contrast)] transition hover:bg-[var(--accent-hover)]"
            >
              Done
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={() => dialogRef.current?.close()}
                className="rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-1.5 text-xs font-medium text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
              >
                Later
              </button>
              <button
                type="button"
                autoFocus
                onClick={onStartDownload}
                className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-4 py-1.5 text-xs font-semibold text-[var(--accent-contrast)] transition hover:bg-[var(--accent-hover)]"
              >
                <ExportIcon className="h-3.5 w-3.5" />
                Download ({formatMiB(expectedBytes)})
              </button>
            </>
          )}
        </div>
      </div>
    </dialog>
  );
}
