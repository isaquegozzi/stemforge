import {
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type RefObject,
} from "react";
import { formatTimecode } from "../chords";
import type { ResolvedTheme } from "../theme";
import {
  STEM_META,
  STEM_ORDER,
  type AudioTelemetryPacket,
  type LoopRegionState,
  type StemChannelState,
  type StemKind,
  type TrackLoadedDto,
} from "../types";

interface WaveformCanvasProps {
  track: TrackLoadedDto;
  telemetryRef: RefObject<AudioTelemetryPacket>;
  isPlaying: boolean;
  seekVersion: number;
  theme: ResolvedTheme;
  stemStates: Record<StemKind, StemChannelState>;
  loopRegion: LoopRegionState;
  onSeekFrame: (frame: number) => void;
  onLoopChange: (next: LoopRegionState) => void;
}

type DragMode = "none" | "seek" | "loopA" | "loopB";

/** Shared height of the timeline ruler strip (matches StemMixer top header exactly). */
export const TIMELINE_RULER_HEIGHT = 28;
const HANDLE_HIT_PX = 14;

/**
 * Zero-blit 60-144fps 4-stem waveform timeline:
 * - Static `<canvas>` renders ruler, beat grid, and 4 waveform silhouettes ONLY when
 *   track, theme, stem mute/solo, or container size changes (0 canvas draws during playback).
 * - A-B loop region and draggable handles render as lightweight DOM overlays.
 * - Playhead cursor is a single `1.5px` GPU-composited `translate3d` line driven by an
 *   on-demand rAF loop that pauses completely when playback stops.
 */
export function WaveformCanvas({
  track,
  telemetryRef,
  isPlaying,
  seekVersion,
  theme,
  stemStates,
  loopRegion,
  onSeekFrame,
  onLoopChange,
}: WaveformCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const staticCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const playheadRef = useRef<HTMLDivElement | null>(null);

  const sizeRef = useRef<{ width: number; height: number; dpr: number }>({
    width: 800,
    height: 360,
    dpr: 1,
  });

  const loopRef = useRef<LoopRegionState>(loopRegion);
  loopRef.current = loopRegion;

  const trackRef = useRef<TrackLoadedDto>(track);
  trackRef.current = track;

  const dragModeRef = useRef<DragMode>("none");
  const lastSeekSentMsRef = useRef<number>(0);
  const lastLoopSentMsRef = useRef<number>(0);
  const lastPlayheadPxRef = useRef<number>(-1);

  const [cursorStyle, setCursorStyle] = useState<string>("cursor-pointer");
  const [sizeVersion, setSizeVersion] = useState(0);

  // Track container dimensions cleanly via ResizeObserver
  useEffect(() => {
    const el = containerRef.current;
    if (!el) {
      return;
    }

    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      const width = Math.max(240, Math.floor(rect.width));
      const height = Math.max(200, Math.floor(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const prev = sizeRef.current;
      if (
        prev.width !== width ||
        prev.height !== height ||
        prev.dpr !== dpr
      ) {
        sizeRef.current = { width, height, dpr };
        lastPlayheadPxRef.current = -1;
        setSizeVersion((v) => v + 1);
      }
    };

    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Derive a primitive 4-bit audibility mask from mute/solo ONLY so dragging gain
  // sliders NEVER triggers a full HiDPI static waveform redraw.
  const anySolo = STEM_ORDER.some((k) => stemStates[k].solo);
  let audibilityMask = 0;
  for (let lane = 0; lane < 4; lane++) {
    const kind = STEM_ORDER[lane] ?? "Drums";
    const st = stemStates[kind];
    if (!st.mute && (!anySolo || st.solo)) {
      audibilityMask |= 1 << lane;
    }
  }

  // Draw static waveform & beat-grid canvas ONCE on track, mute/solo audibility, theme, or resize change
  useEffect(() => {
    const canvas = staticCanvasRef.current;
    if (!canvas) {
      return;
    }
    const { width, height, dpr } = sizeRef.current;
    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d", { alpha: false });
    if (!ctx) {
      return;
    }

    const isDark = theme === "dark";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Canvas backdrop
    ctx.fillStyle = isDark ? "#0a0a0c" : "#f0eee9";
    ctx.fillRect(0, 0, width, height);

    // Top ruler surface
    ctx.fillStyle = isDark ? "#131316" : "#faf9f6";
    ctx.fillRect(0, 0, width, TIMELINE_RULER_HEIGHT);

    // Ruler bottom hairline
    ctx.strokeStyle = isDark
      ? "rgba(255, 255, 255, 0.08)"
      : "rgba(20, 20, 23, 0.09)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, TIMELINE_RULER_HEIGHT - 0.5);
    ctx.lineTo(width, TIMELINE_RULER_HEIGHT - 0.5);
    ctx.stroke();

    const bodyHeight = Math.max(40, height - TIMELINE_RULER_HEIGHT);
    const laneHeight = bodyHeight / 4;
    const duration = Math.max(0.001, track.durationSecs);

    // Ruler time labels
    const targetTicks = Math.max(4, Math.floor(width / 115));
    const rawStep = duration / targetTicks;
    const niceSteps = [1, 2, 5, 10, 15, 30, 60, 120];
    const stepSec =
      niceSteps.find((s) => s >= rawStep) ?? Math.ceil(rawStep / 60) * 60;

    ctx.font =
      '500 10px "JetBrains Mono", "SF Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textBaseline = "middle";
    ctx.textAlign = "left";
    ctx.fillStyle = isDark
      ? "rgba(156, 156, 166, 0.78)"
      : "rgba(92, 92, 102, 0.85)";

    for (let sec = 0; sec <= duration; sec += stepSec) {
      const x = (sec / duration) * width;
      ctx.strokeStyle = isDark
        ? "rgba(255, 255, 255, 0.14)"
        : "rgba(20, 20, 23, 0.16)";
      ctx.beginPath();
      ctx.moveTo(x + 0.5, TIMELINE_RULER_HEIGHT - 6);
      ctx.lineTo(x + 0.5, TIMELINE_RULER_HEIGHT);
      ctx.stroke();

      if (x < width - 40) {
        const label = formatTimecode(sec).split(".")[0] ?? "00:00";
        ctx.fillText(label, x + 5, TIMELINE_RULER_HEIGHT / 2 + 0.5);
      }
    }

    // Subtle beat grid lines (downbeats slightly stronger)
    const downbeatSet = new Set<number>(track.beatGrid.downbeat_indices);
    const beats = track.beatGrid.beat_times_sec;
    for (let i = 0; i < beats.length; i++) {
      const bt = beats[i];
      if (bt === undefined || bt < 0 || bt > duration) {
        continue;
      }
      const x = Math.round((bt / duration) * width) + 0.5;
      const isDownbeat = downbeatSet.has(i);

      ctx.strokeStyle = isDownbeat
        ? isDark
          ? "rgba(255, 255, 255, 0.09)"
          : "rgba(20, 20, 23, 0.1)"
        : isDark
          ? "rgba(255, 255, 255, 0.03)"
          : "rgba(20, 20, 23, 0.04)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, TIMELINE_RULER_HEIGHT);
      ctx.lineTo(x, height);
      ctx.stroke();
    }

    // Draw 4 stem lanes aligned 1:1 with the left Track Header column
    for (let lane = 0; lane < 4; lane++) {
      const meta = STEM_META[lane];
      if (!meta) {
        continue;
      }
      const audible = (audibilityMask & (1 << lane)) !== 0;
      const yTop = TIMELINE_RULER_HEIGHT + lane * laneHeight;
      const yMid = yTop + laneHeight / 2;
      const amp = laneHeight * 0.4;

      // Subtle alternating surface tint
      if (lane % 2 === 1) {
        ctx.fillStyle = isDark
          ? "rgba(255, 255, 255, 0.018)"
          : "rgba(20, 20, 23, 0.025)";
        ctx.fillRect(0, yTop, width, laneHeight);
      }

      // Faint zero-crossing center axis
      ctx.strokeStyle = isDark
        ? "rgba(255, 255, 255, 0.045)"
        : "rgba(20, 20, 23, 0.06)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, Math.round(yMid) + 0.5);
      ctx.lineTo(width, Math.round(yMid) + 0.5);
      ctx.stroke();

      // Waveform envelope sampled into crisp vertical bars
      const peaks = track.peaks[lane];
      const count = peaks ? Math.min(peaks.min.length, peaks.max.length) : 0;
      if (peaks && count > 0) {
        ctx.fillStyle = isDark ? meta.darkColor : meta.lightColor;
        ctx.globalAlpha = audible ? (isDark ? 0.88 : 0.82) : 0.2;

        const barPitch = width > 900 ? 2 : 1.5;
        const barWidth = Math.max(1, barPitch - 0.65);

        for (let px = 0; px < width; px += barPitch) {
          const bStart = Math.floor((px / width) * count);
          const bEnd = Math.max(
            bStart + 1,
            Math.floor(((px + barPitch) / width) * count),
          );
          let lo = 0;
          let hi = 0;
          for (let b = bStart; b < bEnd && b < count; b++) {
            const mn = peaks.min[b] ?? 0;
            const mx = peaks.max[b] ?? 0;
            if (mn < lo) lo = mn;
            if (mx > hi) hi = mx;
          }
          const yHigh = yMid - Math.min(1, Math.max(0, hi)) * amp;
          const yLow = yMid - Math.max(-1, Math.min(0, lo)) * amp;
          const h = Math.max(1.5, yLow - yHigh);
          ctx.fillRect(px, yHigh, barWidth, h);
        }
        ctx.globalAlpha = 1;
      }

      // Clean lane separator
      if (lane > 0) {
        ctx.strokeStyle = isDark
          ? "rgba(255, 255, 255, 0.075)"
          : "rgba(20, 20, 23, 0.08)";
        ctx.beginPath();
        ctx.moveTo(0, Math.round(yTop) + 0.5);
        ctx.lineTo(width, Math.round(yTop) + 0.5);
        ctx.stroke();
      }
    }
  }, [track, audibilityMask, theme, sizeVersion]);

  // Move single playhead GPU layer via translate3d — runs ONLY while playing or on seek/resize!
  useEffect(() => {
    const syncPlayheadPosition = () => {
      const el = playheadRef.current;
      if (!el) {
        return;
      }
      const { width } = sizeRef.current;
      const totalFrames = Math.max(1, trackRef.current.frames);
      const ratio = Math.max(
        0,
        Math.min(1, telemetryRef.current.playheadFrame / totalFrames),
      );
      const px = Math.round(ratio * width * 2) / 2;
      if (px !== lastPlayheadPxRef.current) {
        lastPlayheadPxRef.current = px;
        el.style.transform = `translate3d(${px}px, 0, 0)`;
      }
    };

    syncPlayheadPosition();

    if (!isPlaying) {
      return;
    }

    let rafId = 0;
    const step = () => {
      syncPlayheadPosition();
      rafId = window.requestAnimationFrame(step);
    };
    rafId = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying, seekVersion, sizeVersion, telemetryRef, track.id]);

  // Pointer interaction helpers
  const pointerToFrame = (clientX: number): { frame: number; x: number } => {
    const el = containerRef.current;
    if (!el) {
      return { frame: 0, x: 0 };
    }
    const rect = el.getBoundingClientRect();
    const x = Math.max(0, Math.min(rect.width, clientX - rect.left));
    const ratio = rect.width > 0 ? x / rect.width : 0;
    return {
      frame: Math.round(ratio * trackRef.current.frames),
      x,
    };
  };

  const detectHitTarget = (clientX: number, clientY: number): DragMode => {
    const el = containerRef.current;
    if (!el) {
      return "seek";
    }
    const rect = el.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const loop = loopRef.current;
    const totalFrames = Math.max(1, trackRef.current.frames);

    if (loop.endFrame > loop.startFrame && y <= TIMELINE_RULER_HEIGHT + 14) {
      const ax = (loop.startFrame / totalFrames) * rect.width;
      const bx = (loop.endFrame / totalFrames) * rect.width;
      const distA = Math.abs(x - ax);
      const distB = Math.abs(x - bx);
      if (distA <= HANDLE_HIT_PX && distA <= distB) {
        return "loopA";
      }
      if (distB <= HANDLE_HIT_PX) {
        return "loopB";
      }
    }
    return "seek";
  };

  const applyDragAt = (clientX: number, forceEmit: boolean) => {
    const mode = dragModeRef.current;
    if (mode === "none") {
      return;
    }
    const { frame } = pointerToFrame(clientX);
    const now = performance.now();

    if (mode === "seek") {
      telemetryRef.current.playheadFrame = frame;
      const el = playheadRef.current;
      if (el) {
        const { width } = sizeRef.current;
        const px =
          Math.round(
            (frame / Math.max(1, trackRef.current.frames)) * width * 2,
          ) / 2;
        lastPlayheadPxRef.current = px;
        el.style.transform = `translate3d(${px}px, 0, 0)`;
      }
      if (forceEmit || now - lastSeekSentMsRef.current >= 40) {
        lastSeekSentMsRef.current = now;
        onSeekFrame(frame);
      }
      return;
    }

    const currentLoop = loopRef.current;
    const minSpan = Math.max(
      1,
      Math.round(trackRef.current.sampleRate * 0.25),
    );
    let nextLoop: LoopRegionState = currentLoop;
    if (mode === "loopA") {
      const clampedStart = Math.max(
        0,
        Math.min(currentLoop.endFrame - minSpan, frame),
      );
      nextLoop = { ...currentLoop, startFrame: clampedStart };
    } else if (mode === "loopB") {
      const clampedEnd = Math.min(
        trackRef.current.frames,
        Math.max(currentLoop.startFrame + minSpan, frame),
      );
      nextLoop = { ...currentLoop, endFrame: clampedEnd };
    }

    loopRef.current = nextLoop;
    if (forceEmit || now - lastLoopSentMsRef.current >= 32) {
      lastLoopSentMsRef.current = now;
      onLoopChange(nextLoop);
    }
  };

  const handlePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) {
      return;
    }
    const target = detectHitTarget(e.clientX, e.clientY);
    dragModeRef.current = target;
    e.currentTarget.setPointerCapture(e.pointerId);
    applyDragAt(e.clientX, true);
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (dragModeRef.current !== "none") {
      applyDragAt(e.clientX, false);
      return;
    }
    const hover = detectHitTarget(e.clientX, e.clientY);
    setCursorStyle(hover === "seek" ? "cursor-pointer" : "cursor-ew-resize");
  };

  const handlePointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (dragModeRef.current === "none") {
      return;
    }
    applyDragAt(e.clientX, true);
    dragModeRef.current = "none";
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const totalFrames = Math.max(1, track.frames);
  const hasLoop = loopRegion.endFrame > loopRegion.startFrame;
  const loopLeftPct = hasLoop ? (loopRegion.startFrame / totalFrames) * 100 : 0;
  const loopWidthPct = hasLoop
    ? ((loopRegion.endFrame - loopRegion.startFrame) / totalFrames) * 100
    : 0;

  return (
    <div
      ref={containerRef}
      role="region"
      aria-label="4-stem waveform timeline"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerUp}
      className={`relative min-h-0 min-w-0 flex-1 overflow-hidden select-none touch-none ${cursorStyle}`}
    >
      {/* Persistent Static Canvas — 0 redraws during playback */}
      <canvas
        ref={staticCanvasRef}
        className="block h-full w-full"
        aria-hidden="true"
      />

      {/* Lightweight DOM A-B Loop Overlay */}
      {hasLoop && (
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0"
        >
          {/* Top loop bracket in ruler */}
          <div
            className="absolute top-0 h-[3px]"
            style={{
              left: `${loopLeftPct}%`,
              width: `${loopWidthPct}%`,
              backgroundColor: loopRegion.enabled
                ? "var(--accent)"
                : "var(--text-muted)",
              opacity: loopRegion.enabled ? 0.9 : 0.45,
            }}
          />

          {/* Shaded loop region across all 4 stems */}
          <div
            className="absolute bottom-0"
            style={{
              top: `${TIMELINE_RULER_HEIGHT}px`,
              left: `${loopLeftPct}%`,
              width: `${loopWidthPct}%`,
              backgroundColor: loopRegion.enabled
                ? "var(--accent-soft)"
                : "var(--bg-hover)",
              borderLeft: `1.5px solid ${loopRegion.enabled ? "var(--accent)" : "var(--border-strong)"}`,
              borderRight: `1.5px solid ${loopRegion.enabled ? "var(--accent)" : "var(--border-strong)"}`,
            }}
          />

          {/* Handle A pill */}
          <span
            className="font-mono-tabular absolute top-[5px] -translate-x-1/2 rounded px-1.5 py-[1px] text-[10px] leading-tight font-bold"
            style={{
              left: `clamp(10px, ${loopLeftPct}%, calc(100% - 10px))`,
              backgroundColor: loopRegion.enabled
                ? "var(--accent)"
                : "var(--bg-elevated)",
              color: loopRegion.enabled
                ? "var(--accent-contrast)"
                : "var(--text-secondary)",
              border: loopRegion.enabled
                ? "none"
                : "1px solid var(--border-strong)",
            }}
          >
            A
          </span>

          {/* Handle B pill */}
          <span
            className="font-mono-tabular absolute top-[5px] -translate-x-1/2 rounded px-1.5 py-[1px] text-[10px] leading-tight font-bold"
            style={{
              left: `clamp(10px, ${loopLeftPct + loopWidthPct}%, calc(100% - 10px))`,
              backgroundColor: loopRegion.enabled
                ? "var(--accent)"
                : "var(--bg-elevated)",
              color: loopRegion.enabled
                ? "var(--accent-contrast)"
                : "var(--text-secondary)",
              border: loopRegion.enabled
                ? "none"
                : "1px solid var(--border-strong)",
            }}
          >
            B
          </span>
        </div>
      )}

      {/* Single GPU-composited Playhead Cursor (zero canvas redraw!) */}
      <div
        ref={playheadRef}
        aria-hidden="true"
        className="pointer-events-none absolute top-0 bottom-0 left-0 w-0"
        style={{ transform: "translate3d(0px, 0, 0)" }}
      >
        <div
          className="absolute top-[19px] -left-[4.5px] h-0 w-0"
          style={{
            borderLeft: "5px solid transparent",
            borderRight: "5px solid transparent",
            borderTop: "7px solid var(--accent)",
          }}
        />
        <div
          className="absolute bottom-0 -left-[0.75px] w-[1.5px]"
          style={{
            top: `${TIMELINE_RULER_HEIGHT - 2}px`,
            backgroundColor: "var(--accent)",
          }}
        />
      </div>
    </div>
  );
}
