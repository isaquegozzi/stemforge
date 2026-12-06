import {
  useEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
  type RefObject,
} from "react";
import { formatTimecode } from "../chords";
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
  stemStates: Record<StemKind, StemChannelState>;
  loopRegion: LoopRegionState;
  onSeekFrame: (frame: number) => void;
  onLoopChange: (next: LoopRegionState) => void;
}

type DragMode = "none" | "seek" | "loopA" | "loopB";

const RULER_HEIGHT = 26;
const HANDLE_HIT_PX = 12;

export function WaveformCanvas({
  track,
  telemetryRef,
  stemStates,
  loopRegion,
  onSeekFrame,
  onLoopChange,
}: WaveformCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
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
  const [cursorStyle, setCursorStyle] = useState<string>("cursor-pointer");
  const [renderVersion, setRenderVersion] = useState(0);

  // Track container size with ResizeObserver for sharp HiDPI canvas sizing
  useEffect(() => {
    const el = containerRef.current;
    if (!el) {
      return;
    }

    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      const width = Math.max(320, Math.floor(rect.width));
      const height = Math.max(220, Math.floor(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const prev = sizeRef.current;
      if (
        prev.width !== width ||
        prev.height !== height ||
        prev.dpr !== dpr
      ) {
        sizeRef.current = { width, height, dpr };
        setRenderVersion((v) => v + 1);
      }
    };

    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Re-render cached static offscreen canvas (waveforms + beat grid + lane labels)
  // ONLY when track, size, or stem mute/solo state changes — NEVER at 60 Hz.
  useEffect(() => {
    const { width, height, dpr } = sizeRef.current;
    if (!offscreenRef.current) {
      offscreenRef.current = document.createElement("canvas");
    }
    const offscreen = offscreenRef.current;
    offscreen.width = Math.round(width * dpr);
    offscreen.height = Math.round(height * dpr);

    const ctx = offscreen.getContext("2d");
    if (!ctx) {
      return;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Background
    ctx.fillStyle = "#090c14";
    ctx.fillRect(0, 0, width, height);

    // Top ruler strip
    ctx.fillStyle = "#0e1320";
    ctx.fillRect(0, 0, width, RULER_HEIGHT);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, RULER_HEIGHT - 0.5);
    ctx.lineTo(width, RULER_HEIGHT - 0.5);
    ctx.stroke();

    const bodyHeight = Math.max(40, height - RULER_HEIGHT);
    const laneHeight = bodyHeight / 4;
    const duration = Math.max(0.001, track.durationSecs);

    // Time ticks in ruler
    const targetTicks = Math.max(4, Math.floor(width / 110));
    const rawStep = duration / targetTicks;
    const niceSteps = [1, 2, 5, 10, 15, 30, 60, 120];
    const stepSec =
      niceSteps.find((s) => s >= rawStep) ?? Math.ceil(rawStep / 60) * 60;

    ctx.font =
      '500 10px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textBaseline = "middle";
    ctx.fillStyle = "rgba(148, 163, 184, 0.72)";

    for (let sec = 0; sec <= duration; sec += stepSec) {
      const x = (sec / duration) * width;
      ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
      ctx.beginPath();
      ctx.moveTo(x + 0.5, RULER_HEIGHT - 6);
      ctx.lineTo(x + 0.5, RULER_HEIGHT);
      ctx.stroke();
      if (x < width - 38) {
        const label = formatTimecode(sec).split(".")[0] ?? "00:00";
        ctx.fillText(label, x + 5, RULER_HEIGHT / 2);
      }
    }

    // Beat grid lines (stronger on downbeats)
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
        ? "rgba(148, 163, 184, 0.2)"
        : "rgba(148, 163, 184, 0.065)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, RULER_HEIGHT);
      ctx.lineTo(x, height);
      ctx.stroke();

      if (isDownbeat) {
        ctx.strokeStyle = "rgba(34, 211, 238, 0.35)";
        ctx.beginPath();
        ctx.moveTo(x, RULER_HEIGHT - 4);
        ctx.lineTo(x, RULER_HEIGHT);
        ctx.stroke();
      }
    }

    // Determine solo/mute audibility per stem for visual dimming
    const anySolo = STEM_ORDER.some((k) => stemStates[k].solo);

    // Draw 4 stem lanes
    for (let lane = 0; lane < 4; lane++) {
      const meta = STEM_META[lane];
      if (!meta) {
        continue;
      }
      const st = stemStates[meta.kind];
      const audible = !st.mute && (!anySolo || st.solo);
      const yTop = RULER_HEIGHT + lane * laneHeight;
      const yMid = yTop + laneHeight / 2;
      const amp = laneHeight * 0.42;

      // Subtle alternating lane surface tint
      if (lane % 2 === 1) {
        ctx.fillStyle = "rgba(19, 24, 38, 0.38)";
        ctx.fillRect(0, yTop, width, laneHeight);
      }

      // Center zero-crossing axis
      ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, Math.round(yMid) + 0.5);
      ctx.lineTo(width, Math.round(yMid) + 0.5);
      ctx.stroke();

      // Waveform silhouette sampled across pixel columns
      const peaks = track.peaks[lane];
      const count = peaks ? Math.min(peaks.min.length, peaks.max.length) : 0;
      if (peaks && count > 0) {
        ctx.fillStyle = audible ? meta.color : meta.mutedColor;
        ctx.globalAlpha = audible ? 0.84 : 0.4;

        const barStep = width > 900 ? 1.5 : 1;
        for (let px = 0; px < width; px += barStep) {
          const bStart = Math.floor((px / width) * count);
          const bEnd = Math.max(
            bStart + 1,
            Math.floor(((px + barStep) / width) * count),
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
          const h = Math.max(1.2, yLow - yHigh);
          ctx.fillRect(px, yHigh, Math.max(1, barStep - 0.35), h);
        }
        ctx.globalAlpha = 1;
      }

      // Lane divider
      if (lane > 0) {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
        ctx.beginPath();
        ctx.moveTo(0, Math.round(yTop) + 0.5);
        ctx.lineTo(width, Math.round(yTop) + 0.5);
        ctx.stroke();
      }

      // Crisp floating stem label badge
      const badgeW = st.mute || st.solo ? 86 : 66;
      const badgeH = 18;
      const bx = 8;
      const by = yTop + 6;

      ctx.fillStyle = "rgba(12, 15, 24, 0.84)";
      ctx.beginPath();
      ctx.roundRect(bx, by, badgeW, badgeH, 5);
      ctx.fill();

      ctx.strokeStyle = audible
        ? "rgba(148, 163, 184, 0.2)"
        : "rgba(148, 163, 184, 0.08)";
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = audible ? meta.color : "rgba(148, 163, 184, 0.4)";
      ctx.beginPath();
      ctx.arc(bx + 9, by + badgeH / 2, 3, 0, Math.PI * 2);
      ctx.fill();

      ctx.font =
        '600 10px "Inter", ui-sans-serif, system-ui, -apple-system, sans-serif';
      ctx.fillStyle = audible ? "#e2e8f0" : "rgba(148, 163, 184, 0.5)";
      ctx.fillText(meta.label.toUpperCase(), bx + 17, by + badgeH / 2 + 0.5);

      if (st.solo) {
        ctx.fillStyle = "#22d3ee";
        ctx.fillText("S", bx + 72, by + badgeH / 2 + 0.5);
      } else if (st.mute) {
        ctx.fillStyle = "#f43f5e";
        ctx.fillText("M", bx + 71, by + badgeH / 2 + 0.5);
      }
    }
  }, [track, stemStates, renderVersion]);

  // 60fps requestAnimationFrame compositor for loop overlay & glowing playhead needle.
  // Zero React setState calls inside this loop!
  useEffect(() => {
    let rafId = 0;

    const renderFrame = () => {
      const canvas = canvasRef.current;
      const offscreen = offscreenRef.current;
      const { width, height, dpr } = sizeRef.current;

      if (canvas && offscreen) {
        const targetW = Math.round(width * dpr);
        const targetH = Math.round(height * dpr);
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }

        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.drawImage(offscreen, 0, 0, width, height);

          const currentTrack = trackRef.current;
          const totalFrames = Math.max(1, currentTrack.frames);
          const loop = loopRef.current;

          // Draw A-B loop region overlay and draggable handles
          if (loop.endFrame > loop.startFrame) {
            const ax = (loop.startFrame / totalFrames) * width;
            const bx = (loop.endFrame / totalFrames) * width;

            ctx.fillStyle = loop.enabled
              ? "rgba(34, 211, 238, 0.12)"
              : "rgba(148, 163, 184, 0.06)";
            ctx.fillRect(ax, RULER_HEIGHT, Math.max(1, bx - ax), height - RULER_HEIGHT);

            // Top connecting bar in ruler
            ctx.fillStyle = loop.enabled
              ? "rgba(34, 211, 238, 0.35)"
              : "rgba(148, 163, 184, 0.2)";
            ctx.fillRect(ax, 2, Math.max(1, bx - ax), 4);

            const drawLoopMarker = (x: number, label: "A" | "B") => {
              const clampedX = Math.max(8, Math.min(width - 8, x));
              ctx.strokeStyle = loop.enabled
                ? "rgba(34, 211, 238, 0.85)"
                : "rgba(148, 163, 184, 0.45)";
              ctx.lineWidth = 1.5;
              ctx.beginPath();
              ctx.moveTo(x, RULER_HEIGHT);
              ctx.lineTo(x, height);
              ctx.stroke();

              // Draggable pill flag
              ctx.fillStyle = loop.enabled ? "#22d3ee" : "#475569";
              ctx.beginPath();
              ctx.roundRect(clampedX - 8, 5, 16, 16, 4);
              ctx.fill();

              ctx.font =
                '700 10px "JetBrains Mono", ui-monospace, SFMono-Regular, monospace';
              ctx.fillStyle = loop.enabled ? "#090c14" : "#e2e8f0";
              ctx.textAlign = "center";
              ctx.textBaseline = "middle";
              ctx.fillText(label, clampedX, 13.5);
              ctx.textAlign = "left";
            };

            drawLoopMarker(ax, "A");
            drawLoopMarker(bx, "B");
          }

          // Draw glowing 60fps playhead needle (ignoring stale track packets)
          const tel = telemetryRef.current;
          const isCurrentTrack =
            tel.trackId === 0 || tel.trackId === currentTrack.id;
          const frame = isCurrentTrack
            ? Math.min(totalFrames, Math.max(0, tel.playheadFrame))
            : 0;
          const playX = (frame / totalFrames) * width;

          ctx.save();
          ctx.shadowColor = "rgba(34, 211, 238, 0.7)";
          ctx.shadowBlur = 10;
          ctx.strokeStyle = "#22d3ee";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(playX, RULER_HEIGHT - 2);
          ctx.lineTo(playX, height);
          ctx.stroke();

          // Triangular needle cap in ruler
          ctx.fillStyle = "#67e8f9";
          ctx.beginPath();
          ctx.moveTo(playX - 6, RULER_HEIGHT - 10);
          ctx.lineTo(playX + 6, RULER_HEIGHT - 10);
          ctx.lineTo(playX, RULER_HEIGHT + 1);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }

      rafId = window.requestAnimationFrame(renderFrame);
    };

    rafId = window.requestAnimationFrame(renderFrame);
    return () => window.cancelAnimationFrame(rafId);
  }, [telemetryRef]);

  const xToFrame = (clientX: number): number => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return 0;
    }
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(
      1,
      Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)),
    );
    return Math.round(ratio * track.frames);
  };

  const hitTestLoopHandle = (
    clientX: number,
    clientY: number,
  ): "loopA" | "loopB" | null => {
    const canvas = canvasRef.current;
    const loop = loopRef.current;
    if (!canvas || loop.endFrame <= loop.startFrame) {
      return null;
    }
    const rect = canvas.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const ax = (loop.startFrame / Math.max(1, track.frames)) * rect.width;
    const bx = (loop.endFrame / Math.max(1, track.frames)) * rect.width;

    // Allow grabbing handles on the top ruler always, or along the vertical line when loop enabled
    const withinY = y <= RULER_HEIGHT + 6 || loop.enabled;
    if (!withinY) {
      return null;
    }

    const distA = Math.abs(x - ax);
    const distB = Math.abs(x - bx);
    if (distA <= HANDLE_HIT_PX && distA <= distB) {
      return "loopA";
    }
    if (distB <= HANDLE_HIT_PX) {
      return "loopB";
    }
    return null;
  };

  const commitLoopDrag = (mode: "loopA" | "loopB", frame: number, force: boolean) => {
    const minSpan = Math.max(1, Math.round(track.sampleRate * 0.25));
    const current = loopRef.current;
    let startFrame = current.startFrame;
    let endFrame = current.endFrame;

    if (mode === "loopA") {
      startFrame = Math.min(frame, Math.max(0, endFrame - minSpan));
    } else {
      endFrame = Math.max(frame, Math.min(track.frames, startFrame + minSpan));
    }

    const next: LoopRegionState = {
      enabled: current.enabled,
      startFrame,
      endFrame,
    };
    loopRef.current = next;

    const now = performance.now();
    if (force || now - lastLoopSentMsRef.current >= 40) {
      lastLoopSentMsRef.current = now;
      onLoopChange(next);
    }
  };

  const handlePointerDown = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) {
      return;
    }
    e.currentTarget.setPointerCapture(e.pointerId);

    const handle = hitTestLoopHandle(e.clientX, e.clientY);
    if (handle) {
      dragModeRef.current = handle;
      setCursorStyle("cursor-ew-resize");
      commitLoopDrag(handle, xToFrame(e.clientX), true);
      return;
    }

    dragModeRef.current = "seek";
    setCursorStyle("cursor-col-resize");
    const targetFrame = xToFrame(e.clientX);
    telemetryRef.current.playheadFrame = targetFrame;
    lastSeekSentMsRef.current = performance.now();
    onSeekFrame(targetFrame);
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const mode = dragModeRef.current;
    if (mode === "none") {
      const hoverHandle = hitTestLoopHandle(e.clientX, e.clientY);
      setCursorStyle(hoverHandle ? "cursor-ew-resize" : "cursor-pointer");
      return;
    }

    const frame = xToFrame(e.clientX);
    if (mode === "loopA" || mode === "loopB") {
      commitLoopDrag(mode, frame, false);
    } else if (mode === "seek") {
      telemetryRef.current.playheadFrame = frame;
      const now = performance.now();
      if (now - lastSeekSentMsRef.current >= 32) {
        lastSeekSentMsRef.current = now;
        onSeekFrame(frame);
      }
    }
  };

  const handlePointerUp = (e: ReactPointerEvent<HTMLCanvasElement>) => {
    const mode = dragModeRef.current;
    if (mode === "none") {
      return;
    }
    const frame = xToFrame(e.clientX);
    if (mode === "loopA" || mode === "loopB") {
      commitLoopDrag(mode, frame, true);
    } else if (mode === "seek") {
      telemetryRef.current.playheadFrame = frame;
      onSeekFrame(frame);
    }
    dragModeRef.current = "none";
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setCursorStyle("cursor-pointer");
  };

  return (
    <div
      ref={containerRef}
      className="relative flex-1 min-h-0 w-full overflow-hidden rounded-xl border border-slate-800/80 bg-[#090c14]"
    >
      <canvas
        ref={canvasRef}
        aria-label="Multi-stem interactive waveform timeline. Click or drag to seek, or drag A and B handles to adjust the loop region."
        className={`block h-full w-full touch-none ${cursorStyle}`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      />
    </div>
  );
}
