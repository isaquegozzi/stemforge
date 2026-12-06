import { useEffect, useRef, type CSSProperties, type RefObject } from "react";
import {
  STEM_META,
  type AudioTelemetryPacket,
  type StemChannelState,
  type StemKind,
} from "../types";
import { ResetIcon, StemIcon } from "./Icons";
import { TIMELINE_RULER_HEIGHT } from "./WaveformCanvas";

interface StemMixerProps {
  telemetryRef: RefObject<AudioTelemetryPacket>;
  isPlaying: boolean;
  stemStates: Record<StemKind, StemChannelState>;
  disabled?: boolean;
  onStemChange: (stem: StemKind, next: StemChannelState) => void;
  onResetMix: () => void;
}

/** Convert linear peak amplitude (0..1.25+) to normalized meter ratio (0..1) using a -48 dB floor. */
function linearPeakToMeter(linear: number): number {
  if (!Number.isFinite(linear) || linear <= 0.0004) {
    return 0;
  }
  const db = 20 * Math.log10(linear);
  return Math.max(0, Math.min(1, (db + 48) / 51));
}

function formatGainPct(gain: number): string {
  return `${Math.round(gain * 100)}%`;
}

/**
 * Logic Pro / Moises Studio aligned left track headers (1:1 horizontal rows with WaveformCanvas).
 * Each channel owns a bespoke SVG instrument icon, M/S toggles, custom range fader,
 * and dirty-checked horizontal stereo peak meters whose rAF loop sleeps at 0% CPU when idle.
 */
export function StemMixer({
  telemetryRef,
  isPlaying,
  stemStates,
  disabled = false,
  onStemChange,
  onResetMix,
}: StemMixerProps) {
  // 8 horizontal stereo meter bars: indices 0..7 = 4 stems (L, R)
  const meterBarRefs = useRef<Array<HTMLDivElement | null>>([]);
  const smoothedRef = useRef<Float32Array>(new Float32Array(8));
  const lastWrittenRef = useRef<Float32Array>(new Float32Array(8));

  // On-demand 60fps direct-DOM meter loop that sleeps automatically when paused and decayed to 0
  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();

    const stepMeters = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.004, (now - lastTime) / 1000));
      lastTime = now;

      const tel = telemetryRef.current;
      const smoothed = smoothedRef.current;
      const lastWritten = lastWrittenRef.current;
      const releaseDecay = Math.exp(-dt * 12);
      let anyNonZero = false;

      for (let i = 0; i < 8; i++) {
        const pair = tel.stemPeaks[i >> 1];
        const raw = pair ? (pair[i & 1] ?? 0) : 0;
        const target = linearPeakToMeter(raw);
        const prev = smoothed[i] ?? 0;
        const nextLevel =
          target >= prev ? target : Math.max(target, prev * releaseDecay);
        const quantized = nextLevel < 0.004 ? 0 : nextLevel;
        smoothed[i] = quantized;
        if (quantized > 0) {
          anyNonZero = true;
        }

        const prevWritten = lastWritten[i] ?? -1;
        if (Math.abs(quantized - prevWritten) >= 0.004 || (quantized === 0 && prevWritten !== 0)) {
          lastWritten[i] = quantized;
          const barEl = meterBarRefs.current[i];
          if (barEl) {
            barEl.style.transform = `scaleX(${quantized.toFixed(3)})`;
          }
        }
      }

      if (isPlaying || anyNonZero) {
        rafId = window.requestAnimationFrame(stepMeters);
      }
    };

    rafId = window.requestAnimationFrame(stepMeters);
    return () => window.cancelAnimationFrame(rafId);
  }, [isPlaying, telemetryRef]);

  const anySolo = STEM_META.some((m) => stemStates[m.kind].solo);
  const isModified = STEM_META.some((m) => {
    const st = stemStates[m.kind];
    return Math.abs(st.gain - 1.0) > 0.005 || st.mute || st.solo;
  });

  return (
    <aside
      aria-label="Stem channels"
      className="flex w-[228px] shrink-0 flex-col border-r border-[var(--border-subtle)] bg-[var(--bg-surface)]"
    >
      {/* Header strip aligned with WaveformCanvas ruler */}
      <div
        className="flex shrink-0 items-center justify-between border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3"
        style={{ height: `${TIMELINE_RULER_HEIGHT}px` }}
      >
        <span className="text-[10px] font-semibold tracking-[0.08em] text-[var(--text-muted)] uppercase">
          Stems
        </span>
        <button
          type="button"
          onClick={onResetMix}
          disabled={disabled || !isModified}
          title="Reset all stem levels, mute, and solo"
          className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-medium text-[var(--text-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] disabled:opacity-35"
        >
          <ResetIcon className="h-3 w-3" />
          Reset
        </button>
      </div>

      {/* 4 Track Headers aligned 1:1 with the 4 waveform lanes */}
      <div className="grid min-h-0 flex-1 grid-rows-4 divide-y divide-[var(--border-subtle)]">
        {STEM_META.map((meta, idx) => {
          const st = stemStates[meta.kind];
          const mutedBySolo = anySolo && !st.solo;
          const inactive = st.mute || mutedBySolo;
          const sliderId = `stem-fader-${meta.kind.toLowerCase()}`;
          const pct = Math.max(0, Math.min(100, (st.gain / 2) * 100));
          const leftMeterIdx = idx * 2;
          const rightMeterIdx = idx * 2 + 1;

          return (
            <div
              key={meta.kind}
              className={`flex min-h-0 flex-col justify-center gap-1.5 overflow-hidden px-3 py-1.5 transition-opacity ${
                inactive ? "opacity-55" : "opacity-100"
              }`}
            >
              {/* Row 1: Instrument SVG + Name + Mute / Solo */}
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span
                    className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md"
                    style={{
                      color: meta.cssVar,
                      backgroundColor: `color-mix(in srgb, ${meta.cssVar} 14%, transparent)`,
                    }}
                  >
                    <StemIcon kind={meta.kind} className="h-3.5 w-3.5" />
                  </span>
                  <span className="truncate text-[13px] font-medium text-[var(--text-primary)]">
                    {meta.label}
                  </span>
                </div>

                <div className="flex shrink-0 items-center gap-1">
                  <button
                    type="button"
                    aria-pressed={st.mute}
                    aria-label={`Mute ${meta.label}`}
                    disabled={disabled}
                    onClick={() =>
                      onStemChange(meta.kind, { ...st, mute: !st.mute })
                    }
                    className={`flex h-6 w-6 items-center justify-center rounded text-[11px] font-semibold transition ${
                      st.mute
                        ? "bg-[var(--danger)] text-white"
                        : "border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    M
                  </button>
                  <button
                    type="button"
                    aria-pressed={st.solo}
                    aria-label={`Solo ${meta.label}`}
                    disabled={disabled}
                    onClick={() =>
                      onStemChange(meta.kind, { ...st, solo: !st.solo })
                    }
                    className={`flex h-6 w-6 items-center justify-center rounded text-[11px] font-semibold transition ${
                      st.solo
                        ? "bg-[var(--accent)] text-[var(--accent-contrast)]"
                        : "border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
                    }`}
                  >
                    S
                  </button>
                </div>
              </div>

              {/* Row 2: Precision Horizontal Fader + Gain Readout */}
              <div className="flex items-center gap-2">
                <label htmlFor={sliderId} className="sr-only">
                  {meta.label} gain
                </label>
                <input
                  id={sliderId}
                  type="range"
                  min={0}
                  max={2}
                  step={0.01}
                  value={st.gain}
                  aria-valuetext={formatGainPct(st.gain)}
                  disabled={disabled}
                  style={
                    {
                      "--range-fill": meta.cssVar,
                      "--range-pct": `${pct.toFixed(1)}%`,
                    } as CSSProperties
                  }
                  title={`${meta.label}: ${formatGainPct(st.gain)} (double-click to reset)`}
                  onChange={(e) =>
                    onStemChange(meta.kind, {
                      ...st,
                      gain: Number(e.target.value),
                    })
                  }
                  onDoubleClick={() =>
                    onStemChange(meta.kind, { ...st, gain: 1.0 })
                  }
                  className="studio-range flex-1"
                />

                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => onStemChange(meta.kind, { ...st, gain: 1.0 })}
                  aria-label={`Reset ${meta.label} gain to 100%`}
                  title="Click to reset to 100%"
                  className="font-mono-tabular w-9 shrink-0 text-right text-[11px] font-medium text-[var(--text-secondary)] transition hover:text-[var(--text-primary)]"
                >
                  {formatGainPct(st.gain)}
                </button>
              </div>

              {/* Row 3: Sleek Twin Stereo Level Meter (L / R) */}
              <div
                className="flex flex-col gap-[2px]"
                aria-hidden="true"
              >
                {[leftMeterIdx, rightMeterIdx].map((mIdx) => (
                  <div
                    key={mIdx}
                    className="relative h-[3px] w-full overflow-hidden rounded-full bg-[var(--bg-recessed)]"
                  >
                    <div
                      ref={(el) => {
                        meterBarRefs.current[mIdx] = el;
                      }}
                      className="h-full w-full origin-left rounded-full"
                      style={{
                        transform: "scaleX(0)",
                        backgroundColor: meta.cssVar,
                      }}
                    />
                  </div>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </aside>
  );
}
