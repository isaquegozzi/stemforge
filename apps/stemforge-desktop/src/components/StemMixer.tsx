import { useEffect, useRef, type RefObject } from "react";
import { RotateCcw } from "lucide-react";
import {
  STEM_META,
  type AudioTelemetryPacket,
  type StemChannelState,
  type StemKind,
} from "../types";

interface StemMixerProps {
  telemetryRef: RefObject<AudioTelemetryPacket>;
  stemStates: Record<StemKind, StemChannelState>;
  masterGain: number;
  disabled?: boolean;
  onStemChange: (stem: StemKind, next: StemChannelState) => void;
  onMasterGainChange: (gain: number) => void;
  onResetMix: () => void;
}

/** Convert linear peak amplitude (0..1.25+) to normalized studio meter height (0..1) using a -48 dB floor. */
function linearPeakToMeter(linear: number): number {
  if (!Number.isFinite(linear) || linear <= 0.0004) {
    return 0;
  }
  const db = 20 * Math.log10(linear);
  // Map -48 dB -> 0.0, 0 dB -> 0.88, +3 dB -> 1.0
  const normalized = (db + 48) / 51;
  return Math.max(0, Math.min(1, normalized));
}

function formatGainPct(gain: number): string {
  return `${Math.round(gain * 100)}%`;
}

export function StemMixer({
  telemetryRef,
  stemStates,
  masterGain,
  disabled = false,
  onStemChange,
  onMasterGainChange,
  onResetMix,
}: StemMixerProps) {
  // 10 stereo meter bars: indices 0..7 = 4 stems (L,R), indices 8..9 = master (L,R)
  const meterBarRefs = useRef<Array<HTMLDivElement | null>>([]);
  const peakHoldRefs = useRef<Array<HTMLDivElement | null>>([]);
  const smoothedLevelsRef = useRef<Float32Array>(new Float32Array(10));
  const peakHoldLevelsRef = useRef<Float32Array>(new Float32Array(10));
  const peakHoldTimersRef = useRef<Float32Array>(new Float32Array(10));

  // 60fps direct DOM meter transform loop (strictly zero React setState calls!)
  useEffect(() => {
    let rafId = 0;
    let lastTime = performance.now();

    const stepMeters = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.004, (now - lastTime) / 1000));
      lastTime = now;

      const tel = telemetryRef.current;
      const rawPeaks = [
        tel.stemPeaks[0][0],
        tel.stemPeaks[0][1],
        tel.stemPeaks[1][0],
        tel.stemPeaks[1][1],
        tel.stemPeaks[2][0],
        tel.stemPeaks[2][1],
        tel.stemPeaks[3][0],
        tel.stemPeaks[3][1],
        tel.masterPeaks[0],
        tel.masterPeaks[1],
      ];

      const smoothed = smoothedLevelsRef.current;
      const holds = peakHoldLevelsRef.current;
      const timers = peakHoldTimersRef.current;
      const releaseDecay = Math.exp(-dt * 11.5);

      for (let i = 0; i < 10; i++) {
        const target = linearPeakToMeter(rawPeaks[i] ?? 0);
        const prev = smoothed[i] ?? 0;
        const nextLevel =
          target >= prev ? target : Math.max(target, prev * releaseDecay);
        smoothed[i] = nextLevel < 0.003 ? 0 : nextLevel;

        // Peak-hold indicator with 0.55s hold then smooth drop
        let hold = holds[i] ?? 0;
        let holdTimer = timers[i] ?? 0;
        if (nextLevel >= hold) {
          hold = nextLevel;
          holdTimer = 0.55;
        } else if (holdTimer > 0) {
          holdTimer = Math.max(0, holdTimer - dt);
        } else {
          hold = Math.max(nextLevel, hold - dt * 0.75);
        }
        holds[i] = hold < 0.004 ? 0 : hold;
        timers[i] = holdTimer;

        const barEl = meterBarRefs.current[i];
        if (barEl) {
          barEl.style.transform = `scaleY(${smoothed[i] ?? 0})`;
        }

        const holdEl = peakHoldRefs.current[i];
        if (holdEl) {
          const h = holds[i] ?? 0;
          holdEl.style.opacity = h > 0.02 ? "1" : "0";
          holdEl.style.transform = `translateY(${((1 - h) * 100).toFixed(2)}%)`;
        }
      }

      rafId = window.requestAnimationFrame(stepMeters);
    };

    rafId = window.requestAnimationFrame(stepMeters);
    return () => window.cancelAnimationFrame(rafId);
  }, [telemetryRef]);

  const anySolo = STEM_META.some((m) => stemStates[m.kind].solo);

  return (
    <aside
      aria-label="Stem mixer"
      className="flex w-[348px] shrink-0 flex-col rounded-xl border border-slate-800/80 bg-[#131826] p-3"
    >
      <div className="mb-2.5 flex items-center justify-between">
        <h2 className="text-xs font-semibold tracking-wider text-slate-300 uppercase">
          Stem Mixer
        </h2>
        <button
          type="button"
          onClick={onResetMix}
          disabled={disabled}
          title="Reset all stem faders, mute, and solo states"
          className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-slate-900 px-2 py-0.5 text-[11px] font-medium text-slate-300 transition hover:border-cyan-400/50 hover:text-cyan-300 disabled:opacity-40"
        >
          <RotateCcw className="h-3 w-3" aria-hidden="true" />
          Reset
        </button>
      </div>

      <div className="grid flex-1 min-h-0 grid-cols-5 gap-2">
        {STEM_META.map((meta, idx) => {
          const st = stemStates[meta.kind];
          const mutedBySolo = anySolo && !st.solo;
          const sliderId = `stem-fader-${meta.kind.toLowerCase()}`;
          const leftMeterIdx = idx * 2;
          const rightMeterIdx = idx * 2 + 1;

          return (
            <div
              key={meta.kind}
              className={`flex min-h-0 flex-col items-center rounded-lg border px-1.5 py-2 transition ${
                st.solo
                  ? "border-cyan-400/50 bg-[#0d1526]"
                  : st.mute || mutedBySolo
                    ? "border-slate-800/70 bg-[#0b0e18] opacity-75"
                    : "border-slate-800/90 bg-[#0c101b]"
              }`}
            >
              {/* Stem Header */}
              <div className="mb-1.5 flex items-center gap-1">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: meta.color }}
                  aria-hidden="true"
                />
                <span className="text-[11px] font-semibold tracking-tight text-slate-200">
                  {meta.shortLabel}
                </span>
              </div>

              {/* Mute & Solo */}
              <div className="mb-2 flex w-full gap-1">
                <button
                  type="button"
                  aria-pressed={st.mute}
                  aria-label={`Mute ${meta.label}`}
                  disabled={disabled}
                  onClick={() =>
                    onStemChange(meta.kind, { ...st, mute: !st.mute })
                  }
                  className={`flex-1 rounded py-0.5 text-[10px] font-bold transition ${
                    st.mute
                      ? "bg-rose-500 text-white shadow-[0_0_10px_rgba(244,63,94,0.35)]"
                      : "border border-slate-700/80 bg-slate-900 text-slate-400 hover:border-slate-500 hover:text-slate-200"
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
                  className={`flex-1 rounded py-0.5 text-[10px] font-bold transition ${
                    st.solo
                      ? "bg-cyan-400 text-slate-950 shadow-[0_0_10px_rgba(34,211,238,0.35)]"
                      : "border border-slate-700/80 bg-slate-900 text-slate-400 hover:border-slate-500 hover:text-slate-200"
                  }`}
                >
                  S
                </button>
              </div>

              {/* Vertical Fader + Stereo 60fps Peak Meter */}
              <div className="flex min-h-0 flex-1 items-stretch justify-center gap-1.5 py-1">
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
                  disabled={disabled}
                  style={{ accentColor: meta.color }}
                  title={`${meta.label}: ${formatGainPct(st.gain)} (double-click to reset to 100%)`}
                  onChange={(e) =>
                    onStemChange(meta.kind, {
                      ...st,
                      gain: Number(e.target.value),
                    })
                  }
                  onDoubleClick={() =>
                    onStemChange(meta.kind, { ...st, gain: 1.0 })
                  }
                  className="studio-fader"
                />

                {/* Twin Stereo Meter L / R */}
                <div
                  className="flex items-stretch gap-[2px] rounded bg-[#070a11] p-[2px] border border-slate-800/80"
                  aria-hidden="true"
                >
                  {[leftMeterIdx, rightMeterIdx].map((mIdx) => (
                    <div
                      key={mIdx}
                      className="relative h-full w-[5px] overflow-hidden rounded-[2px] bg-slate-900/90"
                    >
                      <div
                        ref={(el) => {
                          meterBarRefs.current[mIdx] = el;
                        }}
                        className="absolute inset-x-0 bottom-0 h-full origin-bottom rounded-[2px] will-change-transform"
                        style={{
                          transform: "scaleY(0)",
                          background: `linear-gradient(to top, ${meta.color} 0%, ${meta.glow} 78%, #f43f5e 94%)`,
                        }}
                      />
                      <div
                        ref={(el) => {
                          peakHoldRefs.current[mIdx] = el;
                        }}
                        className="pointer-events-none absolute inset-0 opacity-0 will-change-transform"
                        style={{ transform: "translateY(100%)" }}
                      >
                        <div className="h-[2px] w-full bg-white/90" />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Gain Readout */}
              <button
                type="button"
                disabled={disabled}
                onClick={() =>
                  onStemChange(meta.kind, { ...st, gain: 1.0 })
                }
                aria-label={`Reset ${meta.label} gain to 100%`}
                title="Click to reset gain to 100%"
                className="font-mono-tabular mt-1 text-[10px] font-medium text-slate-300 hover:text-white"
              >
                {formatGainPct(st.gain)}
              </button>
              <span className="text-[9px] text-slate-500">{meta.label}</span>
            </div>
          );
        })}

        {/* Master Channel Strip */}
        <div className="flex min-h-0 flex-col items-center rounded-lg border border-slate-700/80 bg-[#0f1525] px-1.5 py-2">
          <div className="mb-1.5 flex items-center gap-1">
            <span
              className="h-2 w-2 rounded-full bg-slate-200"
              aria-hidden="true"
            />
            <span className="text-[11px] font-bold tracking-tight text-slate-100">
              MST
            </span>
          </div>

          <button
            type="button"
            disabled={disabled}
            onClick={() => onMasterGainChange(1.0)}
            title="Reset master output to unity (100%)"
            className="mb-2 w-full rounded border border-slate-700/80 bg-slate-900 py-0.5 text-[10px] font-semibold text-slate-300 transition hover:border-cyan-400/50 hover:text-cyan-300"
          >
            0 dB
          </button>

          <div className="flex min-h-0 flex-1 items-stretch justify-center gap-1.5 py-1">
            <label htmlFor="master-fader" className="sr-only">
              Master gain
            </label>
            <input
              id="master-fader"
              type="range"
              min={0}
              max={2}
              step={0.01}
              value={masterGain}
              disabled={disabled}
              title={`Master: ${formatGainPct(masterGain)} (double-click to reset to 100%)`}
              onChange={(e) => onMasterGainChange(Number(e.target.value))}
              onDoubleClick={() => onMasterGainChange(1.0)}
              className="studio-fader"
            />

            <div
              className="flex items-stretch gap-[2px] rounded bg-[#070a11] p-[2px] border border-slate-800/80"
              aria-hidden="true"
            >
              {[8, 9].map((mIdx) => (
                <div
                  key={mIdx}
                  className="relative h-full w-[6px] overflow-hidden rounded-[2px] bg-slate-900/90"
                >
                  <div
                    ref={(el) => {
                      meterBarRefs.current[mIdx] = el;
                    }}
                    className="absolute inset-x-0 bottom-0 h-full origin-bottom rounded-[2px] will-change-transform"
                    style={{
                      transform: "scaleY(0)",
                      background:
                        "linear-gradient(to top, #10b981 0%, #22d3ee 55%, #f59e0b 82%, #f43f5e 95%)",
                    }}
                  />
                  <div
                    ref={(el) => {
                      peakHoldRefs.current[mIdx] = el;
                    }}
                    className="pointer-events-none absolute inset-0 opacity-0 will-change-transform"
                    style={{ transform: "translateY(100%)" }}
                  >
                    <div className="h-[2px] w-full bg-white" />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <button
            type="button"
            disabled={disabled}
            onClick={() => onMasterGainChange(1.0)}
            aria-label="Reset master gain to 100%"
            title="Click to reset master gain to 100%"
            className="font-mono-tabular mt-1 text-[10px] font-semibold text-cyan-300 hover:text-cyan-200"
          >
            {formatGainPct(masterGain)}
          </button>
          <span className="text-[9px] text-slate-400">Master</span>
        </div>
      </div>
    </aside>
  );
}
