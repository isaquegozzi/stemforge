import { useEffect, useRef, type CSSProperties, type RefObject } from "react";
import { formatTimecode } from "../chords";
import type { AudioTelemetryPacket, LoopRegionState } from "../types";
import {
  DrumsIcon,
  LoopIcon,
  MetronomeIcon,
  PauseIcon,
  PlayIcon,
  RestartIcon,
  VocalsIcon,
  VolumeIcon,
} from "./Icons";

interface TransportBarProps {
  hasTrack: boolean;
  isPlaying: boolean;
  seekVersion: number;
  telemetryRef: RefObject<AudioTelemetryPacket>;
  sampleRate: number;
  durationSecs: number;
  speed: number;
  pitchSemitones: number;
  transposeDrums: boolean;
  vocalFormantPreserve: boolean;
  loopRegion: LoopRegionState;
  metronomeEnabled: boolean;
  metronomeGain: number;
  masterGain: number;
  onTogglePlay: () => void;
  onRestart: () => void;
  onSpeedChange: (speed: number) => void;
  onPitchChange: (semitones: number) => void;
  onToggleDrumsLock: () => void;
  onToggleVocalFormant: () => void;
  onToggleLoop: () => void;
  onSetLoopA: () => void;
  onSetLoopB: () => void;
  onToggleMetronome: () => void;
  onMetronomeGainChange: (gain: number) => void;
  onMasterGainChange: (gain: number) => void;
}

const SPEED_PRESETS = [0.75, 1.0, 1.25] as const;

function linearPeakToMeter(linear: number): number {
  if (!Number.isFinite(linear) || linear <= 0.0004) {
    return 0;
  }
  const db = 20 * Math.log10(linear);
  return Math.max(0, Math.min(1, (db + 48) / 51));
}

export function TransportBar({
  hasTrack,
  isPlaying,
  seekVersion,
  telemetryRef,
  sampleRate,
  durationSecs,
  speed,
  pitchSemitones,
  transposeDrums,
  vocalFormantPreserve,
  loopRegion,
  metronomeEnabled,
  metronomeGain,
  masterGain,
  onTogglePlay,
  onRestart,
  onSpeedChange,
  onPitchChange,
  onToggleDrumsLock,
  onToggleVocalFormant,
  onToggleLoop,
  onSetLoopA,
  onSetLoopB,
  onToggleMetronome,
  onMetronomeGainChange,
  onMasterGainChange,
}: TransportBarProps) {
  const timecodeRef = useRef<HTMLSpanElement | null>(null);
  const masterMeterLRef = useRef<HTMLDivElement | null>(null);
  const masterMeterRRef = useRef<HTMLDivElement | null>(null);
  const masterSmoothedRef = useRef<[number, number]>([0, 0]);
  const masterWrittenRef = useRef<[number, number]>([-1, -1]);

  // Single on-demand rAF loop for both timecode and compact master stereo meter;
  // pauses completely when playback stops and meters decay to 0 (zero idle CPU!).
  useEffect(() => {
    let rafId = 0;
    let lastFormatted = "";
    let lastTime = performance.now();

    const syncFrame = (now: number) => {
      const dt = Math.min(0.05, Math.max(0.004, (now - lastTime) / 1000));
      lastTime = now;

      const el = timecodeRef.current;
      if (el) {
        const sec =
          hasTrack && sampleRate > 0
            ? telemetryRef.current.playheadFrame / sampleRate
            : 0;
        const formatted = formatTimecode(sec);
        if (formatted !== lastFormatted) {
          lastFormatted = formatted;
          el.textContent = formatted;
        }
      }

      const rawL = linearPeakToMeter(telemetryRef.current.masterPeaks[0]);
      const rawR = linearPeakToMeter(telemetryRef.current.masterPeaks[1]);
      const decay = Math.exp(-dt * 12);
      const nextL =
        rawL >= masterSmoothedRef.current[0]
          ? rawL
          : Math.max(rawL, masterSmoothedRef.current[0] * decay);
      const nextR =
        rawR >= masterSmoothedRef.current[1]
          ? rawR
          : Math.max(rawR, masterSmoothedRef.current[1] * decay);
      const qL = nextL < 0.004 ? 0 : nextL;
      const qR = nextR < 0.004 ? 0 : nextR;
      masterSmoothedRef.current = [qL, qR];

      if (
        Math.abs(qL - masterWrittenRef.current[0]) >= 0.004 ||
        (qL === 0 && masterWrittenRef.current[0] !== 0)
      ) {
        masterWrittenRef.current[0] = qL;
        if (masterMeterLRef.current) {
          masterMeterLRef.current.style.transform = `scaleX(${qL.toFixed(3)})`;
        }
      }
      if (
        Math.abs(qR - masterWrittenRef.current[1]) >= 0.004 ||
        (qR === 0 && masterWrittenRef.current[1] !== 0)
      ) {
        masterWrittenRef.current[1] = qR;
        if (masterMeterRRef.current) {
          masterMeterRRef.current.style.transform = `scaleX(${qR.toFixed(3)})`;
        }
      }

      if (isPlaying || qL > 0 || qR > 0) {
        rafId = window.requestAnimationFrame(syncFrame);
      }
    };

    rafId = window.requestAnimationFrame(syncFrame);
    return () => window.cancelAnimationFrame(rafId);
  }, [hasTrack, isPlaying, sampleRate, seekVersion, telemetryRef]);

  const drumsLocked = !transposeDrums;
  const speedPct = ((speed - 0.5) / 1.0) * 100;
  const masterPct = (masterGain / 2.0) * 100;
  const metroPct = (metronomeGain / 2.0) * 100;

  return (
    <footer className="shrink-0 border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] px-3.5 py-2">
      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-2">
        {/* Left: Transport + Timecode + A-B Loop */}
        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            disabled={!hasTrack}
            onClick={onRestart}
            aria-label="Restart playback"
            title="Jump to start or Loop A"
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] disabled:opacity-40"
          >
            <RestartIcon className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            disabled={!hasTrack}
            onClick={onTogglePlay}
            aria-label={isPlaying ? "Pause playback" : "Play track"}
            title={isPlaying ? "Pause (Space)" : "Play (Space)"}
            className="flex h-9 w-10 items-center justify-center rounded-lg bg-[var(--accent)] text-[var(--accent-contrast)] transition hover:bg-[var(--accent-hover)] disabled:opacity-40"
          >
            {isPlaying ? (
              <PauseIcon className="h-4 w-4" />
            ) : (
              <PlayIcon className="ml-0.5 h-4 w-4" />
            )}
          </button>

          <div className="font-mono-tabular flex items-baseline gap-1 whitespace-nowrap px-1 text-xs">
            <span
              ref={timecodeRef}
              className="font-semibold text-[var(--text-primary)]"
            >
              00:00.0
            </span>
            <span className="text-[var(--text-muted)]">/</span>
            <span className="text-[var(--text-muted)]">
              {formatTimecode(durationSecs)}
            </span>
          </div>

          <div
            className="h-5 w-px bg-[var(--border-subtle)]"
            aria-hidden="true"
          />

          {/* Compact A-B Loop controls */}
          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={!hasTrack}
              aria-pressed={loopRegion.enabled}
              onClick={onToggleLoop}
              title="Toggle A–B Loop (L)"
              className={`inline-flex h-8 items-center gap-1.5 whitespace-nowrap rounded-lg border px-2.5 text-xs font-medium transition ${
                loopRegion.enabled
                  ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
              } disabled:opacity-40`}
            >
              <LoopIcon className="h-3.5 w-3.5" />
              Loop
            </button>
            <button
              type="button"
              disabled={!hasTrack}
              onClick={onSetLoopA}
              title="Set Loop Start A at playhead ([)"
              className="font-mono-tabular flex h-8 w-7 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[11px] font-semibold text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] disabled:opacity-40"
            >
              A
            </button>
            <button
              type="button"
              disabled={!hasTrack}
              onClick={onSetLoopB}
              title="Set Loop End B at playhead (])"
              className="font-mono-tabular flex h-8 w-7 items-center justify-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[11px] font-semibold text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)] disabled:opacity-40"
            >
              B
            </button>
          </div>
        </div>

        {/* Center: Speed & Pitch Practice Controls (single-row, zero redundant BPM/Key duplication) */}
        <div className="flex flex-wrap items-center gap-2.5">
          {/* Speed */}
          <div className="flex items-center gap-1.5 whitespace-nowrap">
            <label
              htmlFor="speed-slider"
              className="text-[11px] font-medium text-[var(--text-secondary)]"
            >
              Speed
            </label>
            <input
              id="speed-slider"
              type="range"
              min={0.5}
              max={1.5}
              step={0.01}
              value={speed}
              aria-valuetext={`${Math.round(speed * 100)}%`}
              disabled={!hasTrack}
              style={
                {
                  "--range-fill": "var(--accent)",
                  "--range-pct": `${speedPct.toFixed(1)}%`,
                } as CSSProperties
              }
              onChange={(e) => onSpeedChange(Number(e.target.value))}
              onDoubleClick={() => onSpeedChange(1.0)}
              title="Playback speed 50%–150% (double-click resets)"
              className="studio-range w-20"
            />
            <button
              type="button"
              disabled={!hasTrack}
              onClick={() => onSpeedChange(1.0)}
              title="Click to reset speed to 100%"
              className="font-mono-tabular w-9 text-right text-xs font-semibold text-[var(--text-primary)] hover:text-[var(--accent)] disabled:opacity-40"
            >
              {Math.round(speed * 100)}%
            </button>
            <div className="hidden items-center gap-0.5 xl:flex">
              {SPEED_PRESETS.map((preset) => {
                const active = Math.abs(speed - preset) < 0.005;
                return (
                  <button
                    key={preset}
                    type="button"
                    disabled={!hasTrack}
                    onClick={() => onSpeedChange(preset)}
                    className={`font-mono-tabular rounded px-1.5 py-0.5 text-[10px] font-medium transition ${
                      active
                        ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                    } disabled:opacity-40`}
                  >
                    {preset}×
                  </button>
                );
              })}
            </div>
          </div>

          <div
            className="h-5 w-px bg-[var(--border-subtle)]"
            aria-hidden="true"
          />

          {/* Pitch Stepper + Drums Lock + Vocal Formants */}
          <div className="flex items-center gap-1.5 whitespace-nowrap">
            <span className="text-[11px] font-medium text-[var(--text-secondary)]">
              Pitch
            </span>
            <div className="flex items-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]">
              <button
                type="button"
                disabled={!hasTrack || pitchSemitones <= -6}
                onClick={() => onPitchChange(pitchSemitones - 1)}
                aria-label="Transpose down 1 semitone"
                className="flex h-7 w-7 items-center justify-center text-sm font-semibold text-[var(--text-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] disabled:opacity-35"
              >
                −
              </button>
              <button
                type="button"
                disabled={!hasTrack}
                onClick={() => onPitchChange(0)}
                title="Click to reset pitch to 0 semitones"
                className="font-mono-tabular min-w-[42px] px-1 text-center text-xs font-semibold text-[var(--text-primary)] hover:text-[var(--accent)] disabled:opacity-40"
              >
                {pitchSemitones > 0 ? `+${pitchSemitones}` : pitchSemitones} st
              </button>
              <button
                type="button"
                disabled={!hasTrack || pitchSemitones >= 6}
                onClick={() => onPitchChange(pitchSemitones + 1)}
                aria-label="Transpose up 1 semitone"
                className="flex h-7 w-7 items-center justify-center text-sm font-semibold text-[var(--text-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)] disabled:opacity-35"
              >
                +
              </button>
            </div>

            <button
              type="button"
              disabled={!hasTrack}
              aria-pressed={drumsLocked}
              onClick={onToggleDrumsLock}
              title="Keep drums locked at 0 semitones when transposing"
              className={`inline-flex h-7 items-center gap-1 rounded-lg border px-2 text-[11px] font-medium transition ${
                drumsLocked
                  ? "border-[var(--border-strong)] bg-[var(--bg-elevated)] text-[var(--stem-drums)]"
                  : "border-transparent text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
              } disabled:opacity-40`}
            >
              <DrumsIcon className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">0 st</span>
            </button>

            <button
              type="button"
              disabled={!hasTrack}
              aria-pressed={vocalFormantPreserve}
              onClick={onToggleVocalFormant}
              title="Preserve natural vocal formants when pitch-shifting"
              className={`inline-flex h-7 items-center gap-1 rounded-lg border px-2 text-[11px] font-medium transition ${
                vocalFormantPreserve
                  ? "border-[var(--border-strong)] bg-[var(--bg-elevated)] text-[var(--stem-vocals)]"
                  : "border-transparent text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
              } disabled:opacity-40`}
            >
              <VocalsIcon className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">Formant</span>
            </button>
          </div>
        </div>

        {/* Right: Metronome + Master Output */}
        <div className="flex shrink-0 items-center gap-2">
          {/* Metronome toggle + progressive-disclosure gain slider */}
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              disabled={!hasTrack}
              aria-pressed={metronomeEnabled}
              onClick={onToggleMetronome}
              title="Toggle beat-grid metronome (M)"
              className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition ${
                metronomeEnabled
                  ? "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
              } disabled:opacity-40`}
            >
              <MetronomeIcon className="h-3.5 w-3.5" />
              Click
            </button>

            {metronomeEnabled && (
              <>
                <label htmlFor="metronome-gain-slider" className="sr-only">
                  Metronome volume
                </label>
                <input
                  id="metronome-gain-slider"
                  type="range"
                  min={0}
                  max={2}
                  step={0.05}
                  value={metronomeGain}
                  aria-valuetext={`${Math.round(metronomeGain * 100)}%`}
                  disabled={!hasTrack}
                  style={
                    {
                      "--range-fill": "var(--accent)",
                      "--range-pct": `${metroPct.toFixed(1)}%`,
                    } as CSSProperties
                  }
                  onChange={(e) =>
                    onMetronomeGainChange(Number(e.target.value))
                  }
                  title={`Metronome volume: ${Math.round(metronomeGain * 100)}%`}
                  className="studio-range w-14"
                />
              </>
            )}
          </div>

          <div
            className="h-5 w-px bg-[var(--border-subtle)]"
            aria-hidden="true"
          />

          {/* Master volume + compact stereo output meter */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={!hasTrack}
              onClick={() => onMasterGainChange(1.0)}
              aria-label="Reset master gain to 100%"
              title={`Master: ${Math.round(masterGain * 100)}% (click to reset)`}
              className="text-[var(--text-secondary)] transition hover:text-[var(--text-primary)] disabled:opacity-40"
            >
              <VolumeIcon className="h-4 w-4" />
            </button>
            <div className="flex w-20 flex-col gap-1">
              <label htmlFor="master-gain-slider" className="sr-only">
                Master volume
              </label>
              <input
                id="master-gain-slider"
                type="range"
                min={0}
                max={2}
                step={0.01}
                value={masterGain}
                aria-valuetext={`${Math.round(masterGain * 100)}%`}
                disabled={!hasTrack}
                style={
                  {
                    "--range-fill": "var(--text-primary)",
                    "--range-pct": `${masterPct.toFixed(1)}%`,
                  } as CSSProperties
                }
                onChange={(e) => onMasterGainChange(Number(e.target.value))}
                onDoubleClick={() => onMasterGainChange(1.0)}
                className="studio-range h-4"
              />
              <div className="flex flex-col gap-[2px]" aria-hidden="true">
                <div className="h-[2.5px] w-full overflow-hidden rounded-full bg-[var(--bg-recessed)]">
                  <div
                    ref={masterMeterLRef}
                    className="h-full w-full origin-left rounded-full bg-[var(--ok)]"
                    style={{ transform: "scaleX(0)" }}
                  />
                </div>
                <div className="h-[2.5px] w-full overflow-hidden rounded-full bg-[var(--bg-recessed)]">
                  <div
                    ref={masterMeterRRef}
                    className="h-full w-full origin-left rounded-full bg-[var(--ok)]"
                    style={{ transform: "scaleX(0)" }}
                  />
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </footer>
  );
}
