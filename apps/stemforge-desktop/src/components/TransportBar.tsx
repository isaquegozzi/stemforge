import { useEffect, useRef, type RefObject } from "react";
import {
  Drum,
  Gauge,
  Mic2,
  Minus,
  Pause,
  Play,
  Plus,
  Repeat,
  SkipBack,
  Volume2,
} from "lucide-react";
import { formatKeyLabel, formatTimecode } from "../chords";
import type {
  AudioTelemetryPacket,
  LoopRegionState,
  PitchClass,
} from "../types";

interface TransportBarProps {
  hasTrack: boolean;
  isPlaying: boolean;
  telemetryRef: RefObject<AudioTelemetryPacket>;
  sampleRate: number;
  durationSecs: number;
  bpm: number;
  keyRoot: PitchClass;
  keyIsMinor: boolean;
  preferFlats: boolean;
  speed: number;
  pitchSemitones: number;
  transposeDrums: boolean;
  vocalFormantPreserve: boolean;
  loopRegion: LoopRegionState;
  metronomeEnabled: boolean;
  metronomeGain: number;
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
}

const SPEED_PRESETS = [0.75, 1.0, 1.25] as const;

export function TransportBar({
  hasTrack,
  isPlaying,
  telemetryRef,
  sampleRate,
  durationSecs,
  bpm,
  keyRoot,
  keyIsMinor,
  preferFlats,
  speed,
  pitchSemitones,
  transposeDrums,
  vocalFormantPreserve,
  loopRegion,
  metronomeEnabled,
  metronomeGain,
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
}: TransportBarProps) {
  const timecodeRef = useRef<HTMLSpanElement | null>(null);

  // Direct DOM timecode updates (zero periodic React re-renders during playback)
  useEffect(() => {
    let rafId = 0;
    let lastFormatted = "";

    const updateTimecode = () => {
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
      rafId = window.requestAnimationFrame(updateTimecode);
    };

    rafId = window.requestAnimationFrame(updateTimecode);
    return () => window.cancelAnimationFrame(rafId);
  }, [hasTrack, sampleRate, telemetryRef]);

  const drumsLocked = !transposeDrums;
  const effectiveBpm = bpm * speed;
  const transposedKey = formatKeyLabel(
    keyRoot,
    keyIsMinor,
    pitchSemitones,
    preferFlats,
  );

  return (
    <footer className="shrink-0 border-t border-slate-800/80 bg-[#111624] px-4 py-2.5">
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2.5">
        {/* Left: Playback Transport + Timecode + A-B Loop */}
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            disabled={!hasTrack}
            onClick={onRestart}
            aria-label="Restart playback"
            title="Jump to start (or Loop A)"
            className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-700/80 bg-slate-900 text-slate-200 transition hover:border-slate-500 hover:bg-slate-800 disabled:opacity-40"
          >
            <SkipBack className="h-4 w-4" aria-hidden="true" />
          </button>

          <button
            type="button"
            disabled={!hasTrack}
            onClick={onTogglePlay}
            aria-label={isPlaying ? "Pause playback" : "Play track"}
            title={isPlaying ? "Pause (Space)" : "Play (Space)"}
            className="flex h-10 w-11 items-center justify-center rounded-lg bg-cyan-400 text-slate-950 shadow-[0_0_20px_rgba(34,211,238,0.3)] transition hover:bg-cyan-300 disabled:opacity-40 disabled:shadow-none"
          >
            {isPlaying ? (
              <Pause className="h-5 w-5 fill-current" aria-hidden="true" />
            ) : (
              <Play
                className="ml-0.5 h-5 w-5 fill-current"
                aria-hidden="true"
              />
            )}
          </button>

          <div className="font-mono-tabular flex items-baseline gap-1 rounded-lg border border-slate-800 bg-[#090c14] px-2.5 py-1.5 text-xs">
            <span ref={timecodeRef} className="font-semibold text-cyan-300">
              00:00.0
            </span>
            <span className="text-slate-600">/</span>
            <span className="text-slate-400">
              {formatTimecode(durationSecs)}
            </span>
          </div>

          {/* A-B Loop Cluster */}
          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-[#090c14] p-1">
            <button
              type="button"
              disabled={!hasTrack}
              aria-pressed={loopRegion.enabled}
              onClick={onToggleLoop}
              title="Toggle A–B Loop (L)"
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-semibold transition ${
                loopRegion.enabled
                  ? "bg-cyan-400/20 text-cyan-300 border border-cyan-400/50"
                  : "border border-transparent text-slate-400 hover:bg-slate-800/80 hover:text-slate-200"
              } disabled:opacity-40`}
            >
              <Repeat className="h-3.5 w-3.5" aria-hidden="true" />
              Loop
            </button>
            <button
              type="button"
              disabled={!hasTrack}
              onClick={onSetLoopA}
              title="Set Loop Start A at current playhead ([)"
              className="rounded-md px-1.5 py-1 text-[11px] font-semibold text-slate-300 transition hover:bg-slate-800 hover:text-cyan-300 disabled:opacity-40"
            >
              Set A
            </button>
            <button
              type="button"
              disabled={!hasTrack}
              onClick={onSetLoopB}
              title="Set Loop End B at current playhead (])"
              className="rounded-md px-1.5 py-1 text-[11px] font-semibold text-slate-300 transition hover:bg-slate-800 hover:text-cyan-300 disabled:opacity-40"
            >
              Set B
            </button>
          </div>
        </div>

        {/* Center: Speed & Pitch Practice Controls */}
        <div className="flex flex-wrap items-center gap-3">
          {/* Speed Control */}
          <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-[#090c14] px-2.5 py-1.5">
            <div className="flex flex-col">
              <label
                htmlFor="speed-slider"
                className="flex items-center gap-1 text-[10px] font-semibold tracking-wider text-slate-400 uppercase"
              >
                <Gauge className="h-3 w-3 text-cyan-400" aria-hidden="true" />
                Speed
                <span className="font-mono-tabular ml-1 text-slate-100">
                  {Math.round(speed * 100)}%
                </span>
              </label>
              <div className="mt-1 flex items-center gap-1.5">
                <input
                  id="speed-slider"
                  type="range"
                  min={0.5}
                  max={1.5}
                  step={0.01}
                  value={speed}
                  disabled={!hasTrack}
                  onChange={(e) => onSpeedChange(Number(e.target.value))}
                  onDoubleClick={() => onSpeedChange(1.0)}
                  title="Playback speed 50%–150% (double-click resets to 100%)"
                  className="studio-slider w-24"
                />
                <span className="font-mono-tabular text-[10px] text-cyan-300">
                  {hasTrack ? `${effectiveBpm.toFixed(0)} BPM` : "-- BPM"}
                </span>
              </div>
            </div>

            <div className="flex flex-col gap-0.5 border-l border-slate-800 pl-2">
              <div className="flex items-center gap-1">
                {SPEED_PRESETS.map((preset) => {
                  const active = Math.abs(speed - preset) < 0.005;
                  return (
                    <button
                      key={preset}
                      type="button"
                      disabled={!hasTrack}
                      onClick={() => onSpeedChange(preset)}
                      className={`font-mono-tabular rounded px-1.5 py-0.5 text-[10px] font-semibold transition ${
                        active
                          ? "bg-cyan-400/20 text-cyan-300 border border-cyan-400/40"
                          : "border border-slate-800 bg-slate-900 text-slate-400 hover:border-slate-600 hover:text-slate-200"
                      } disabled:opacity-40`}
                    >
                      {preset}×
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Pitch Control */}
          <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-[#090c14] px-2.5 py-1.5">
            <div className="flex flex-col">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="pitch-slider"
                  className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase"
                >
                  Pitch{" "}
                  <span className="font-mono-tabular ml-0.5 text-slate-100">
                    {pitchSemitones > 0
                      ? `+${pitchSemitones}`
                      : pitchSemitones}{" "}
                    st
                  </span>
                </label>
                {hasTrack && (
                  <span className="rounded bg-cyan-500/15 px-1.5 py-0 text-[10px] font-semibold text-cyan-300">
                    {transposedKey}
                  </span>
                )}
              </div>

              <div className="mt-1 flex items-center gap-1">
                <button
                  type="button"
                  disabled={!hasTrack || pitchSemitones <= -6}
                  aria-label="Transpose down one semitone"
                  onClick={() => onPitchChange(Math.max(-6, pitchSemitones - 1))}
                  className="flex h-5 w-5 items-center justify-center rounded border border-slate-700 bg-slate-900 text-slate-300 hover:border-cyan-400/60 hover:text-white disabled:opacity-35"
                >
                  <Minus className="h-3 w-3" aria-hidden="true" />
                </button>
                <input
                  id="pitch-slider"
                  type="range"
                  min={-6}
                  max={6}
                  step={1}
                  value={pitchSemitones}
                  disabled={!hasTrack}
                  onChange={(e) => onPitchChange(Number(e.target.value))}
                  onDoubleClick={() => onPitchChange(0)}
                  title="Pitch shift -6 to +6 semitones (double-click resets to 0)"
                  className="studio-slider w-20"
                />
                <button
                  type="button"
                  disabled={!hasTrack || pitchSemitones >= 6}
                  aria-label="Transpose up one semitone"
                  onClick={() => onPitchChange(Math.min(6, pitchSemitones + 1))}
                  className="flex h-5 w-5 items-center justify-center rounded border border-slate-700 bg-slate-900 text-slate-300 hover:border-cyan-400/60 hover:text-white disabled:opacity-35"
                >
                  <Plus className="h-3 w-3" aria-hidden="true" />
                </button>
                {pitchSemitones !== 0 && (
                  <button
                    type="button"
                    disabled={!hasTrack}
                    onClick={() => onPitchChange(0)}
                    className="ml-0.5 rounded border border-slate-700 px-1 py-0.5 text-[10px] text-slate-300 hover:border-cyan-400/50 hover:text-cyan-300"
                    title="Reset pitch to original key"
                  >
                    0
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Right: DSP Switches + Metronome */}
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!hasTrack}
            aria-pressed={drumsLocked}
            onClick={onToggleDrumsLock}
            title="Keep drums locked at 0 semitones when transposing the song key"
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              drumsLocked
                ? "border-amber-500/50 bg-amber-500/15 text-amber-300"
                : "border-slate-700/80 bg-slate-900 text-slate-400 hover:text-slate-200"
            } disabled:opacity-40`}
          >
            <Drum className="h-3.5 w-3.5" aria-hidden="true" />
            Drums 0 st
          </button>

          <button
            type="button"
            disabled={!hasTrack}
            aria-pressed={vocalFormantPreserve}
            onClick={onToggleVocalFormant}
            title="Preserve natural vocal formants when shifting pitch"
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              vocalFormantPreserve
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                : "border-slate-700/80 bg-slate-900 text-slate-400 hover:text-slate-200"
            } disabled:opacity-40`}
          >
            <Mic2 className="h-3.5 w-3.5" aria-hidden="true" />
            Formants
          </button>

          {/* Metronome Toggle + Volume */}
          <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-[#090c14] px-2 py-1">
            <button
              type="button"
              disabled={!hasTrack}
              aria-pressed={metronomeEnabled}
              onClick={onToggleMetronome}
              title="Toggle beat-synced metronome click (M)"
              className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-semibold transition ${
                metronomeEnabled
                  ? "bg-cyan-400/20 text-cyan-300 border border-cyan-400/50"
                  : "border border-transparent text-slate-400 hover:bg-slate-800 hover:text-slate-200"
              } disabled:opacity-40`}
            >
              <Volume2 className="h-3.5 w-3.5" aria-hidden="true" />
              Click
            </button>
            <label htmlFor="metronome-gain" className="sr-only">
              Metronome click volume
            </label>
            <input
              id="metronome-gain"
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={metronomeGain}
              disabled={!hasTrack}
              onChange={(e) => onMetronomeGainChange(Number(e.target.value))}
              title={`Metronome volume: ${Math.round(metronomeGain * 100)}%`}
              className="studio-slider w-14"
            />
          </div>
        </div>
      </div>
    </footer>
  );
}
