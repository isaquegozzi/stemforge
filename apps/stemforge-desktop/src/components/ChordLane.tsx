import { useEffect, useRef } from "react";
import { Edit3, Music2, Play } from "lucide-react";
import {
  formatChordParts,
  formatChordSymbol,
  formatKeyLabel,
  formatTimecode,
} from "../chords";
import type { ChordEvent, PitchClass } from "../types";

interface ChordLaneProps {
  chords: readonly ChordEvent[];
  activeChordIndex: number;
  keyRoot: PitchClass;
  keyIsMinor: boolean;
  bpm: number;
  speed: number;
  pitchSemitones: number;
  preferFlats: boolean;
  onTogglePreferFlats: () => void;
  onEditChord: (index: number) => void;
  onSeekToSec: (sec: number) => void;
}

export function ChordLane({
  chords,
  activeChordIndex,
  keyRoot,
  keyIsMinor,
  bpm,
  speed,
  pitchSemitones,
  preferFlats,
  onTogglePreferFlats,
  onEditChord,
  onSeekToSec,
}: ChordLaneProps) {
  const activeTileRef = useRef<HTMLDivElement | null>(null);

  // Smoothly keep the active chord visible in the strip whenever the chord index changes
  useEffect(() => {
    if (activeChordIndex >= 0 && activeTileRef.current) {
      activeTileRef.current.scrollIntoView({
        behavior: "smooth",
        inline: "center",
        block: "nearest",
      });
    }
  }, [activeChordIndex]);

  const activeChord =
    activeChordIndex >= 0 ? (chords[activeChordIndex] ?? null) : null;
  const activeParts = activeChord
    ? formatChordParts(activeChord, pitchSemitones, preferFlats)
    : null;
  const keyLabel = formatKeyLabel(
    keyRoot,
    keyIsMinor,
    pitchSemitones,
    preferFlats,
  );
  const effectiveBpm = bpm * speed;

  return (
    <section
      aria-label="Chord progression timeline"
      className="flex shrink-0 items-stretch gap-3 rounded-xl border border-slate-800/80 bg-[#131826] p-3"
    >
      {/* Active Chord Hero Readout */}
      <div className="flex w-56 shrink-0 flex-col justify-between rounded-lg border border-slate-800/90 bg-[#090c14] px-3.5 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
            <Music2 className="h-3.5 w-3.5 text-cyan-400" aria-hidden="true" />
            Now Playing
          </span>
          <button
            type="button"
            aria-pressed={preferFlats}
            onClick={onTogglePreferFlats}
            title="Toggle sharp (#) vs flat (♭) enharmonic spelling"
            className="rounded-md border border-slate-700/80 bg-slate-900 px-2 py-0.5 text-[11px] font-semibold text-slate-300 transition hover:border-cyan-400/60 hover:text-cyan-300"
          >
            {preferFlats ? "♭ Flats" : "# Sharps"}
          </button>
        </div>

        <div className="my-1 flex items-baseline justify-between gap-2">
          {activeChord && activeParts ? (
            <button
              type="button"
              onClick={() => onEditChord(activeChordIndex)}
              className="group flex items-baseline gap-0.5 rounded-md px-1 -mx-1 text-left transition hover:bg-slate-800/60"
              title="Click to edit active chord"
            >
              <span className="text-3xl font-bold tracking-tight text-slate-50">
                {activeParts.rootText}
              </span>
              {activeParts.suffixText && (
                <span className="text-xl font-semibold text-slate-300">
                  {activeParts.suffixText}
                </span>
              )}
              {activeParts.bassText && (
                <span className="text-2xl font-bold text-cyan-400">
                  /{activeParts.bassText}
                </span>
              )}
              <Edit3
                className="ml-2 h-3.5 w-3.5 self-center text-slate-500 opacity-0 transition group-hover:opacity-100"
                aria-hidden="true"
              />
            </button>
          ) : (
            <span className="text-3xl font-bold tracking-tight text-slate-600">
              —
            </span>
          )}

          {activeChord?.user_edited && (
            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300 border border-amber-500/30">
              Edited
            </span>
          )}
        </div>

        <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
          <span className="truncate font-medium text-slate-300">
            Key:{" "}
            <strong className="font-semibold text-cyan-300">{keyLabel}</strong>
          </span>
          <span className="font-mono-tabular shrink-0 text-slate-400">
            {effectiveBpm.toFixed(1)} BPM
          </span>
        </div>
      </div>

      {/* Synchronized Horizontal Chord Timeline */}
      <div className="flex min-w-0 flex-1 flex-col justify-between gap-1.5">
        <div className="flex items-center justify-between text-[11px] text-slate-400">
          <span>
            Chord Timeline{" "}
            <span className="text-slate-500">
              (click any chord to correct root, quality, or slash bass)
            </span>
          </span>
          <span className="font-mono-tabular text-slate-500">
            {chords.length} {chords.length === 1 ? "chord" : "chords"}
            {pitchSemitones !== 0 && (
              <span className="ml-2 text-cyan-400">
                Transposed {pitchSemitones > 0 ? `+${pitchSemitones}` : pitchSemitones} st
              </span>
            )}
          </span>
        </div>

        <div className="flex items-stretch gap-2 overflow-x-auto pb-1">
          {chords.length === 0 ? (
            <div className="flex h-[68px] w-full items-center justify-center rounded-lg border border-dashed border-slate-800 text-xs text-slate-500">
              No chord events detected for this track.
            </div>
          ) : (
            chords.map((chord, idx) => {
              const isActive = idx === activeChordIndex;
              const isPast = activeChordIndex >= 0 && idx < activeChordIndex;
              const parts = formatChordParts(
                chord,
                pitchSemitones,
                preferFlats,
              );
              const fullSymbol = formatChordSymbol(
                chord,
                pitchSemitones,
                preferFlats,
              );
              const dur = Math.max(0.5, chord.end_sec - chord.start_sec);
              const minWidthPx = Math.min(180, Math.max(82, Math.round(dur * 38)));

              return (
                <div
                  key={`${idx}-${chord.start_sec}`}
                  ref={isActive ? activeTileRef : null}
                  style={{ minWidth: `${minWidthPx}px` }}
                  className={`group relative flex shrink-0 flex-col justify-between rounded-lg border transition ${
                    isActive
                      ? "border-cyan-400 bg-cyan-500/12 shadow-[0_0_20px_rgba(34,211,238,0.16)]"
                      : isPast
                        ? "border-slate-800/70 bg-[#0d111d] opacity-70 hover:opacity-100 hover:border-slate-700"
                        : "border-slate-800 bg-[#0f1422] hover:border-slate-600"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onEditChord(idx)}
                    aria-label={`Edit chord ${fullSymbol} at ${formatTimecode(chord.start_sec)}`}
                    className="flex flex-1 flex-col items-start justify-between px-2.5 py-2 text-left"
                  >
                    <div className="flex w-full items-center justify-between gap-1.5">
                      <span className="font-mono-tabular text-[10px] text-slate-400">
                        {formatTimecode(chord.start_sec).split(".")[0] ?? "00:00"}
                      </span>
                      {chord.user_edited && (
                        <span
                          className="h-1.5 w-1.5 rounded-full bg-amber-400"
                          title="Manually edited chord"
                        />
                      )}
                    </div>

                    <div className="mt-1 flex items-baseline">
                      <span
                        className={`text-lg font-bold tracking-tight ${
                          isActive ? "text-white" : "text-slate-100"
                        }`}
                      >
                        {parts.rootText}
                      </span>
                      {parts.suffixText && (
                        <span className="text-sm font-medium text-slate-300">
                          {parts.suffixText}
                        </span>
                      )}
                      {parts.bassText && (
                        <span className="text-base font-bold text-cyan-400">
                          /{parts.bassText}
                        </span>
                      )}
                    </div>
                  </button>

                  {/* Sibling seek button (never nested inside edit button) */}
                  <button
                    type="button"
                    onClick={() => onSeekToSec(chord.start_sec)}
                    aria-label={`Seek to ${fullSymbol} at ${formatTimecode(chord.start_sec)}`}
                    title="Jump playhead to this chord"
                    className="absolute right-1 bottom-1 rounded p-1 text-slate-500 opacity-0 transition hover:bg-slate-800 hover:text-cyan-300 group-hover:opacity-100 focus-visible:opacity-100"
                  >
                    <Play className="h-3 w-3" aria-hidden="true" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </div>
    </section>
  );
}
