import { useEffect, useRef } from "react";
import {
  formatChordParts,
  formatChordSymbol,
  formatKeyLabel,
  formatTimecode,
} from "../chords";
import type { ChordEvent, PitchClass } from "../types";
import { PlayIcon } from "./Icons";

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

  // Keep active chord centered without spawning continuous smooth-scroll compositor animations
  useEffect(() => {
    if (activeChordIndex >= 0 && activeTileRef.current) {
      activeTileRef.current.scrollIntoView({
        behavior: "auto",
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
      aria-label="Chord progression"
      className="flex shrink-0 items-stretch border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]"
    >
      {/* Active Chord Summary (matches StemMixer 228px column width for strict studio grid alignment!) */}
      <div className="flex w-[228px] shrink-0 flex-col justify-between border-r border-[var(--border-subtle)] px-3.5 py-2.5">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[10px] font-semibold tracking-[0.08em] text-[var(--text-muted)] uppercase">
            Chord
          </span>
          <button
            type="button"
            aria-pressed={preferFlats}
            onClick={onTogglePreferFlats}
            title="Toggle sharp (#) vs flat (♭) spelling"
            className="rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--text-secondary)] transition hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
          >
            {preferFlats ? "♭ Flat" : "# Sharp"}
          </button>
        </div>

        <div className="my-1 flex items-baseline justify-between gap-2">
          {activeChord && activeParts ? (
            <button
              type="button"
              onClick={() => onEditChord(activeChordIndex)}
              className="flex items-baseline rounded px-1 -mx-1 text-left transition hover:bg-[var(--bg-hover)]"
              title="Click to edit active chord"
            >
              <span className="text-[28px] leading-none font-bold tracking-tight text-[var(--text-primary)]">
                {activeParts.rootText}
              </span>
              {activeParts.suffixText && (
                <span className="text-lg leading-none font-medium text-[var(--text-secondary)]">
                  {activeParts.suffixText}
                </span>
              )}
              {activeParts.bassText && (
                <span className="text-2xl leading-none font-bold text-[var(--accent)]">
                  /{activeParts.bassText}
                </span>
              )}
            </button>
          ) : (
            <span className="text-2xl leading-none font-semibold text-[var(--text-muted)]">
              —
            </span>
          )}

          {activeChord?.user_edited && (
            <span className="rounded bg-[var(--warn-soft)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--warn)]">
              Edited
            </span>
          )}
        </div>

        <div className="flex items-center justify-between gap-2 text-[11px] text-[var(--text-secondary)]">
          <span className="truncate font-medium text-[var(--text-primary)]">
            {keyLabel}
          </span>
          <span className="font-mono-tabular shrink-0 text-[var(--text-muted)]">
            {effectiveBpm.toFixed(1)} BPM
          </span>
        </div>
      </div>

      {/* Horizontal Synchronized Chord Ribbon */}
      <div className="flex min-w-0 flex-1 items-center overflow-x-auto px-3 py-2">
        {chords.length === 0 ? (
          <div className="flex h-14 w-full items-center justify-center text-xs text-[var(--text-muted)]">
            No chord events detected.
          </div>
        ) : (
          <div className="flex items-stretch gap-1.5">
            {chords.map((chord, idx) => {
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
              const minWidthPx = Math.min(168, Math.max(76, Math.round(dur * 34)));

              return (
                <div
                  key={`${idx}-${chord.start_sec}`}
                  ref={isActive ? activeTileRef : null}
                  style={{ minWidth: `${minWidthPx}px` }}
                  className={`group relative flex shrink-0 flex-col justify-between rounded-lg border transition-colors ${
                    isActive
                      ? "border-[var(--accent-border)] bg-[var(--accent-soft)]"
                      : isPast
                        ? "border-transparent bg-[var(--bg-elevated)] opacity-60 hover:border-[var(--border-subtle)] hover:opacity-100"
                        : "border-[var(--border-subtle)] bg-[var(--bg-elevated)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => onEditChord(idx)}
                    aria-label={`Edit chord ${fullSymbol} at ${formatTimecode(chord.start_sec)}`}
                    className="flex flex-1 flex-col items-start justify-between px-2.5 py-2 text-left"
                  >
                    <div className="flex w-full items-center justify-between gap-1">
                      <span className="font-mono-tabular text-[10px] text-[var(--text-muted)]">
                        {formatTimecode(chord.start_sec).split(".")[0] ?? "00:00"}
                      </span>
                      {chord.user_edited && (
                        <span
                          className="h-1.5 w-1.5 rounded-full bg-[var(--warn)]"
                          title="Manually edited"
                        />
                      )}
                    </div>

                    <div className="mt-1 flex items-baseline">
                      <span className="text-[17px] leading-tight font-bold tracking-tight text-[var(--text-primary)]">
                        {parts.rootText}
                      </span>
                      {parts.suffixText && (
                        <span className="text-[13px] font-medium text-[var(--text-secondary)]">
                          {parts.suffixText}
                        </span>
                      )}
                      {parts.bassText && (
                        <span className="text-[15px] font-bold text-[var(--accent)]">
                          /{parts.bassText}
                        </span>
                      )}
                    </div>
                  </button>

                  {/* Sibling jump button (never nested inside edit button) */}
                  <button
                    type="button"
                    onClick={() => onSeekToSec(chord.start_sec)}
                    aria-label={`Seek to ${fullSymbol} at ${formatTimecode(chord.start_sec)}`}
                    title="Jump playhead here"
                    className="absolute right-1 bottom-1 rounded p-1 text-[var(--text-muted)] opacity-0 transition hover:bg-[var(--bg-hover)] hover:text-[var(--accent)] group-hover:opacity-100 focus-visible:opacity-100"
                  >
                    <PlayIcon className="h-2.5 w-2.5" />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
