import { useCallback, useEffect, useRef, useState } from "react";
import {
  applyChordOverride,
  cancelActiveJob,
  createDemoTrack,
  createEmptyTelemetry,
  downloadModel,
  exportAudio,
  getModelStatus,
  isTauriRuntime,
  loadAndSeparateFile,
  openAudioFileDialog,
  revertChordOverride,
  saveExportFileDialog,
  seekFrame,
  setLoopRegion,
  setMasterGain,
  setMetronome,
  setPitchSemitones,
  setPlaying,
  setSpeed,
  setStemState,
  setTransposeDrums,
  setVocalFormantPreserve,
  subscribeFileDrop,
  subscribeTelemetry,
} from "./api";
import { findActiveChordIndex } from "./chords";
import { ChordEditDialog } from "./components/ChordEditDialog";
import { ChordLane } from "./components/ChordLane";
import { ExportDialog } from "./components/ExportDialog";
import {
  AlertIcon,
  CloseIcon,
  ExportIcon,
  MoonIcon,
  OpenFileIcon,
  StemForgeLogo,
  SunIcon,
  UploadDropIcon,
} from "./components/Icons";
import { ModelSetupModal } from "./components/ModelSetupModal";
import { StemMixer } from "./components/StemMixer";
import { TransportBar } from "./components/TransportBar";
import { WaveformCanvas } from "./components/WaveformCanvas";
import {
  applyColorSchemeMeta,
  readStoredScheme,
  resolveCurrentTheme,
  subscribeThemeChanges,
  toggleColorScheme,
  type ResolvedTheme,
} from "./theme";
import {
  STEM_ORDER,
  type AudioTelemetryPacket,
  type ChordQuality,
  type DownloadProgressEvent,
  type ExportFormat,
  type ExportTargetDto,
  type LoopRegionState,
  type ModelStatusDto,
  type PipelineProgressEvent,
  type PitchClass,
  type StemChannelState,
  type StemKind,
  type TrackLoadedDto,
} from "./types";

interface ToastMessage {
  id: number;
  kind: "info" | "success" | "error";
  text: string;
}

function createDefaultStems(): Record<StemKind, StemChannelState> {
  return {
    Drums: { gain: 1.0, mute: false, solo: false },
    Bass: { gain: 1.0, mute: false, solo: false },
    Other: { gain: 1.0, mute: false, solo: false },
    Vocals: { gain: 1.0, mute: false, solo: false },
  };
}

function formatErrorMessage(err: unknown): string {
  if (err instanceof Error && err.message) {
    return err.message;
  }
  if (typeof err === "string" && err.length > 0) {
    return err;
  }
  return "An unexpected error occurred.";
}

function formatStageLabel(stage: string): string {
  switch (stage) {
    case "downloading":
      return "Downloading HTDemucs Weights";
    case "decoding":
      return "Decoding Audio";
    case "resampling":
      return "Resampling Audio";
    case "loadingModel":
      return "Initializing Local ONNX Session";
    case "separating":
      return "Separating 4 Stems";
    case "analyzingChords":
      return "Detecting Beat Grid & Chords";
    case "preparingPlayback":
      return "Preparing Audio Engine";
    case "done":
      return "Ready";
    default:
      return stage || "Processing Track";
  }
}

export function App() {
  const inTauri = isTauriRuntime();

  // Theme state synced cleanly with `<meta name="color-scheme">` and OS preference
  const [theme, setTheme] = useState<ResolvedTheme>(resolveCurrentTheme);

  // 60 Hz telemetry lives strictly in a ref (zero 60 Hz React re-renders!)
  const telemetryRef = useRef<AudioTelemetryPacket>(createEmptyTelemetry());
  const trackRef = useRef<TrackLoadedDto | null>(null);

  // Change-detection refs so React only updates on meaningful transitions
  const lastPlayingRef = useRef(false);
  const lastPausedFrameRef = useRef(-1);
  const lastChordIdxRef = useRef(-1);
  const lastUnderrunRef = useRef(0);
  const pipelineBusyRef = useRef(false);

  // Core workstation state
  const [modelStatus, setModelStatus] = useState<ModelStatusDto | null>(null);
  const [track, setTrack] = useState<TrackLoadedDto | null>(() => {
    if (!inTauri) {
      return createDemoTrack();
    }
    return null;
  });
  trackRef.current = track;

  // Low-frequency synced display states
  const [isPlaying, setIsPlayingState] = useState(false);
  const [seekVersion, setSeekVersion] = useState(0);
  const [activeChordIndex, setActiveChordIndex] = useState(-1);
  const [underrunCount, setUnderrunCount] = useState(0);

  // Mixer & Practice DSP controls
  const [stemStates, setStemStates] =
    useState<Record<StemKind, StemChannelState>>(createDefaultStems);
  const [masterGain, setMasterGainState] = useState(1.0);
  const [speed, setSpeedState] = useState(1.0);
  const [pitchSemitones, setPitchSemitonesState] = useState(0);
  const [transposeDrums, setTransposeDrumsState] = useState(false);
  const [vocalFormantPreserve, setVocalFormantPreserveState] = useState(true);
  const [loopRegion, setLoopRegionState] = useState<LoopRegionState>({
    enabled: false,
    startFrame: 0,
    endFrame: 0,
  });
  const [metronomeEnabled, setMetronomeEnabledState] = useState(false);
  const [metronomeGain, setMetronomeGainState] = useState(0.5);
  const [preferFlats, setPreferFlats] = useState(false);

  // Active jobs & overlays
  const [dragHover, setDragHover] = useState(false);
  const [pipelineJob, setPipelineJob] = useState<{
    fileName: string;
    progress: PipelineProgressEvent;
  } | null>(null);

  // Modals
  const [modelModalOpen, setModelModalOpen] = useState(false);
  const [modelDownloading, setModelDownloading] = useState(false);
  const [modelDownloadProgress, setModelDownloadProgress] =
    useState<DownloadProgressEvent | null>(null);
  const [modelDownloadError, setModelDownloadError] = useState<string | null>(
    null,
  );
  const [editingChordIndex, setEditingChordIndex] = useState<number | null>(
    null,
  );
  const [exportModalOpen, setExportModalOpen] = useState(false);

  // Toast feedback
  const [toast, setToast] = useState<ToastMessage | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = useCallback(
    (kind: ToastMessage["kind"], text: string) => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
      setToast({ id: Date.now(), kind, text });
      toastTimerRef.current = window.setTimeout(() => {
        setToast(null);
      }, 4200);
    },
    [],
  );

  useEffect(() => {
    applyColorSchemeMeta(readStoredScheme());
    return subscribeThemeChanges(setTheme);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, []);

  const handleToggleTheme = useCallback(() => {
    setTheme(toggleColorScheme());
  }, []);

  // Fetch initial model & audio readiness status on boot
  useEffect(() => {
    let mounted = true;
    void getModelStatus()
      .then((status) => {
        if (!mounted) {
          return;
        }
        setModelStatus(status);
        if (inTauri && !status.cached) {
          setModelModalOpen(true);
        }
      })
      .catch((err) => {
        if (mounted) {
          showToast("error", `Status check failed: ${formatErrorMessage(err)}`);
        }
      });

    return () => {
      mounted = false;
    };
  }, [inTauri, showToast]);

  // Subscribe to 60 Hz binary telemetry stream (strictly zero 60 Hz setState!)
  useEffect(() => {
    let disposed = false;
    let unsubscribe: (() => void) | null = null;

    void subscribeTelemetry((packet) => {
      if (disposed) {
        return;
      }

      const currentTrack = trackRef.current;
      if (
        currentTrack &&
        packet.trackId !== 0 &&
        packet.trackId !== currentTrack.id
      ) {
        return;
      }

      telemetryRef.current = packet;

      if (packet.isPlaying !== lastPlayingRef.current) {
        lastPlayingRef.current = packet.isPlaying;
        setIsPlayingState(packet.isPlaying);
      }

      // Snap playhead to exact final stopped RT frame after optimistic pause or paused seek
      if (!packet.isPlaying && packet.playheadFrame !== lastPausedFrameRef.current) {
        lastPausedFrameRef.current = packet.playheadFrame;
        setSeekVersion((v) => v + 1);
      } else if (packet.isPlaying) {
        lastPausedFrameRef.current = -1;
      }

      if (packet.underrunCount !== lastUnderrunRef.current) {
        lastUnderrunRef.current = packet.underrunCount;
        setUnderrunCount(packet.underrunCount);
      }

      if (currentTrack && currentTrack.sampleRate > 0) {
        const sec = packet.playheadFrame / currentTrack.sampleRate;
        const chordIdx = findActiveChordIndex(currentTrack.chords, sec);
        if (chordIdx !== lastChordIdxRef.current) {
          lastChordIdxRef.current = chordIdx;
          setActiveChordIndex(chordIdx);
        }
      }
    })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unsubscribe = fn;
        }
      })
      .catch((err) => {
        if (!disposed) {
          showToast(
            "error",
            `Telemetry stream failed: ${formatErrorMessage(err)}`,
          );
        }
      });

    return () => {
      disposed = true;
      unsubscribe?.();
    };
  }, [showToast]);

  // Load & separate an audio file from path (file dialog or drag-and-drop)
  const handleLoadAudioPath = useCallback(
    async (filePath: string) => {
      if (pipelineBusyRef.current) {
        return;
      }

      if (inTauri && modelStatus && !modelStatus.cached) {
        setModelModalOpen(true);
        showToast(
          "info",
          "Download the local HTDemucs weights first to separate audio files.",
        );
        return;
      }

      pipelineBusyRef.current = true;
      const fileName = filePath.split(/[\\/]/).pop() || filePath;
      setPipelineJob({
        fileName,
        progress: {
          stage: "decoding",
          percent: 2,
          completedChunks: 0,
          totalChunks: 0,
          message: "Preparing local separation pipeline...",
        },
      });

      try {
        const loaded = await loadAndSeparateFile(filePath, (ev) => {
          setPipelineJob({ fileName, progress: ev });
        });

        telemetryRef.current = {
          ...createEmptyTelemetry(),
          trackId: loaded.id,
        };
        lastPlayingRef.current = false;
        lastChordIdxRef.current = findActiveChordIndex(loaded.chords, 0);

        setTrack(loaded);
        setIsPlayingState(false);
        setSeekVersion((v) => v + 1);
        setActiveChordIndex(lastChordIdxRef.current);
        setStemStates(createDefaultStems());
        setMasterGainState(1.0);
        setSpeedState(1.0);
        setPitchSemitonesState(0);
        setTransposeDrumsState(false);
        setVocalFormantPreserveState(true);
        setLoopRegionState({ enabled: false, startFrame: 0, endFrame: 0 });
        setMetronomeEnabledState(false);
        setMetronomeGainState(0.5);
        pipelineBusyRef.current = false;
        setPipelineJob(null);

        showToast(
          "success",
          `Loaded "${loaded.title}" — 4 stems & ${loaded.chords.length} chords ready.`,
        );
      } catch (err) {
        pipelineBusyRef.current = false;
        setPipelineJob(null);
        const msg = formatErrorMessage(err);
        if (msg.toLowerCase().includes("cancel")) {
          showToast("info", "Separation cancelled.");
        } else {
          showToast("error", `Could not separate track: ${msg}`);
        }
      }
    },
    [inTauri, modelStatus, showToast],
  );

  const handleLoadAudioPathRef = useRef(handleLoadAudioPath);
  handleLoadAudioPathRef.current = handleLoadAudioPath;

  // Subscribe once to native Tauri drag-drop (or browser drag-drop fallback)
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | null = null;

    void subscribeFileDrop({
      onHover: (hovering) => {
        if (!disposed) {
          setDragHover(hovering);
        }
      },
      onDrop: (path) => {
        if (!disposed) {
          void handleLoadAudioPathRef.current(path);
        }
      },
    })
      .then((fn) => {
        if (disposed) {
          fn();
        } else {
          unlisten = fn;
        }
      })
      .catch((err) => {
        if (!disposed) {
          showToast(
            "error",
            `Drag-and-drop listener error: ${formatErrorMessage(err)}`,
          );
        }
      });

    return () => {
      disposed = true;
      unlisten?.();
    };
  }, [showToast]);

  const handleOpenFilePicker = useCallback(async () => {
    try {
      const selected = await openAudioFileDialog();
      if (selected) {
        await handleLoadAudioPath(selected);
      }
    } catch (err) {
      showToast(
        "error",
        `Failed to open file picker: ${formatErrorMessage(err)}`,
      );
    }
  }, [handleLoadAudioPath, showToast]);

  const handleCancelPipeline = useCallback(() => {
    void cancelActiveJob().catch(() => {});
  }, []);

  // Model download flow
  const handleStartModelDownload = useCallback(async () => {
    if (modelDownloading) {
      return;
    }
    setModelDownloading(true);
    setModelDownloadError(null);
    setModelDownloadProgress({
      downloadedBytes: 0,
      totalBytes: modelStatus?.expectedBytes ?? 165_612_636,
      percent: 0,
    });

    try {
      const updatedStatus = await downloadModel((ev) => {
        setModelDownloadProgress(ev);
      });
      setModelStatus(updatedStatus);
      setModelDownloading(false);
      showToast("success", "HTDemucs weights verified locally.");
      setModelModalOpen(false);
    } catch (err) {
      setModelDownloading(false);
      const msg = formatErrorMessage(err);
      setModelDownloadError(msg);
      if (msg.toLowerCase().includes("cancel")) {
        showToast("info", "Model download cancelled.");
      }
    }
  }, [modelDownloading, modelStatus?.expectedBytes, showToast]);

  const handleCancelModelDownload = useCallback(() => {
    void cancelActiveJob().catch(() => {});
  }, []);

  // Transport & DSP command handlers
  const handleTogglePlay = useCallback(() => {
    if (!trackRef.current) {
      return;
    }
    const next = !lastPlayingRef.current;
    lastPlayingRef.current = next;
    telemetryRef.current.isPlaying = next;
    setIsPlayingState(next);
    void setPlaying(next).catch((err) => {
      showToast("error", `Playback error: ${formatErrorMessage(err)}`);
    });
  }, [showToast]);

  const handleSeekFrame = useCallback(
    (frame: number) => {
      const current = trackRef.current;
      if (!current) {
        return;
      }
      const clamped = Math.max(0, Math.min(current.frames, Math.round(frame)));
      telemetryRef.current.playheadFrame = clamped;
      setSeekVersion((v) => v + 1);

      const sec = clamped / Math.max(1, current.sampleRate);
      const chordIdx = findActiveChordIndex(current.chords, sec);
      if (chordIdx !== lastChordIdxRef.current) {
        lastChordIdxRef.current = chordIdx;
        setActiveChordIndex(chordIdx);
      }

      void seekFrame(clamped).catch((err) => {
        showToast("error", `Seek failed: ${formatErrorMessage(err)}`);
      });
    },
    [showToast],
  );

  const handleSeekSec = useCallback(
    (sec: number) => {
      const current = trackRef.current;
      if (!current) {
        return;
      }
      handleSeekFrame(sec * current.sampleRate);
    },
    [handleSeekFrame],
  );

  const handleRestart = useCallback(() => {
    if (!trackRef.current) {
      return;
    }
    const targetFrame =
      loopRegion.enabled && loopRegion.endFrame > loopRegion.startFrame
        ? loopRegion.startFrame
        : 0;
    handleSeekFrame(targetFrame);
  }, [handleSeekFrame, loopRegion]);

  const handleStemChange = useCallback(
    (stem: StemKind, next: StemChannelState) => {
      setStemStates((prev) => ({ ...prev, [stem]: next }));
      void setStemState(stem, next.gain, next.mute, next.solo).catch((err) => {
        showToast("error", `Mixer error: ${formatErrorMessage(err)}`);
      });
    },
    [showToast],
  );

  const handleMasterGainChange = useCallback(
    (gain: number) => {
      setMasterGainState(gain);
      void setMasterGain(gain).catch((err) => {
        showToast("error", `Master gain error: ${formatErrorMessage(err)}`);
      });
    },
    [showToast],
  );

  const handleResetMix = useCallback(() => {
    setStemStates(createDefaultStems());
    setMasterGainState(1.0);
    for (const kind of STEM_ORDER) {
      void setStemState(kind, 1.0, false, false).catch(() => {});
    }
    void setMasterGain(1.0).catch(() => {});
  }, []);

  const handleSpeedChange = useCallback(
    (nextSpeed: number) => {
      const clamped = Math.max(
        0.5,
        Math.min(1.5, Number(nextSpeed.toFixed(2))),
      );
      setSpeedState(clamped);
      void setSpeed(clamped).catch((err) => {
        showToast("error", `Speed change failed: ${formatErrorMessage(err)}`);
      });
    },
    [showToast],
  );

  const handlePitchChange = useCallback(
    (semitones: number) => {
      const clamped = Math.max(-6, Math.min(6, Math.round(semitones)));
      setPitchSemitonesState(clamped);
      void setPitchSemitones(clamped).catch((err) => {
        showToast("error", `Pitch shift failed: ${formatErrorMessage(err)}`);
      });
    },
    [showToast],
  );

  const handleToggleDrumsLock = useCallback(() => {
    const next = !transposeDrums;
    setTransposeDrumsState(next);
    void setTransposeDrums(next).catch((err) => {
      showToast("error", `Drums lock failed: ${formatErrorMessage(err)}`);
    });
  }, [showToast, transposeDrums]);

  const handleToggleVocalFormant = useCallback(() => {
    const next = !vocalFormantPreserve;
    setVocalFormantPreserveState(next);
    void setVocalFormantPreserve(next).catch((err) => {
      showToast(
        "error",
        `Vocal formant toggle failed: ${formatErrorMessage(err)}`,
      );
    });
  }, [showToast, vocalFormantPreserve]);

  const applyLoop = useCallback(
    (next: LoopRegionState) => {
      setLoopRegionState(next);
      void setLoopRegion(next.enabled, next.startFrame, next.endFrame).catch(
        (err) => {
          showToast("error", `Loop update failed: ${formatErrorMessage(err)}`);
        },
      );
    },
    [showToast],
  );

  const handleToggleLoop = useCallback(() => {
    const current = trackRef.current;
    if (!current) {
      return;
    }
    if (loopRegion.enabled) {
      applyLoop({ ...loopRegion, enabled: false });
      return;
    }

    if (loopRegion.endFrame > loopRegion.startFrame) {
      applyLoop({ ...loopRegion, enabled: true });
      return;
    }

    const startFrame = Math.min(
      Math.max(0, telemetryRef.current.playheadFrame),
      Math.max(0, current.frames - Math.round(current.sampleRate * 2)),
    );
    const defaultLen = Math.round(current.sampleRate * 8);
    const endFrame = Math.min(current.frames, startFrame + defaultLen);
    applyLoop({ enabled: true, startFrame, endFrame });
  }, [applyLoop, loopRegion]);

  const handleSetLoopA = useCallback(() => {
    const current = trackRef.current;
    if (!current) {
      return;
    }
    const minSpan = Math.max(1, Math.round(current.sampleRate * 0.5));
    const startFrame = Math.max(
      0,
      Math.min(current.frames - minSpan, telemetryRef.current.playheadFrame),
    );
    const endFrame =
      loopRegion.endFrame > startFrame + minSpan
        ? loopRegion.endFrame
        : Math.min(
            current.frames,
            startFrame + Math.round(current.sampleRate * 4),
          );
    applyLoop({ enabled: loopRegion.enabled, startFrame, endFrame });
  }, [applyLoop, loopRegion]);

  const handleSetLoopB = useCallback(() => {
    const current = trackRef.current;
    if (!current) {
      return;
    }
    const minSpan = Math.max(1, Math.round(current.sampleRate * 0.5));
    const endFrame = Math.max(
      minSpan,
      Math.min(current.frames, telemetryRef.current.playheadFrame),
    );
    const startFrame =
      loopRegion.startFrame < endFrame - minSpan
        ? loopRegion.startFrame
        : Math.max(0, endFrame - Math.round(current.sampleRate * 4));
    applyLoop({ enabled: true, startFrame, endFrame });
  }, [applyLoop, loopRegion]);

  const handleToggleMetronome = useCallback(() => {
    const next = !metronomeEnabled;
    setMetronomeEnabledState(next);
    void setMetronome(next, metronomeGain).catch((err) => {
      showToast("error", `Metronome error: ${formatErrorMessage(err)}`);
    });
  }, [metronomeEnabled, metronomeGain, showToast]);

  const handleMetronomeGainChange = useCallback(
    (gain: number) => {
      setMetronomeGainState(gain);
      void setMetronome(metronomeEnabled, gain).catch((err) => {
        showToast("error", `Metronome gain error: ${formatErrorMessage(err)}`);
      });
    },
    [metronomeEnabled, showToast],
  );

  const handleSaveChord = useCallback(
    async (
      index: number,
      root: PitchClass | null,
      quality: ChordQuality,
      bass: PitchClass | null,
    ) => {
      try {
        const updatedChords = await applyChordOverride(
          index,
          root,
          quality,
          bass,
        );
        setTrack((prev) => (prev ? { ...prev, chords: updatedChords } : prev));
        showToast("success", "Chord updated.");
      } catch (err) {
        showToast("error", `Could not update chord: ${formatErrorMessage(err)}`);
      }
    },
    [showToast],
  );

  const handleRevertChord = useCallback(
    async (index: number) => {
      try {
        const updatedChords = await revertChordOverride(index);
        setTrack((prev) => (prev ? { ...prev, chords: updatedChords } : prev));
        showToast("info", "Chord reverted to auto detection.");
      } catch (err) {
        showToast("error", `Could not revert chord: ${formatErrorMessage(err)}`);
      }
    },
    [showToast],
  );

  const handleExportAudio = useCallback(
    async (options: {
      target: ExportTargetDto;
      format: ExportFormat;
      includeLoopOnly: boolean;
    }): Promise<boolean> => {
      const current = trackRef.current;
      if (!current) {
        return false;
      }
      const slug = current.title
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "");
      const defaultName = `${slug || "stemforge"}-${options.target}`;

      try {
        const outputPath = await saveExportFileDialog(
          defaultName,
          options.format,
        );
        if (!outputPath) {
          return false;
        }
        const savedPath = await exportAudio({
          outputPath,
          format: options.format,
          target: options.target,
          includeLoopOnly: options.includeLoopOnly,
        });
        const savedFile = savedPath.split(/[\\/]/).pop() || savedPath;
        showToast("success", `Exported "${savedFile}".`);
        return true;
      } catch (err) {
        showToast("error", `Export failed: ${formatErrorMessage(err)}`);
        return false;
      }
    },
    [showToast],
  );

  // Global keyboard shortcuts (disabled inside inputs & open <dialog>s)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) {
        return;
      }
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT" ||
          target.isContentEditable)
      ) {
        return;
      }
      if (document.querySelector("dialog[open]") !== null) {
        return;
      }
      if (!trackRef.current || pipelineBusyRef.current) {
        return;
      }

      if (e.code === "Space") {
        e.preventDefault();
        handleTogglePlay();
      } else if (e.key === "l" || e.key === "L") {
        e.preventDefault();
        handleToggleLoop();
      } else if (e.key === "m" || e.key === "M") {
        e.preventDefault();
        handleToggleMetronome();
      } else if (e.key === "[") {
        e.preventDefault();
        handleSetLoopA();
      } else if (e.key === "]") {
        e.preventDefault();
        handleSetLoopB();
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        const curSec =
          telemetryRef.current.playheadFrame /
          Math.max(1, trackRef.current.sampleRate);
        handleSeekSec(Math.max(0, curSec - 5));
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        const curSec =
          telemetryRef.current.playheadFrame /
          Math.max(1, trackRef.current.sampleRate);
        handleSeekSec(Math.min(trackRef.current.durationSecs, curSec + 5));
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    handleSeekSec,
    handleSetLoopA,
    handleSetLoopB,
    handleToggleLoop,
    handleToggleMetronome,
    handleTogglePlay,
  ]);

  const editingChord =
    track && editingChordIndex !== null
      ? (track.chords[editingChordIndex] ?? null)
      : null;

  return (
    <div className="relative flex h-dvh flex-col overflow-hidden bg-[var(--bg-app)] text-[var(--text-primary)] select-none">
      {/* Minimal Studio Header (48px) */}
      <header className="flex h-12 shrink-0 items-center justify-between gap-4 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4">
        {/* Left: Transparent Brand Mark + Active Track */}
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex shrink-0 items-center gap-2">
            <StemForgeLogo className="h-6 w-6" />
            <span className="text-sm font-bold tracking-tight text-[var(--text-primary)]">
              StemForge
            </span>
          </div>

          {track && (
            <>
              <div
                className="h-4 w-px bg-[var(--border-subtle)]"
                aria-hidden="true"
              />
              <div className="flex min-w-0 items-baseline gap-2">
                <span className="truncate text-[13px] font-medium text-[var(--text-primary)]">
                  {track.title}
                </span>
                <span className="font-mono-tabular hidden shrink-0 text-[11px] text-[var(--text-muted)] sm:inline">
                  {(track.sampleRate / 1000).toFixed(1)} kHz
                </span>
              </div>
            </>
          )}
        </div>

        {/* Right: Essential Actions Only */}
        <div className="flex shrink-0 items-center gap-1.5">
          {underrunCount > 0 && (
            <span
              title="Audio output buffer underruns detected"
              className="font-mono-tabular inline-flex items-center gap-1 rounded-md bg-[var(--warn-soft)] px-2 py-1 text-[11px] font-medium text-[var(--warn)]"
            >
              <AlertIcon className="h-3.5 w-3.5" />
              {underrunCount}
            </span>
          )}

          {modelStatus && !modelStatus.audioReady && (
            <span
              title="No active audio output device detected"
              className="inline-flex items-center gap-1 rounded-md bg-[var(--danger-soft)] px-2 py-1 text-[11px] font-medium text-[var(--danger)]"
            >
              <AlertIcon className="h-3.5 w-3.5" />
              No Audio
            </span>
          )}

          {/* Subtle Model Readiness Button */}
          <button
            type="button"
            aria-label={
              modelStatus?.cached
                ? "HTDemucs AI model ready"
                : "Setup local AI model"
            }
            onClick={() => setModelModalOpen(true)}
            className={`inline-flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs font-medium transition ${
              modelStatus?.cached
                ? "text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                : "bg-[var(--warn-soft)] text-[var(--warn)] hover:opacity-85"
            }`}
          >
            <span
              className="h-2 w-2 rounded-full"
              style={{
                backgroundColor: modelStatus?.cached
                  ? "var(--ok)"
                  : "var(--warn)",
              }}
              aria-hidden="true"
            />
            <span className="hidden sm:inline">
              {modelStatus?.cached ? "HTDemucs" : "Setup AI"}
            </span>
          </button>

          {/* Theme Toggle (Dark / Light following OS by default) */}
          <button
            type="button"
            onClick={handleToggleTheme}
            aria-label={
              theme === "dark"
                ? "Switch to light theme"
                : "Switch to dark theme"
            }
            title={
              theme === "dark"
                ? "Switch to light mode"
                : "Switch to dark mode"
            }
            className="flex h-8 w-8 items-center justify-center rounded-lg text-[var(--text-secondary)] transition hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
          >
            {theme === "dark" ? (
              <SunIcon className="h-4 w-4" />
            ) : (
              <MoonIcon className="h-4 w-4" />
            )}
          </button>

          {/* Open File */}
          <button
            type="button"
            disabled={pipelineJob !== null}
            onClick={() => void handleOpenFilePicker()}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-3 text-xs font-medium text-[var(--text-primary)] transition hover:border-[var(--border-strong)] disabled:opacity-40"
          >
            <OpenFileIcon className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
            Open
          </button>

          {/* Primary Export CTA */}
          <button
            type="button"
            disabled={!track || pipelineJob !== null}
            onClick={() => setExportModalOpen(true)}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 text-xs font-semibold text-[var(--accent-contrast)] transition hover:bg-[var(--accent-hover)] disabled:opacity-40"
          >
            <ExportIcon className="h-3.5 w-3.5" />
            Export
          </button>
        </div>
      </header>

      {/* Main Studio Surface */}
      <main className="relative flex min-h-0 flex-1 flex-col">
        {track ? (
          <>
            <ChordLane
              chords={track.chords}
              activeChordIndex={activeChordIndex}
              keyRoot={track.keyRoot}
              keyIsMinor={track.keyIsMinor}
              bpm={track.beatGrid.bpm}
              speed={speed}
              pitchSemitones={pitchSemitones}
              preferFlats={preferFlats}
              onTogglePreferFlats={() => setPreferFlats((p) => !p)}
              onEditChord={(idx) => setEditingChordIndex(idx)}
              onSeekToSec={handleSeekSec}
            />

            {/* Integrated Logic Pro / Moises Arrangement Grid: 1:1 Aligned Track Headers + Waveforms */}
            <div className="flex min-h-0 flex-1">
              <StemMixer
                telemetryRef={telemetryRef}
                isPlaying={isPlaying}
                stemStates={stemStates}
                disabled={pipelineJob !== null}
                onStemChange={handleStemChange}
                onResetMix={handleResetMix}
              />

              <WaveformCanvas
                track={track}
                telemetryRef={telemetryRef}
                isPlaying={isPlaying}
                seekVersion={seekVersion}
                theme={theme}
                stemStates={stemStates}
                loopRegion={loopRegion}
                onSeekFrame={handleSeekFrame}
                onLoopChange={applyLoop}
              />
            </div>
          </>
        ) : (
          /* Calm, Uncluttered Welcome / Drop Zone */
          <section
            aria-label="Audio file drop zone"
            className="flex flex-1 items-center justify-center p-6"
          >
            <div
              className={`flex w-full max-w-md flex-col items-center rounded-2xl border border-dashed px-8 py-12 text-center transition-colors ${
                dragHover
                  ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                  : "border-[var(--border-strong)] bg-[var(--bg-surface)]"
              }`}
            >
              <StemForgeLogo className="mb-5 h-14 w-14" />

              <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
                Drop an audio track to begin
              </h1>
              <p className="mt-1.5 max-w-xs text-[13px] leading-relaxed text-[var(--text-secondary)]">
                Separate Drums, Bass, Other, and Vocals with stem-aware slash
                chords — 100% locally.
              </p>

              <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
                <button
                  type="button"
                  onClick={() => void handleOpenFilePicker()}
                  className="inline-flex h-10 items-center gap-2 rounded-xl bg-[var(--accent)] px-5 text-sm font-semibold text-[var(--accent-contrast)] transition hover:bg-[var(--accent-hover)]"
                >
                  <OpenFileIcon className="h-4 w-4" />
                  Open Audio File
                </button>

                {modelStatus && !modelStatus.cached && (
                  <button
                    type="button"
                    onClick={() => setModelModalOpen(true)}
                    className="inline-flex h-10 items-center gap-2 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] px-4 text-sm font-medium text-[var(--text-primary)] transition hover:bg-[var(--bg-hover)]"
                  >
                    Setup AI Model
                  </button>
                )}
              </div>

              <p className="font-mono-tabular mt-6 text-[11px] text-[var(--text-muted)]">
                MP3 · WAV · FLAC · OGG · M4A · AAC · AIFF
              </p>
            </div>
          </section>
        )}

        {/* Crisp Drag-and-Drop Overlay (zero heavy backdrop blur) */}
        {dragHover && track && !pipelineJob && (
          <div className="pointer-events-none absolute inset-3 z-20 flex items-center justify-center rounded-2xl border-2 border-dashed border-[var(--accent)] bg-[var(--bg-surface)]/95">
            <div className="flex flex-col items-center text-center">
              <UploadDropIcon className="mb-2.5 h-8 w-8 text-[var(--accent)]" />
              <p className="text-base font-semibold text-[var(--text-primary)]">
                Drop audio file to separate
              </p>
              <p className="mt-1 text-xs text-[var(--text-muted)]">
                MP3, WAV, FLAC, OGG, M4A, AAC, AIFF
              </p>
            </div>
          </div>
        )}

        {/* Clean Separation Progress Overlay */}
        {pipelineJob && (
          <div
            role="status"
            aria-live="polite"
            className="absolute inset-0 z-30 flex items-center justify-center bg-[var(--bg-app)]/85 p-4"
          >
            <div className="w-full max-w-sm rounded-2xl border border-[var(--border-strong)] bg-[var(--bg-surface)] p-5 shadow-2xl">
              <div className="flex items-start justify-between gap-3">
                <div className="flex min-w-0 items-center gap-3">
                  <span
                    className="sf-spin h-4 w-4 shrink-0 rounded-full border-2 border-[var(--border-strong)] border-t-[var(--accent)]"
                    aria-hidden="true"
                  />
                  <div className="min-w-0">
                    <h2 className="text-sm font-semibold text-[var(--text-primary)]">
                      {formatStageLabel(pipelineJob.progress.stage)}
                    </h2>
                    <p className="mt-0.5 truncate text-xs text-[var(--text-muted)]">
                      {pipelineJob.fileName}
                    </p>
                  </div>
                </div>
                <span className="font-mono-tabular text-xs font-semibold text-[var(--accent)]">
                  {Math.round(pipelineJob.progress.percent)}%
                </span>
              </div>

              <div className="mt-4 h-1.5 w-full overflow-hidden rounded-full bg-[var(--bg-recessed)]">
                <div
                  className="h-full rounded-full bg-[var(--accent)] transition-[width] duration-200"
                  style={{
                    width: `${Math.min(100, Math.max(2, pipelineJob.progress.percent))}%`,
                  }}
                />
              </div>

              <div className="mt-2.5 flex items-center justify-between text-[11px] text-[var(--text-secondary)]">
                <span className="truncate pr-2">
                  {pipelineJob.progress.message}
                </span>
                {pipelineJob.progress.totalChunks > 0 && (
                  <span className="font-mono-tabular shrink-0 font-medium text-[var(--text-primary)]">
                    {pipelineJob.progress.completedChunks}/
                    {pipelineJob.progress.totalChunks}
                  </span>
                )}
              </div>

              <div className="mt-4 flex justify-end">
                <button
                  type="button"
                  onClick={handleCancelPipeline}
                  className="rounded-lg bg-[var(--danger-soft)] px-3 py-1.5 text-xs font-medium text-[var(--danger)] transition hover:opacity-85"
                >
                  Cancel
                </button>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Minimalist Studio Transport Dock */}
      <TransportBar
        hasTrack={track !== null}
        isPlaying={isPlaying}
        seekVersion={seekVersion}
        telemetryRef={telemetryRef}
        sampleRate={track?.sampleRate ?? 44_100}
        durationSecs={track?.durationSecs ?? 0}
        speed={speed}
        pitchSemitones={pitchSemitones}
        transposeDrums={transposeDrums}
        vocalFormantPreserve={vocalFormantPreserve}
        loopRegion={loopRegion}
        metronomeEnabled={metronomeEnabled}
        metronomeGain={metronomeGain}
        masterGain={masterGain}
        onTogglePlay={handleTogglePlay}
        onRestart={handleRestart}
        onSpeedChange={handleSpeedChange}
        onPitchChange={handlePitchChange}
        onToggleDrumsLock={handleToggleDrumsLock}
        onToggleVocalFormant={handleToggleVocalFormant}
        onToggleLoop={handleToggleLoop}
        onSetLoopA={handleSetLoopA}
        onSetLoopB={handleSetLoopB}
        onToggleMetronome={handleToggleMetronome}
        onMetronomeGainChange={handleMetronomeGainChange}
        onMasterGainChange={handleMasterGainChange}
      />

      {/* Native <dialog> Modals */}
      <ChordEditDialog
        open={editingChordIndex !== null && editingChord !== null}
        chordIndex={editingChordIndex}
        chord={editingChord}
        pitchSemitones={pitchSemitones}
        preferFlats={preferFlats}
        onClose={() => setEditingChordIndex(null)}
        onSave={handleSaveChord}
        onRevert={handleRevertChord}
      />

      <ExportDialog
        open={exportModalOpen && track !== null}
        trackTitle={track?.title ?? ""}
        loopRegion={loopRegion}
        sampleRate={track?.sampleRate ?? 44_100}
        onClose={() => setExportModalOpen(false)}
        onExport={handleExportAudio}
      />

      <ModelSetupModal
        open={modelModalOpen}
        modelStatus={modelStatus}
        downloading={modelDownloading}
        progress={modelDownloadProgress}
        error={modelDownloadError}
        onStartDownload={() => void handleStartModelDownload()}
        onCancelDownload={handleCancelModelDownload}
        onClose={() => {
          if (!modelDownloading) {
            setModelModalOpen(false);
          }
        }}
      />

      {/* Non-blocking Status Toast */}
      {toast && (
        <div
          key={toast.id}
          role="status"
          aria-live="polite"
          className="fixed right-4 bottom-16 z-40 flex max-w-sm items-center gap-2.5 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-surface)] px-3.5 py-2.5 text-xs font-medium text-[var(--text-primary)] shadow-lg"
        >
          <span
            className="h-2 w-2 shrink-0 rounded-full"
            style={{
              backgroundColor:
                toast.kind === "error"
                  ? "var(--danger)"
                  : toast.kind === "success"
                    ? "var(--ok)"
                    : "var(--accent)",
            }}
            aria-hidden="true"
          />
          <span className="flex-1">{toast.text}</span>
          <button
            type="button"
            onClick={() => setToast(null)}
            aria-label="Dismiss notification"
            className="rounded p-0.5 text-[var(--text-muted)] transition hover:text-[var(--text-primary)]"
          >
            <CloseIcon className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
