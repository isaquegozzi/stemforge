import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  AudioLines,
  CheckCircle2,
  Cpu,
  Download,
  FileAudio,
  FolderOpen,
  Loader2,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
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
import { ModelSetupModal } from "./components/ModelSetupModal";
import { StemMixer } from "./components/StemMixer";
import { TransportBar } from "./components/TransportBar";
import { WaveformCanvas } from "./components/WaveformCanvas";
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
      return "Separating 4 Stems (HTDemucs)";
    case "analyzingChords":
      return "Detecting Beat Grid & Slash Chords";
    case "preparingPlayback":
      return "Preparing Lock-Free Playback Buffers";
    case "done":
      return "Track Ready";
    default:
      return stage || "Processing Track";
  }
}

export function App() {
  const inTauri = isTauriRuntime();

  // High-frequency 60 Hz telemetry lives strictly in a ref (zero 60 Hz React re-renders)
  const telemetryRef = useRef<AudioTelemetryPacket>(createEmptyTelemetry());
  const trackRef = useRef<TrackLoadedDto | null>(null);

  // Change-detection refs so React only re-renders on meaningful state transitions
  const lastPlayingRef = useRef(false);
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

  // Low-frequency synced display states (timecode is rendered via direct DOM ref in TransportBar)
  const [isPlaying, setIsPlayingState] = useState(false);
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
      }, 4500);
    },
    [],
  );

  // Clean up toast timer on unmount
  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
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
      // Ignore stale track packets right after a new track loads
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
          showToast("info", "Separation job cancelled.");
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
      showToast("error", `Failed to open file picker: ${formatErrorMessage(err)}`);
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
      showToast("success", "HTDemucs ONNX weights verified and ready locally.");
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
    const defaults = createDefaultStems();
    setStemStates(defaults);
    setMasterGainState(1.0);
    for (const kind of STEM_ORDER) {
      void setStemState(kind, 1.0, false, false).catch(() => {});
    }
    void setMasterGain(1.0).catch(() => {});
  }, []);

  const handleSpeedChange = useCallback(
    (nextSpeed: number) => {
      const clamped = Math.max(0.5, Math.min(1.5, Number(nextSpeed.toFixed(2))));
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

    // Create a convenient default 8-second loop starting at playhead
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
        : Math.min(current.frames, startFrame + Math.round(current.sampleRate * 4));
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

  // Chord edit / revert handlers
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
        showToast("success", "Chord override applied.");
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
        showToast("info", "Chord reverted to automatic detection.");
      } catch (err) {
        showToast("error", `Could not revert chord: ${formatErrorMessage(err)}`);
      }
    },
    [showToast],
  );

  // Audio export flow (returns true only when an export actually succeeded)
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
        showToast("success", `Exported "${savedFile}" successfully.`);
        return true;
      } catch (err) {
        showToast("error", `Export failed: ${formatErrorMessage(err)}`);
        return false;
      }
    },
    [showToast],
  );

  // Global workstation keyboard shortcuts (strictly disabled inside inputs & open <dialog>s)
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
    <div className="relative flex h-dvh flex-col overflow-hidden bg-[#0c0f18] text-slate-100 select-none">
      {/* Studio Top Bar */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-4 border-b border-slate-800/80 bg-[#111624] px-4">
        {/* Brand & Track Identity */}
        <div className="flex min-w-0 items-center gap-3">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-cyan-400/25 to-emerald-400/20 border border-cyan-400/40 text-cyan-300">
              <AudioLines className="h-4.5 w-4.5" aria-hidden="true" />
            </div>
            <div className="leading-tight">
              <span className="block text-sm font-bold tracking-tight text-white">
                StemForge
              </span>
              <span className="block text-[10px] font-medium tracking-wider text-slate-400 uppercase">
                Local AI Workstation
              </span>
            </div>
          </div>

          <div className="h-6 w-px bg-slate-800" aria-hidden="true" />

          {track ? (
            <div className="flex min-w-0 items-center gap-2">
              <FileAudio
                className="h-4 w-4 shrink-0 text-cyan-400"
                aria-hidden="true"
              />
              <span className="truncate text-sm font-semibold text-slate-100">
                {track.title}
              </span>
              <span className="font-mono-tabular hidden rounded border border-slate-800 bg-[#090c14] px-1.5 py-0.5 text-[10px] text-slate-400 sm:inline-block">
                {(track.sampleRate / 1000).toFixed(1)} kHz
              </span>
            </div>
          ) : (
            <span className="text-xs text-slate-400">
              Drop or open an audio file to separate 4 stems &amp; detect chords
            </span>
          )}

          {!inTauri && (
            <span className="hidden items-center gap-1 rounded-full border border-violet-500/35 bg-violet-500/10 px-2 py-0.5 text-[10px] font-semibold text-violet-300 md:inline-flex">
              <Sparkles className="h-3 w-3" aria-hidden="true" />
              Browser Preview
            </span>
          )}
        </div>

        {/* Action Cluster */}
        <div className="flex shrink-0 items-center gap-2">
          {underrunCount > 0 && (
            <span
              title="Audio output buffer underruns detected"
              className="font-mono-tabular inline-flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2 py-1 text-[11px] font-medium text-amber-300"
            >
              <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
              {underrunCount} xrun
            </span>
          )}

          {modelStatus && !modelStatus.audioReady && (
            <span
              title="No active audio output device detected"
              className="inline-flex items-center gap-1 rounded-lg border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-[11px] font-medium text-rose-300"
            >
              <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
              Audio Offline
            </span>
          )}

          {/* Model Readiness Badge */}
          <button
            type="button"
            aria-label={
              modelStatus?.cached
                ? "HTDemucs AI model ready"
                : "Setup local AI model"
            }
            onClick={() => setModelModalOpen(true)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition ${
              modelStatus?.cached
                ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300 hover:border-emerald-400/60"
                : "border-amber-500/45 bg-amber-500/15 text-amber-200 hover:border-amber-400"
            }`}
          >
            {modelStatus?.cached ? (
              <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
            ) : (
              <Cpu className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span className="hidden sm:inline">
              {modelStatus?.cached ? "HTDemucs Ready" : "Setup AI Model"}
            </span>
          </button>

          {/* Open Audio File */}
          <button
            type="button"
            disabled={pipelineJob !== null}
            onClick={() => void handleOpenFilePicker()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-semibold text-slate-100 transition hover:border-cyan-400/60 hover:text-cyan-200 disabled:opacity-40"
          >
            <FolderOpen className="h-3.5 w-3.5" aria-hidden="true" />
            Open Audio
          </button>

          {/* Export */}
          <button
            type="button"
            disabled={!track || pipelineJob !== null}
            onClick={() => setExportModalOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            Export
          </button>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="relative flex min-h-0 flex-1 flex-col gap-3 p-3">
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

            <div className="flex min-h-0 flex-1 gap-3">
              <WaveformCanvas
                track={track}
                telemetryRef={telemetryRef}
                stemStates={stemStates}
                loopRegion={loopRegion}
                onSeekFrame={handleSeekFrame}
                onLoopChange={applyLoop}
              />

              <StemMixer
                telemetryRef={telemetryRef}
                stemStates={stemStates}
                masterGain={masterGain}
                disabled={pipelineJob !== null}
                onStemChange={handleStemChange}
                onMasterGainChange={handleMasterGainChange}
                onResetMix={handleResetMix}
              />
            </div>
          </>
        ) : (
          /* Empty State Studio Drop Zone */
          <section
            aria-label="Audio file drop zone"
            className="flex flex-1 items-center justify-center p-6"
          >
            <div
              className={`flex w-full max-w-xl flex-col items-center rounded-2xl border-2 border-dashed px-8 py-12 text-center transition ${
                dragHover
                  ? "border-cyan-400 bg-cyan-500/10 shadow-[0_0_40px_rgba(34,211,238,0.18)]"
                  : "border-slate-700/80 bg-[#131826]/80"
              }`}
            >
              <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300">
                <Upload className="h-7 w-7" aria-hidden="true" />
              </div>

              <h1 className="text-xl font-bold tracking-tight text-white">
                Drop an Audio Track to Separate Stems
              </h1>
              <p className="mt-2 max-w-md text-sm leading-relaxed text-slate-400">
                Split into <strong className="text-amber-400">Drums</strong>,{" "}
                <strong className="text-violet-400">Bass</strong>,{" "}
                <strong className="text-cyan-400">Other</strong>, and{" "}
                <strong className="text-emerald-400">Vocals</strong> with
                stem-aware slash-chord detection — 100% locally on your machine.
              </p>

              <div className="mt-6 flex flex-wrap items-center justify-center gap-3">
                <button
                  type="button"
                  onClick={() => void handleOpenFilePicker()}
                  className="inline-flex items-center gap-2 rounded-xl bg-cyan-400 px-5 py-2.5 text-sm font-bold text-slate-950 shadow-[0_0_24px_rgba(34,211,238,0.28)] transition hover:bg-cyan-300"
                >
                  <FolderOpen className="h-4 w-4" aria-hidden="true" />
                  Open Audio File
                </button>

                {modelStatus && !modelStatus.cached && (
                  <button
                    type="button"
                    onClick={() => setModelModalOpen(true)}
                    className="inline-flex items-center gap-2 rounded-xl border border-amber-500/45 bg-amber-500/15 px-4 py-2.5 text-sm font-semibold text-amber-200 transition hover:bg-amber-500/25"
                  >
                    <Download className="h-4 w-4" aria-hidden="true" />
                    Download AI Model
                  </button>
                )}
              </div>

              <p className="font-mono-tabular mt-6 text-[11px] text-slate-500">
                Supports MP3 · WAV · FLAC · OGG · M4A · AAC · AIFF
              </p>
            </div>
          </section>
        )}

        {/* Drag-and-Drop Overlay when a track is already loaded */}
        {dragHover && track && !pipelineJob && (
          <div className="pointer-events-none absolute inset-3 z-20 flex items-center justify-center rounded-2xl border-2 border-dashed border-cyan-400 bg-[#090c14]/88 backdrop-blur-sm">
            <div className="flex flex-col items-center text-center">
              <Upload
                className="mb-3 h-10 w-10 text-cyan-300"
                aria-hidden="true"
              />
              <p className="text-lg font-bold text-white">
                Drop audio file to separate new track
              </p>
              <p className="mt-1 text-xs text-slate-400">
                MP3, WAV, FLAC, OGG, or M4A
              </p>
            </div>
          </div>
        )}

        {/* Active Separation Progress Overlay */}
        {pipelineJob && (
          <div
            role="status"
            aria-live="polite"
            className="absolute inset-0 z-30 flex items-center justify-center bg-[#060910]/80 backdrop-blur-sm p-4"
          >
            <div className="w-full max-w-md rounded-2xl border border-slate-700/90 bg-[#131826] p-6 shadow-2xl">
              <div className="flex items-start gap-3">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-cyan-500/15 text-cyan-300">
                  <Loader2
                    className="h-5 w-5 animate-spin"
                    aria-hidden="true"
                  />
                </div>
                <div className="min-w-0 flex-1">
                  <h2 className="text-sm font-bold text-white">
                    {formatStageLabel(pipelineJob.progress.stage)}
                  </h2>
                  <p className="mt-0.5 truncate text-xs text-slate-400">
                    {pipelineJob.fileName}
                  </p>
                </div>
                <span className="font-mono-tabular text-sm font-bold text-cyan-300">
                  {Math.round(pipelineJob.progress.percent)}%
                </span>
              </div>

              <div className="mt-4 h-2.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-amber-400 via-cyan-400 to-emerald-400 transition-[width] duration-200"
                  style={{
                    width: `${Math.min(100, Math.max(2, pipelineJob.progress.percent))}%`,
                  }}
                />
              </div>

              <div className="mt-2.5 flex items-center justify-between text-xs text-slate-400">
                <span className="truncate pr-2">
                  {pipelineJob.progress.message}
                </span>
                {pipelineJob.progress.totalChunks > 0 && (
                  <span className="font-mono-tabular shrink-0 font-semibold text-slate-200">
                    {pipelineJob.progress.completedChunks} /{" "}
                    {pipelineJob.progress.totalChunks} chunks
                  </span>
                )}
              </div>

              <div className="mt-5 flex justify-end">
                <button
                  type="button"
                  onClick={handleCancelPipeline}
                  className="rounded-lg border border-rose-500/45 bg-rose-500/15 px-3.5 py-1.5 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25"
                >
                  Cancel Separation
                </button>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Studio Transport & Practice DSP Footer */}
      <TransportBar
        hasTrack={track !== null}
        isPlaying={isPlaying}
        telemetryRef={telemetryRef}
        sampleRate={track?.sampleRate ?? 44_100}
        durationSecs={track?.durationSecs ?? 0}
        bpm={track?.beatGrid.bpm ?? 120}
        keyRoot={track?.keyRoot ?? "C"}
        keyIsMinor={track?.keyIsMinor ?? false}
        preferFlats={preferFlats}
        speed={speed}
        pitchSemitones={pitchSemitones}
        transposeDrums={transposeDrums}
        vocalFormantPreserve={vocalFormantPreserve}
        loopRegion={loopRegion}
        metronomeEnabled={metronomeEnabled}
        metronomeGain={metronomeGain}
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
          className={`fixed right-4 bottom-20 z-40 flex max-w-md items-center gap-2.5 rounded-xl border px-3.5 py-2.5 text-xs font-medium shadow-2xl ${
            toast.kind === "error"
              ? "border-rose-500/50 bg-[#25121a] text-rose-100"
              : toast.kind === "success"
                ? "border-emerald-500/50 bg-[#0e221c] text-emerald-100"
                : "border-cyan-500/45 bg-[#101c2c] text-cyan-100"
          }`}
        >
          <span className="flex-1">{toast.text}</span>
          <button
            type="button"
            onClick={() => setToast(null)}
            aria-label="Dismiss notification"
            className="rounded p-0.5 text-current/70 hover:text-current"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}
    </div>
  );
}

export default App;
