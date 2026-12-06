<p align="center">
  <img src="apps/stemforge-desktop/public/logo.svg" alt="StemForge Logo" width="64" height="64" />
</p>

# StemForge

**100% local, open-source, cross-platform AI stem separation, lock-free real-time mixer, pitch/tempo practice workstation, and stem-aware chord & inversion detector.**

[![CI](https://github.com/isaquegozzi/stemforge/actions/workflows/ci.yml/badge.svg)](https://github.com/isaquegozzi/stemforge/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-F25F3A.svg)](LICENSE)
[![Rust 2024](https://img.shields.io/badge/Rust-2024%20Edition-orange.svg)](Cargo.toml)
[![Tauri 2](https://img.shields.io/badge/Desktop-Tauri%202%20%2B%20React%2019-18B888.svg)](apps/stemforge-desktop)

> The free, offline, zero-friction alternative to **Moises.ai + Chordify** — built in Rust with **zero Python**, **zero `ffmpeg`**, **zero cloud uploads**, and **zero monthly subscriptions**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/stemforge-desktop-light.png" />
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/stemforge-desktop.png" />
    <img src="docs/assets/stemforge-desktop.png" alt="StemForge Desktop Workstation — 4-stem aligned track headers & waveforms, stem-aware slash-chord timeline, live stereo peak meters, A–B loop, and pitch/tempo practice dock in Dark and Light themes" width="100%" />
  </picture>
</p>

<details>
  <summary>View both Dark &amp; Light Studio Themes</summary>
  <br />
  <img src="docs/assets/stemforge-desktop.png" alt="StemForge Dark Mode" width="100%" />
  <br /><br />
  <img src="docs/assets/stemforge-desktop-light.png" alt="StemForge Light Mode" width="100%" />
</details>

---

## Why StemForge?

Most musicians who want to practice a song with isolated drums/bass/vocals, slowed tempo, transposed key, and chord charts are stuck choosing between expensive cloud subscriptions (Moises.ai, Chordify) or fragile Python + PyTorch + `ffmpeg` CLI scripts.

**StemForge** packages the entire pipeline into a single native desktop workstation:

| Capability | **StemForge (v0.1)** | Moises.ai / Chordify | Python Demucs CLI |
|---|---|---|---|
| **Price & Privacy** | **Free, open-source, 100% offline** | Paid subscription, cloud uploads | Free, local |
| **Runtime Dependencies** | **None** (native Rust decode + embedded ONNX) | Browser / cloud | Python, PyTorch, `ffmpeg`, CUDA |
| **4-Stem AI Separation** | Embedded HTDemucs ONNX (auto 1st-run SHA-256 download) | Cloud | Local |
| **Real-Time 4-Stem Mixer** | Lock-free `cpal` audio thread (mute, solo, per-stem gain) | Yes (browser) | No (offline files only) |
| **Pitch & Tempo Shift** | `-6..+6 st` & `50%..150%`, **Drums-Lock** + **Vocal Formants** | Paid tier | Separate tool |
| **Chord & Slash-Bass Detection** | **Stem-Aware** (`drums` + `other` + `bass` F0 → `C/E`, `G/B`) | Full-mix chord guess | No |
| **Live Transposition & Manual Edits** | Instant zero-reanalysis transposition + non-destructive overrides | Limited | No |
| **Offline Export** | Full mix or isolated stems (`WAV 32f / 24-bit`, `FLAC 16-bit`, A–B loop) | Paid tier | Manual |

---

## Technical Highlights

### 1. Stem-Aware Chord, Inversion & Beat Detection (`stemforge-chords`)
Traditional chord detectors analyze the dirty full mix, where snare/hi-hat transients smear chroma bins, vocal vibrato injects spurious pitches, and low-end mud masks chord inversions (`C/E` collapses into `C`).

Because StemForge already separates the track into 4 stems, it routes each analyzer to the cleanest possible source:
- **`drums` stem → Beat Grid & BPM:** Rate-aware spectral-flux onset envelope + weighted autocorrelation with harmonic-octave disambiguation (`< 0.5 BPM` error and `< 25 ms` median beat timing error verified across `70–190 BPM` and `8–48 kHz`) + downbeat alignment (falls back gracefully to `drums + bass + other` on drumless acoustic tracks).
- **`other` stem → Clean Harmonic Chromagram:** Tuning-compensated (`A4 ± 50 cents`) magnitude-domain pitch-class profiles beat-synchronous median-pooled across bars.
- **`bass` stem → Dedicated Bass Fundamental (`F0`):** Zero-phase band-limited (`32–280 Hz`) YIN pitch tracker resolving true slash/inverted chords (**`C/E`**, **`G/B`**, **`Am/G`**, **`D/F#`**).
- **Viterbi HMM + Musician Overrides:** 121-state Viterbi decoder with Krumhansl-Schmuckler key priors and Shannon-entropy `NoChord` gating, paired with instant zero-reanalysis transposition (`-6..+6 st`, `#`/`♭` toggle) and click-to-edit non-destructive manual overrides.

### 2. Mechanically Proven Zero-Allocation Real-Time Audio (`stemforge-dsp` + `stemforge-stretch`)
Audio dropouts ruin practice sessions. The `cpal` real-time audio callback thread **never** allocates or frees heap memory, acquires locks, touches disk/network, or panics:
- Wait-free SPSC queues (`rtrb`) carry commands in (`AudioCommand`) and return replaced heap objects (`RetiredResource::Track` / `RetiredResource::BeatGrid`) back to the UI thread for off-RT deallocation.
- 4 independent stereo **Signalsmith Stretch** instances (`crates/stemforge-stretch`, MIT vendored C++14 compiled via `cc` with zero `libclang`) keep **Drums locked at `0 st`** while transposing harmonic stems with **vocal formant preservation** and latency-compensated metronome/playhead alignment (`< 15 ms`).
- **Proven in CI on every commit:** `crates/stemforge-dsp/tests/rt_no_alloc.rs` installs a custom Rust `#[global_allocator]` **and** a C++ `operator new`/`delete` audit hook (`audit-cpp-allocs`) proving `(0, 0, 0, 0, 0)` Rust & C++ allocations/deallocations across playback, pitch/speed sweeps, A–B loop wraps, metronome clicks, and 276 consecutive track swaps.

### 3. 4.4×–6.0× ONNX Memory Optimization (`stemforge-ai`)
Naive ONNX Runtime defaults spike RAM to **8.0 GiB** while loading `htdemucs_fp16weights.onnx` due to `ConstantFolding` expanding FP16 weights in memory. Disabling `ConstantFolding` while keeping `Level3` fusions brings peak RSS down to **1.82 GiB** (`Balanced`, **2.89 s / 7.8 s chunk** on CPU) or **1.33 GiB** (`LowRam`, automatically chosen on `<= 8 GiB` laptops) — and the ONNX session is dropped via RAII immediately after separation finishes.

---

## Architecture

```mermaid
flowchart LR
    subgraph UI["Tauri 2 Desktop UI (React 19 + Tailwind v4 + 60fps Canvas)"]
        Controls["Mixer Faders · Mute/Solo · Pitch/Speed<br/>A–B Loop · Metronome · Chord Editor"]
        Canvas["60fps HTML5 Canvas + Stereo Peak Meters<br/>(64-byte Binary Telemetry Channel)"]
    end

    subgraph Workers["Background Rust Workers (Off-RT)"]
        Decode["Decode & Resample<br/>(symphonia + rubato)"]
        AI["ONNX HTDemucs 4-Stems<br/>(ort CPU EP + RAII Session Drop)"]
        Chords["Stem-Aware Analyzer<br/>(drums BPM · other chroma · bass YIN F0)"]
        Export["Offline Exporter<br/>(WAV 32f/24-bit · FLAC 16-bit)"]
    end

    subgraph RT["Real-Time cpal Audio Thread (ZERO Alloc / Dealloc / Lock / I/O)"]
        Mixer["Lock-Free 4-Stem Mixer + 4× Stereo Signalsmith Stretch<br/>Click-Free A–B Loop + Latency-Compensated Metronome"]
    end

    Track[("Immutable Arc&lt;SeparatedTrack&gt;<br/>4× Planar f32 Stereo Stems @ device_sr")]

    Controls -->|"rtrb SPSC AudioCommand"| Mixer
    Mixer -->|"rtrb SPSC RetiredResource (off-RT Drop)"| Controls
    Mixer -->|"60 Hz 64-byte LE Binary Telemetry"| Canvas
    Decode --> AI --> Track
    Track --> Chords --> Canvas
    Track -. "Read-only Arc slice" .-> Mixer
    Track --> Export
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete frozen specification and crate boundary contracts.

---

## Benchmarks Snapshot

Measured on **AMD Ryzen 5 5600G (6C/12T, CPU only, no GPU)** using a deterministic 12.0 s 48 kHz 4-part stereo FLAC:

| Metric | Measured Result |
|---|---|
| **HTDemucs Separation (`Balanced` CPU)** | **2.89–2.90 s** per 7.8 s chunk (**RTF 0.484×**, ~90 s for a 3-min song), **1,823 MiB** peak RSS |
| **HTDemucs Separation (`LowRam` CPU)** | **4.19–4.22 s** per 7.8 s chunk (RTF 0.702×), **1,327 MiB** peak RSS (740 MiB steady) |
| **4-Stem RT Stretch + Pitch + Formants** | **679.7 µs avg** / 1,127.2 µs max per 512-frame block (**5.85% of 1 CPU core**, 0 heap allocs) |
| **Stem-Sum OLA Reconstruction** | **29.50 dB SNR** |
| **Beat Grid Accuracy (`70–190 BPM`)** | **`< 0.5 BPM`** error & `< 25 ms` median timing error across `8–48 kHz` |

Full methodology, CPU vs GPU trade-offs, and copy-paste reproduction commands are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Quick Start

### Option 1: Prebuilt Desktop Installers
Download the latest installer for **Linux (`.AppImage` / `.deb` / `.rpm`)**, **Windows (`.exe` / `.msi`)**, or **macOS Apple Silicon (`.dmg`)** from the [GitHub Releases](https://github.com/isaquegozzi/stemforge/releases) page.

On first launch, StemForge prompts to download and SHA-256 verify the open HTDemucs ONNX weights (`157.94 MiB`) into your OS cache directory and runs 100% offline thereafter.

### Option 2: Build & Run from Source

#### Prerequisites
- **Rust** stable (`>= 1.92`, Rust 2024 edition) + a native C++14 compiler (`gcc`/`clang`/MSVC)
- **Node.js** `>= 20` (LTS 22 recommended)
- **Linux only:** ALSA + WebKitGTK 4.1 development libraries:
  ```bash
  # Ubuntu / Debian
  sudo apt-get install -y libasound2-dev libwebkit2gtk-4.1-dev libayatana-appindicator3-dev librsvg2-dev patchelf libssl-dev libgtk-3-dev
  ```

#### Build, Test, and Launch
```bash
git clone https://github.com/isaquegozzi/stemforge.git
cd stemforge

# 1. Build frontend assets & run frontend unit tests
cd apps/stemforge-desktop
npm ci
npm run typecheck
npm test
npm run build
cd ../..

# 2. Run the full Rust workspace test suite (61 tests incl. Rust + C++ zero-alloc RT proofs)
cargo test --workspace --all-features

# 3. Launch the desktop app
cargo run --release -p stemforge-desktop
```

> **Linux Wayland / GPU note:** StemForge uses hardware-accelerated WebKitGTK DMA-BUF compositing by default for smooth 60–144 fps playback. On older GPUs or legacy WebKitGTK (< 2.46) experiencing blank windows, run with `STEMFORGE_DISABLE_DMABUF=1`.

---

## Workspace Crates

| Path | Responsibility |
|---|---|
| [`crates/stemforge-core`](crates/stemforge-core) | Domain types (`StereoBuffer`, `SeparatedTrack`, `ChordEvent`, `BeatGrid`), frozen boundary traits, deterministic synth fixtures |
| [`crates/stemforge-stretch`](crates/stemforge-stretch) | MIT vendored Signalsmith Stretch C++14 FFI (`cc` only, zero `libclang`, formant preservation, C++ alloc auditor) |
| [`crates/stemforge-dsp`](crates/stemforge-dsp) | `symphonia` decoder, `rubato` resampler, lock-free 4-stem RT mixer, `cpal` host, WAV/FLAC offline exporter |
| [`crates/stemforge-ai`](crates/stemforge-ai) | Model manifest, streaming 1st-run downloader + SHA-256 verification, `ort` HTDemucs separator + OLA stitcher |
| [`crates/stemforge-chords`](crates/stemforge-chords) | Stem-aware `drums` beat tracker, `other` chromagram, `bass` YIN F0, Viterbi HMM chord/inversion decoder, override sheet |
| [`apps/stemforge-desktop`](apps/stemforge-desktop) | Tauri 2 desktop shell, 60 Hz 64-byte binary telemetry stream, React 19 + Tailwind v4 + `<canvas>` UI |
| [`spikes/m0-pipeline`](spikes/m0-pipeline) | Reproducible CLI benchmark harness (`decode → resample → ONNX → stretch → WAV/FLAC`) |

---

## Licensing & Attribution

- **StemForge source code & vendored DSP headers:** Licensed under the [MIT License](LICENSE).
- **Signalsmith Stretch & Signalsmith Linear:** MIT License (vendored in [`crates/stemforge-stretch/vendor`](crates/stemforge-stretch/vendor)).
- **HTDemucs pretrained ONNX weights:** Never bundled or committed in this repository. Downloaded on demand at first launch with SHA-256 verification; Meta's Demucs code is MIT while the pretrained MUSDB18-HQ weights are governed by upstream research/non-commercial terms (transparently surfaced inside the first-run Model Setup dialog). The `ModelManifest` / `StemSeparator` boundary is designed to support alternative open-licensed weights without changing the rest of the application.
