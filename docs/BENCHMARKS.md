# StemForge — Reproducible Benchmarks

All measurements below were captured directly from this repository using deterministic synthetic signals — **no copyrighted or external audio files are required** to reproduce them.

---

## 1. Reference Hardware & Software

| Parameter | Value |
|---|---|
| **CPU** | AMD Ryzen 5 5600G (6 physical cores / 12 threads, AVX2) |
| **RAM** | 15 GiB DDR4 |
| **OS** | Linux x86_64 |
| **Toolchain** | `rustc 1.100.1` (`--release`), `ort =2.0.0-rc.15` (ONNX Runtime v1.31) |
| **Model** | `htdemucs_fp16weights.onnx` (`157.94 MiB`, `165,612,636` bytes, SHA-256 verified; `mix: f32[1, 2, 343980]` → `stems: f32[1, 4, 2, 343980]`) |
| **Test Signal** | Deterministic 12.0 s 48 kHz 4-part stereo FLAC (kick/snare drums + bass + chordal synth + vocal lead) → resampled to 44.1 kHz (2 overlapping 7.8 s HTDemucs chunks) |

---

## 2. End-to-End Pipeline Benchmarks (CPU Only)

| Stage | Crate / Implementation | Measured Result (12.0 s 48 kHz FLAC) | Notes |
|---|---|---|---|
| **Decode (zero `ffmpeg`)** | `symphonia 0.6.1` | **13.4 ms** | Sample-verified WAV & FLAC; MP3/AAC/OGG/ALAC enabled |
| **Resample (`48 → 44.1 kHz`)** | `rubato 5.1.0` (`Fft<f32>`) | **9.7 ms** | Pitch drift `< 2 cents` on both L/R channels |
| **1st-Run Model Download** | `ureq 3.6.0` + `sha2 0.11.3` | **11.37 s** (uncached) / **0.09 s** (cached) | Streaming download + SHA-256 verification + atomic rename |
| **HTDemucs Inference (`Balanced`)** | `ort` CPU EP, 6 threads, `opt=3`, `arena=true`, **`ConstantFolding` OFF** | **2.89–2.90 s / chunk** (**RTF 0.484×**) | Peak RSS **1,823 MiB** (~90 s for a 3-min song on CPU alone) |
| **HTDemucs Inference (`LowRam`)** | `ort` CPU EP, 6 threads, `opt=3`, `arena=false`, **`ConstantFolding` OFF** | **4.19–4.22 s / chunk** (RTF 0.702×) | Peak RSS **1,327 MiB** (740 MiB steady; auto-selected on `<= 8 GiB` RAM hosts) |
| **Quarter-Segment Linear OLA** | `stemforge-ai` (`overlap=85995`, `stride=257985`) | **29.50 dB** stem-sum reconstruction SNR | Identity OLA unit test `< 1e-6` max error across 1- & 3-chunk tracks |
| **4-Stem RT Stretch + Pitch + Formants** | `stemforge-stretch` (Signalsmith Stretch v1.3.2 MIT) | **679.7 µs avg / 1,127.2 µs max** per 512-frame block | **5.85% of 1 core** vs 11,610 µs audio budget; **0 Rust & 0 C++ heap allocs** |
| **Standalone CLI Binary Size** | Static ORT + static C++ stretcher | **39 MiB** (`--release`) | `ldd`: only `libc`, `libm`, `libgcc_s`, `libstdc++` |

---

## 3. Critical Memory Optimization: The ONNX `ConstantFolding` Finding

During Phase 0 profiling, loading `htdemucs_fp16weights.onnx` with default ONNX Runtime `GraphOptimizationLevel::Level3` spiked resident memory (`VmHWM`) to **8,003 MiB** inside `commit_from_file()` before inference even started — caused by ORT's `ConstantFolding` pass expanding FP16 weight tensors into FP32 constants in RAM.

Disabling only `ConstantFolding` (`optimization.disable_specified_optimizers = "ConstantFolding"`) while keeping all other `Level3` fusions active cut peak memory by **4.4×–6.0×** with zero accuracy loss:

| Profile | `ConstantFolding` | CPU Memory Arena | Time / 7.8 s Chunk | Real-Time Factor | Peak RSS (`VmHWM`) |
|---|---:|---:|---:|---:|---:|
| Naive ORT default *(avoided)* | ON | ON | — *(aborted / OOM risk)* | — | **8,003 MiB** (OOM risk on 8 GiB laptops) |
| **`Balanced`** (default `> 8 GiB` RAM) | **OFF** | **ON** | **2.89–2.90 s** | **0.484×** | **1,823 MiB** *(1-chunk: 1,018 MiB)* |
| **`LowRam`** (auto on `<= 8 GiB` RAM) | **OFF** | **OFF** | **4.19–4.22 s** | **0.702×** | **1,327 MiB** *(740 MiB steady)* |

Additionally, the desktop backend wraps `OrtStemSeparator` in an RAII `SeparatorSessionGuard`, releasing the ONNX session immediately after separation completes so interactive playback and chord editing run with minimal memory overhead.

---

## 4. CPU vs GPU Execution Provider Trade-offs

StemForge defaults to the **CPU Execution Provider** on Linux, Windows, and macOS for v0.1 based on empirical testing and upstream HTDemucs issues:

| Backend | Status in v0.1 | Empirical Trade-off |
|---|---|---|
| **CPU EP (AVX2 / Apple Silicon NEON)** | **Default on all 3 OSes** | Already **>2× faster than real-time** per chunk (`2.9 s` per `7.8 s` chunk on a mid-range 6-core Ryzen 5), zero driver/VRAM crashes, predictable `1.3–1.8 GiB` peak RAM. |
| **DirectML (Windows GPU)** | Disabled | Upstream HTDemucs ONNX bug (`StemSplit/demucs-onnx#2`): triggers ~31 GB VRAM spike and corrupted stems. |
| **CoreML (macOS GPU/ANE)** | Opt-in (`ExecutionBackend::CoreMl`) | Requires 5+ minute cold graph compilation on first run on Apple Silicon. |
| **CUDA (NVIDIA GPU)** | Opt-in (`ExecutionBackend::Cuda`) | Fast once installed, but requires user-supplied CUDA/cuDNN runtime libraries (violates zero-friction default). |

---

## 5. Real-Time DSP & Stem-Aware Analysis Verification

| Metric | Measured Result | Verified By |
|---|---|---|
| **RT Audio Heap Activity (Rust + C++)** | **`(0, 0, 0, 0, 0)`** (`rust_allocs`, `rust_deallocs`, `rust_reallocs`, `cpp_allocs`, `cpp_deallocs`) across playback, solo/mute, gain smoothing, pitch/speed sweeps, A–B loop wraps, metronome clicks, and 276 track/beat-grid swaps | `crates/stemforge-dsp/tests/rt_no_alloc.rs` |
| **Pitch Shift Accuracy (`-6..+6 st`)** | `< 8–10 cents` fundamental error + `> 20 dB` residual suppression; verified vocal formant preservation (`set_formant_base_hz(220.0, sr)`) | `crates/stemforge-stretch/tests/` |
| **4-Stem Latency Alignment** | `< 5.8 ms` (`< 256` samples @ 44.1 kHz) cross-stem alignment between `0 st` drums and `-4 st` formant-shifted vocals; metronome & playhead latency-compensated within `< 15 ms` | `crates/stemforge-stretch/tests/dsp_quality.rs` & `crates/stemforge-dsp/tests/dsp_integration.rs` |
| **Beat Grid / BPM Accuracy (`drums`)** | `< 0.5 BPM` error, `< 25 ms` median beat timing error, and `< 50 ms` downbeat alignment across 11 synthetic cases spanning **70–190 BPM** and **8–48 kHz** (including kick/snare/hi-hat octave disambiguation) | `crates/stemforge-chords/tests/chords_integration.rs` |
| **Stem-Aware Slash Chord Recovery** | Exact beat-synced recovery of inversions and qualities (`C`, `C/E`, `G/B`, `Am/G`, `D/F#`, `F/A`, `Cmaj7`, `Dm7`, `G7`, `E7`, plus `N` silence/noise gating) from isolated `other` chroma + `bass` YIN F0 | `crates/stemforge-chords/tests/chords_integration.rs` & `apps/stemforge-desktop/src-tauri/tests/backend_e2e.rs` |

---

## 6. How to Reproduce Locally

### 6.1 Balanced CPU Profile (Default)
```bash
cargo run --release -p m0-pipeline -- \
  --duration 12.0 \
  --speed 0.80 \
  --pitch -2.0 \
  --opt-level 3 \
  --arena \
  --disable-optimizers ConstantFolding
```

### 6.2 Low-RAM CPU Profile (`<= 8 GiB` Hosts)
```bash
cargo run --release -p m0-pipeline -- \
  --duration 12.0 \
  --opt-level 3 \
  --no-arena \
  --no-mem-pattern \
  --disable-optimizers ConstantFolding
```

### 6.3 Compare Against Naive ORT Defaults (Reproduces the 8 GiB `ConstantFolding` Spike)
> **Warning:** Requires at least 10 GiB of free RAM.
```bash
cargo run --release -p m0-pipeline -- \
  --duration 12.0 \
  --opt-level 3 \
  --arena \
  --disable-optimizers none
```

### 6.4 Benchmark on Your Own Local Audio File
```bash
cargo run --release -p m0-pipeline -- \
  --input /path/to/your-track.flac \
  --speed 0.85 \
  --pitch -2.0 \
  --opt-level 3 \
  --arena \
  --disable-optimizers ConstantFolding
```

### 6.5 Reproduce Mechanical Rust + C++ Zero-Allocation RT Proofs
```bash
cargo test --release -p stemforge-stretch --all-features -- --nocapture
cargo test --release -p stemforge-dsp --test rt_no_alloc --all-features -- --nocapture
```
