//! Mechanical zero-allocation and zero-deallocation proof for `stemforge-dsp`
//! on the real-time audio callback path (`MixerProcessor::render_interleaved`,
//! `MixerProcessor::render_planar`, and `host::render_to_device_buffer`).
//!
//! Verifies BOTH:
//! - Rust global allocator (`RtCountingAllocator`: alloc == 0, dealloc == 0, realloc == 0)
//! - C++ `operator new` / `operator delete` inside Signalsmith Stretch (`cpp_alloc_audit`)
//!
//! Exercises the full `AudioCommand` surface, including live `Arc<SeparatedTrack>` and
//! `Arc<BeatGrid>` swaps — plus a saturated `> DEFAULT_RETIRED_CAPACITY` backpressure
//! stress test — proving that replaced `Arc`s NEVER drop on the RT thread.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::{Arc, Weak};
use stemforge_core::synth::sine_stereo;
use stemforge_core::{
    AudioCommand, BeatGrid, LoopRegion, SeparatedTrack, StemChannelState, StemKind,
};
use stemforge_dsp::{
    DEFAULT_RETIRED_CAPACITY, MAX_SUB_BLOCK, MixerProcessor, render_to_device_buffer,
};

struct RtCountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static DEALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOCATOR: RtCountingAllocator = RtCountingAllocator;

unsafe impl GlobalAlloc for RtCountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                ALLOCS.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                DEALLOCS.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                REALLOCS.with(|c| c.set(c.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_rt_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize, u64, u64) {
    ALLOCS.with(|c| c.set(0));
    DEALLOCS.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    stemforge_stretch::cpp_alloc_audit::start_tracking();
    TRACKING.with(|active| active.set(true));

    f();

    TRACKING.with(|active| active.set(false));
    let (cpp_allocs, cpp_deallocs) = stemforge_stretch::cpp_alloc_audit::stop_and_read();

    (
        ALLOCS.with(Cell::get),
        DEALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        cpp_allocs,
        cpp_deallocs,
    )
}

fn make_synthetic_track(id: u64, sr: u32, duration_secs: f64, base_hz: f64) -> Arc<SeparatedTrack> {
    let stems = [
        sine_stereo(sr, duration_secs, base_hz, 0.20, 0.20),
        sine_stereo(sr, duration_secs, base_hz * 1.25, 0.20, 0.20),
        sine_stereo(sr, duration_secs, base_hz * 1.50, 0.20, 0.20),
        sine_stereo(sr, duration_secs, base_hz * 2.00, 0.20, 0.20),
    ];
    Arc::new(SeparatedTrack::from_stems(id, format!("track-{id}"), stems, 64).unwrap())
}

fn make_beat_grid(bpm: f64, beats: usize) -> Arc<BeatGrid> {
    let period = 60.0 / bpm;
    let beat_times_sec: Vec<f64> = (0..beats).map(|i| i as f64 * period).collect();
    let downbeat_indices: Vec<usize> = (0..beats).step_by(4).collect();
    Arc::new(BeatGrid {
        bpm,
        time_signature_num: 4,
        beat_times_sec,
        downbeat_indices,
    })
}

#[test]
fn allocator_canaries_detect_both_rust_and_cpp_allocations() {
    let (r_alloc, r_dealloc, _, _, _) = measure_rt_allocs(|| {
        let boxed = black_box(Box::new([42u64; 32]));
        drop(boxed);
    });
    assert!(
        r_alloc >= 1 && r_dealloc >= 1,
        "Rust RtCountingAllocator canary failed: alloc={r_alloc}, dealloc={r_dealloc}"
    );

    let (_, _, _, c_alloc, c_dealloc) = measure_rt_allocs(|| {
        stemforge_stretch::cpp_alloc_audit::trigger_canary_alloc();
    });
    assert!(
        c_alloc >= 1 && c_dealloc >= 1,
        "C++ operator new/delete canary failed: alloc={c_alloc}, dealloc={c_dealloc}"
    );
}

#[test]
fn mixer_rt_callback_performs_zero_rust_and_cpp_allocations_across_full_command_surface() {
    let sr = 44_100u32;
    let (mut processor, mut handle) = MixerProcessor::new(sr).unwrap();

    // Prepare all heap resources OFF the RT thread before enabling allocation tracking.
    let track1 = make_synthetic_track(1, sr, 2.0, 220.0);
    let track2 = make_synthetic_track(2, sr, 2.0, 261.63);
    let weak_track1 = Arc::downgrade(&track1);

    let grid1 = make_beat_grid(120.0, 16);
    let grid2 = make_beat_grid(140.0, 16);
    let weak_grid1 = Arc::downgrade(&grid1);

    // Pre-allocate callback scratch buffers (interleaved, planar, and CPAL device adapters).
    let mut buf_128 = vec![0.0_f32; 128 * 2];
    let mut buf_333 = vec![0.0_f32; 333 * 2];
    let mut buf_512 = vec![0.0_f32; 512 * 2];
    let mut buf_1500 = vec![0.0_f32; 1500 * 2];
    let mut planar_l = vec![0.0_f32; 777];
    let mut planar_r = vec![0.0_f32; 777];
    let mut dev_scratch = vec![0.0_f32; MAX_SUB_BLOCK * 2];
    let mut dev_mono = vec![0.0_f32; 1024];
    let mut dev_6ch_i16 = vec![0_i16; 700 * 6];

    // Load initial track1 + grid1 and hand sole ownership to the command queue / RT processor.
    assert!(handle.try_send(AudioCommand::LoadTrack(track1)).is_ok());
    assert!(handle.try_send(AudioCommand::SetBeatGrid(grid1)).is_ok());
    assert!(handle.try_send(AudioCommand::SetPlaying(true)).is_ok());
    assert!(
        handle
            .try_send(AudioCommand::SetMetronome {
                enabled: true,
                gain: 0.7,
            })
            .is_ok()
    );

    let mut pending_track2 = Some(track2);
    let mut pending_grid2 = Some(grid2);

    let speeds = [0.5_f64, 0.75, 1.0, 1.25, 1.5];
    let pitches = [-6.0_f32, -3.0, 0.0, 3.0, 6.0];
    let mut peak_seen = 0.0_f32;

    let counts = measure_rt_allocs(|| {
        // 1) Initial load + playback + latency-compensated metronome clicks across beat 0.0s & 0.5s
        for _ in 0..65 {
            processor.render_interleaved(&mut buf_512);
            for &s in &buf_512 {
                assert!(s.is_finite());
                peak_seen = peak_seen.max(s.abs());
            }
        }

        // 2) Live track swap (track1 -> track2) & beat grid swap (grid1 -> grid2) while playing!
        let t2 = pending_track2.take().unwrap();
        let g2 = pending_grid2.take().unwrap();
        assert!(handle.try_send(AudioCommand::LoadTrack(t2)).is_ok());
        assert!(handle.try_send(AudioCommand::SetBeatGrid(g2)).is_ok());
        processor.render_interleaved(&mut buf_512);

        // 3) Fader, mute, solo sweeps + master gain + speed/pitch/drums-lock/formant sweeps
        for step in 0..30usize {
            let speed = speeds[step % speeds.len()];
            let pitch = pitches[step % pitches.len()];
            let stem = StemKind::ALL[step % 4];
            let state = StemChannelState {
                gain: 0.25 + (step % 5) as f32 * 0.35,
                mute: step % 7 == 0,
                solo: step % 6 == 0,
            };

            assert!(
                handle
                    .try_send(AudioCommand::SetStemState { stem, state })
                    .is_ok()
            );
            assert!(
                handle
                    .try_send(AudioCommand::SetMasterGain(0.5 + (step % 4) as f32 * 0.3))
                    .is_ok()
            );
            assert!(handle.try_send(AudioCommand::SetSpeed(speed)).is_ok());
            assert!(
                handle
                    .try_send(AudioCommand::SetPitchSemitones(pitch))
                    .is_ok()
            );
            assert!(
                handle
                    .try_send(AudioCommand::SetTransposeDrums(step % 2 == 0))
                    .is_ok()
            );
            assert!(
                handle
                    .try_send(AudioCommand::SetVocalFormantPreserve(step % 3 != 0))
                    .is_ok()
            );

            let out_buf: &mut [f32] = match step % 4 {
                0 => &mut buf_128,
                1 => &mut buf_333,
                2 => &mut buf_512,
                _ => &mut buf_1500,
            };
            processor.render_interleaved(out_buf);
            for &s in out_buf.iter() {
                assert!(s.is_finite());
            }
        }

        // 4) Cover `render_planar` and CPAL `render_to_device_buffer` (mono f32 & 6ch i16)
        processor.render_planar(&mut planar_l, &mut planar_r);
        for (&l, &r) in planar_l.iter().zip(&planar_r) {
            assert!(l.is_finite() && r.is_finite());
        }
        render_to_device_buffer(&mut processor, &mut dev_mono, 1, &mut dev_scratch);
        render_to_device_buffer(&mut processor, &mut dev_6ch_i16, 6, &mut dev_scratch);
        for &s in &dev_mono {
            assert!(s.is_finite());
        }

        // 5) Live SeekFrame while playing + pause + seek while paused + resume
        assert!(handle.try_send(AudioCommand::SeekFrame(12_000)).is_ok());
        processor.render_interleaved(&mut buf_512);
        assert!(handle.try_send(AudioCommand::SetPlaying(false)).is_ok());
        processor.render_interleaved(&mut buf_128);
        assert!(handle.try_send(AudioCommand::SeekFrame(4_410)).is_ok());
        assert!(handle.try_send(AudioCommand::SetPlaying(true)).is_ok());
        processor.render_interleaved(&mut buf_512);

        // 6) Tight A-B LoopRegion triggering multiple wraps + seek_stereo_planar + 5 ms crossfade
        assert!(handle.try_send(AudioCommand::SetSpeed(1.25)).is_ok());
        assert!(
            handle
                .try_send(AudioCommand::SetLoop(LoopRegion {
                    enabled: true,
                    start_frame: 8_820,
                    end_frame: 13_230,
                }))
                .is_ok()
        );
        for _ in 0..40 {
            processor.render_interleaved(&mut buf_1500);
            for &s in &buf_1500 {
                assert!(s.is_finite());
            }
        }

        // 7) Disable loop and run across EOF latency tail drain
        assert!(
            handle
                .try_send(AudioCommand::SetLoop(LoopRegion::default()))
                .is_ok()
        );
        assert!(handle.try_send(AudioCommand::SeekFrame(86_000)).is_ok());
        for _ in 0..20 {
            processor.render_interleaved(&mut buf_512);
            for &s in &buf_512 {
                assert!(s.is_finite());
            }
        }

        // 8) Telemetry polling on control side is also zero-alloc & lock-free
        let tel = handle.poll_telemetry();
        assert_eq!(tel.track_id, 2);
    });

    assert_eq!(
        counts,
        (0, 0, 0, 0, 0),
        "RT allocation/deallocation violation: rust=(alloc={}, dealloc={}, realloc={}), cpp=(alloc={}, dealloc={})",
        counts.0,
        counts.1,
        counts.2,
        counts.3,
        counts.4
    );
    assert!(
        peak_seen > 0.1,
        "mixer produced silent output during RT audit"
    );

    // Verify track1 and grid1 were NOT dropped on the RT thread — they are still waiting
    // in the retired SPSC queue until `drain_retired()` runs on the control thread!
    assert!(
        weak_track1.upgrade().is_some(),
        "track1 must still be alive in retired queue prior to drain_retired()"
    );
    assert!(
        weak_grid1.upgrade().is_some(),
        "grid1 must still be alive in retired queue prior to drain_retired()"
    );

    let drained = handle.drain_retired();
    assert_eq!(
        drained, 2,
        "expected exactly 2 retired resources (old track + old beat grid)"
    );
    assert!(
        weak_track1.upgrade().is_none(),
        "track1 must be dropped after drain_retired()"
    );
    assert!(
        weak_grid1.upgrade().is_none(),
        "grid1 must be dropped after drain_retired()"
    );
}

#[test]
fn saturated_retired_queue_applies_backpressure_with_zero_rt_deallocations() {
    let sr = 44_100u32;
    let (mut processor, mut handle) = MixerProcessor::new(sr).unwrap();

    // Create > DEFAULT_RETIRED_CAPACITY (256) + overflow (8) tracks AND beat grids off-thread!
    let swap_count = DEFAULT_RETIRED_CAPACITY + 20; // 276 swaps (552 total resources)
    let mut tracks: Vec<Option<Arc<SeparatedTrack>>> = Vec::with_capacity(swap_count);
    let mut weak_tracks: Vec<Weak<SeparatedTrack>> = Vec::with_capacity(swap_count);
    let mut grids: Vec<Option<Arc<BeatGrid>>> = Vec::with_capacity(swap_count);
    let mut weak_grids: Vec<Weak<BeatGrid>> = Vec::with_capacity(swap_count);

    for i in 0..swap_count {
        let t = make_synthetic_track(100 + i as u64, sr, 0.02, 440.0);
        weak_tracks.push(Arc::downgrade(&t));
        tracks.push(Some(t));

        let g = make_beat_grid(120.0, 4);
        weak_grids.push(Arc::downgrade(&g));
        grids.push(Some(g));
    }

    let mut buf = vec![0.0_f32; 128 * 2];
    let mut sent_tracks = 0usize;
    let mut sent_grids = 0usize;

    // Push swaps continuously WITHOUT ever calling `drain_retired()` during RT rendering!
    // Once `retired_tx` (256) + `retired_overflow` (8) fill up, `drain_commands()` must
    // apply wait-free `peek()` backpressure and NEVER drop an `Arc` on the RT thread.
    let counts = measure_rt_allocs(|| {
        for i in 0..swap_count {
            if let Some(t) = tracks[i].take() {
                match handle.try_send(AudioCommand::LoadTrack(t)) {
                    Ok(()) => sent_tracks += 1,
                    Err(AudioCommand::LoadTrack(returned)) => {
                        tracks[i] = Some(returned);
                    }
                    Err(_) => unreachable!(),
                }
            }
            if let Some(g) = grids[i].take() {
                match handle.try_send(AudioCommand::SetBeatGrid(g)) {
                    Ok(()) => sent_grids += 1,
                    Err(AudioCommand::SetBeatGrid(returned)) => {
                        grids[i] = Some(returned);
                    }
                    Err(_) => unreachable!(),
                }
            }
            processor.render_interleaved(&mut buf);
        }
    });

    assert_eq!(
        counts,
        (0, 0, 0, 0, 0),
        "RT allocation/deallocation violation under retired-queue saturation: rust=({}, {}, {}), cpp=({}, {})",
        counts.0,
        counts.1,
        counts.2,
        counts.3,
        counts.4
    );

    // Ensure we genuinely saturated past DEFAULT_RETIRED_CAPACITY (256 + 8 overflow = 264)
    assert!(
        sent_tracks + sent_grids > DEFAULT_RETIRED_CAPACITY + 16,
        "test failed to saturate retired queue: sent_tracks={sent_tracks}, sent_grids={sent_grids}"
    );

    // Every single sent track & grid MUST still be alive before `drain_retired()` runs!
    for (i, w) in weak_tracks.iter().enumerate() {
        assert!(
            w.upgrade().is_some(),
            "track {i} was dropped on the RT thread before drain_retired()!"
        );
    }
    for (i, w) in weak_grids.iter().enumerate() {
        assert!(
            w.upgrade().is_some(),
            "beat grid {i} was dropped on the RT thread before drain_retired()!"
        );
    }

    // Now simulate the control thread draining retired resources while callbacks resume:
    // all backpressured queued commands drain cleanly and retire off-thread!
    let mut total_drained = 0usize;
    for _ in 0..8 {
        total_drained += handle.drain_retired();
        processor.render_interleaved(&mut buf);
    }
    total_drained += handle.drain_retired();

    let expected_retired = sent_tracks.saturating_sub(1) + sent_grids.saturating_sub(1);
    assert_eq!(
        total_drained, expected_retired,
        "all superseded tracks and beat grids should retire cleanly once control thread drains"
    );
}
