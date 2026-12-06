//! Mechanical zero-allocation proof for `stemforge-stretch` on real-time audio paths.
//!
//! - Always proves zero Rust heap allocations via a custom `#[global_allocator]` (`RtCountingAllocator`).
//! - When compiled with `--features audit-cpp-allocs` (e.g. `cargo test --workspace --all-features`),
//!   also mechanically proves zero C++ `operator new` / `operator delete` calls inside Signalsmith Stretch.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use stemforge_stretch::Stretcher;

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
    #[cfg(feature = "audit-cpp-allocs")]
    stemforge_stretch::cpp_alloc_audit::start_tracking();
    TRACKING.with(|active| active.set(true));

    f();

    TRACKING.with(|active| active.set(false));
    #[cfg(feature = "audit-cpp-allocs")]
    let (cpp_allocs, cpp_deallocs) = stemforge_stretch::cpp_alloc_audit::stop_and_read();
    #[cfg(not(feature = "audit-cpp-allocs"))]
    let (cpp_allocs, cpp_deallocs) = (0u64, 0u64);

    (
        ALLOCS.with(Cell::get),
        DEALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        cpp_allocs,
        cpp_deallocs,
    )
}

fn assert_no_rt_allocs<F: FnOnce()>(label: &str, f: F) {
    let (allocs, deallocs, reallocs, cpp_allocs, cpp_deallocs) = measure_rt_allocs(f);
    assert_eq!(
        (allocs, deallocs, reallocs, cpp_allocs, cpp_deallocs),
        (0, 0, 0, 0, 0),
        "RT allocation violation in {label}: rust=({allocs}, {deallocs}, {reallocs}), cpp=({cpp_allocs}, {cpp_deallocs})"
    );
}

#[test]
fn allocator_audit_canaries_detect_intentional_allocations() {
    let (r_alloc, r_dealloc, _, _, _) = measure_rt_allocs(|| {
        let boxed = black_box(Box::new([1u64; 16]));
        drop(boxed);
    });
    assert!(
        r_alloc >= 1 && r_dealloc >= 1,
        "Rust RtCountingAllocator canary failed: alloc={r_alloc}, dealloc={r_dealloc}"
    );

    #[cfg(feature = "audit-cpp-allocs")]
    {
        let (_, _, _, c_alloc, c_dealloc) = measure_rt_allocs(|| {
            stemforge_stretch::cpp_alloc_audit::trigger_canary_alloc();
        });
        assert!(
            c_alloc >= 1 && c_dealloc >= 1,
            "C++ operator new/delete canary failed: alloc={c_alloc}, dealloc={c_dealloc}"
        );
    }
}

#[test]
fn four_stereo_stretchers_perform_zero_heap_allocations_across_entire_rt_surface() {
    let sr = 44_100.0_f32;
    let mut stems = [
        Stretcher::preset_default(2, sr, true, Some(1)).unwrap(),
        Stretcher::preset_default(2, sr, true, Some(2)).unwrap(),
        Stretcher::preset_default(2, sr, true, Some(3)).unwrap(),
        Stretcher::preset_default(2, sr, true, Some(4)).unwrap(),
    ];

    let max_in = 1024usize;
    let out_frames = 512usize;
    let mut in_l = vec![0.0_f32; max_in];
    let mut in_r = vec![0.0_f32; max_in];
    let mut out_l = vec![0.0_f32; out_frames];
    let mut out_r = vec![0.0_f32; out_frames];
    let mut in_interleaved = vec![0.0_f32; max_in * 2];
    let mut out_interleaved = vec![0.0_f32; out_frames * 2];

    for i in 0..max_in {
        let s = (std::f32::consts::TAU * 440.0 * i as f32 / sr).sin() * 0.4;
        in_l[i] = s;
        in_r[i] = s * 0.9;
        in_interleaved[i * 2] = s;
        in_interleaved[i * 2 + 1] = s * 0.9;
    }

    let speeds = [0.5_f64, 0.75, 1.0, 1.25, 1.5];
    let pitches = [-6.0_f32, -3.0, 0.0, 3.0, 6.0];

    assert_no_rt_allocs("4-stem full RT surface (Rust + C++)", || {
        for step in 0..40usize {
            let speed = speeds[step % speeds.len()];
            let pitch = pitches[step % pitches.len()];
            let in_frames = ((out_frames as f64) * speed).round() as usize;

            stems[0].set_transpose_factor(1.0, 0.0);
            stems[1].set_transpose_semitones(pitch, 8000.0 / sr);
            stems[2].set_transpose_semitones(pitch, 8000.0 / sr);
            stems[3].set_transpose_semitones(pitch, 8000.0 / sr);
            stems[3].set_formant_factor(1.0, true);
            stems[3].set_formant_semitones(0.0, true);
            stems[3].set_formant_base_hz(220.0, sr);
            stems[3].set_formant_base_ratio(220.0 / sr);

            for stem in &mut stems {
                stem.process_stereo_planar(
                    &in_l[..in_frames],
                    &in_r[..in_frames],
                    &mut out_l,
                    &mut out_r,
                )
                .unwrap();
                assert!(out_l.iter().all(|v| v.is_finite()));
                assert!(out_r.iter().all(|v| v.is_finite()));
            }

            if step == 20 {
                stems[0]
                    .seek_stereo_planar(&in_l[..512], &in_r[..512], speed)
                    .unwrap();
                stems[1]
                    .process_interleaved(&in_interleaved[..in_frames * 2], &mut out_interleaved)
                    .unwrap();
                assert!(out_interleaved.iter().all(|v| v.is_finite()));
            }
        }

        // Also cover flush_stereo_planar, flush_interleaved, and reset inside RT tracking
        stems[0]
            .flush_stereo_planar(&mut out_l, &mut out_r, 1.0)
            .unwrap();
        stems[1]
            .flush_interleaved(&mut out_interleaved, 1.0)
            .unwrap();
        assert!(out_l.iter().all(|v| v.is_finite()));
        assert!(out_interleaved.iter().all(|v| v.is_finite()));

        for stem in &mut stems {
            stem.reset();
        }
    });
}
