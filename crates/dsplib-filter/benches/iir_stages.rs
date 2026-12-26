// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Measures the stages of infinite (IIR) and finite (FIR) impulse response filters.
//!
//! The pinned benchmarks assume two hardware threads per core, with the logical processors `2k` and
//! `2k + 1` on core `k`. Pinning works only on Windows.

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::sync_channel;
use std::time::Duration;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};

use dsplib_filter::bench_internals::{Cascade, Start, extract_lane, insert_lane};
use dsplib_filter::primitives::design::iir::{Band, Family, IirDesign};
use dsplib_filter::{
    BandRequest, BatchOptions, ContinuousSegment, Direction, DspError, ExecutionOptions,
    FilterSpec, Padding, PhaseMode, Planar, PlanarBuf, SampleBlock, SampleSource, SampleWindow,
    StoragePolicy, apply_fir, filter_segments,
};

const WORKERS: [usize; 8] = [1, 2, 3, 4, 5, 6, 8, 10];
const CHANNELS: usize = 128;
const FRAMES: usize = 614_400;
/// Each bundle holds four channels, one per double-precision value in a 256-bit AVX vector.
const LANES: usize = 4;
/// Samples of each channel in one call of the filter kernel.
const KERNEL_BLOCK: usize = 1024;
/// Values per 4096-byte page.
const PAGE_VALUES: usize = 512;

#[cfg(windows)]
fn pin(mask: usize) {
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn SetProcessAffinityMask(process: *mut core::ffi::c_void, mask: usize) -> i32;
    }
    // SAFETY: both calls take plain values and no pointer to Rust memory.
    let done = unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) };
    assert_ne!(done, 0, "Windows rejected the affinity mask {mask:#x}");
}

#[cfg(not(windows))]
fn pin(_mask: usize) {}

/// The first ten logical processors.
const ALL: usize = 0x3ff;
/// Returns the mask of `workers` logical processors on `workers` cores.
fn own_cores(workers: usize) -> usize {
    (0..workers).fold(0, |mask, core| mask | 1 << (2 * core))
}
/// Returns the mask of `workers` logical processors on `workers.div_ceil(2)` cores.
fn shared_cores(workers: usize) -> usize {
    (1 << workers) - 1
}

fn noise(channels: usize, frames: usize) -> Vec<f64> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    (0..channels * frames)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

fn spec(band: Band, order: usize, pad: usize, direction: Direction) -> FilterSpec {
    let mut spec = IirDesign {
        family: Family::Butterworth,
        band,
        order,
    }
    .spec(2048.0, Padding::Odd, pad)
    .unwrap();
    spec.direction = direction;
    spec
}

const HIGHPASS: Band = Band::Highpass { cutoff_hz: 0.5 };

/// Runs `job` for each of `count` items on `threads` threads. Each thread takes
/// the next item from a shared counter.
fn over_threads(threads: usize, count: usize, job: impl Fn(usize) + Sync) {
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let item = next.fetch_add(1, Ordering::Relaxed);
                    if item >= count {
                        break;
                    }
                    job(item);
                }
            });
        }
    });
}

/// A [`SampleSource`] over one recording in memory that all workers share.
struct Shared(Arc<PlanarBuf>);

impl SampleSource for Shared {
    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock, DspError> {
        self.0.view().read_window(window)
    }

    fn channel_in_memory(&self, channel: usize) -> Option<&[f64]> {
        Some(self.0.channel(channel))
    }

    fn channel_count(&self) -> usize {
        self.0.channels()
    }

    fn sample_count(&self) -> usize {
        self.0.frames()
    }
}

/// Copies `samples` into a recording that the workers can share.
fn shared(samples: &[f64], channels: usize) -> Arc<PlanarBuf> {
    Arc::new(PlanarBuf::new(samples.to_vec(), channels).unwrap())
}

/// Filters `input` in memory with [`filter_segments`] on `workers` workers.
/// One kernel call processes `block` samples of each channel.
fn engine(input: &Arc<PlanarBuf>, spec: &FilterSpec, workers: usize, block: usize) {
    let frames = input.frames();
    let segments: Vec<ContinuousSegment> = (0..input.channels())
        .map(|channel| ContinuousSegment {
            channel,
            start_sample: 0,
            sample_count: frames,
        })
        .collect();
    let execution = ExecutionOptions {
        storage: StoragePolicy::Memory,
        block_samples: block,
        max_sections: spec.sections.len().max(1),
        max_block_bytes: u64::MAX,
        scratch_directory: std::path::PathBuf::new(),
        max_lanes: None,
    };
    let batch = BatchOptions {
        worker_stack_bytes: 1 << 21,
        workers,
        max_segments: segments.len(),
    };
    let filtered = filter_segments(
        || Ok(Box::new(Shared(Arc::clone(input))) as Box<dyn SampleSource + Send>),
        &segments,
        spec,
        &execution,
        &batch,
        &AtomicBool::new(false),
    )
    .unwrap();
    black_box(filtered);
}

/// Measures one forward pass on one worker, by channel count and filter length.
///
/// The three groups time the IIR filter, its kernel alone and the FIR filter.
fn one_pass(c: &mut Criterion) {
    const TOTAL: usize = 1 << 24;
    let mut group = c.benchmark_group("one_pass_iir_forward");
    group
        .sample_size(10)
        .measurement_time(Duration::from_secs(2))
        .throughput(Throughput::Elements(TOTAL as u64));
    for channels in [1, 2, 4, 8, 16, 32, 64, 128] {
        let frames = TOTAL / channels;
        let input = noise(channels, frames);
        let view = shared(&input, channels);
        for order in [2, 4, 8] {
            let spec = spec(HIGHPASS, order, 0, Direction::Forward);
            let name = format!("order_{order}");
            group.bench_with_input(BenchmarkId::new(name, channels), &channels, |b, _| {
                b.iter(|| engine(&view, &spec, 1, KERNEL_BLOCK));
            });
        }
    }
    group.finish();

    let mut group = c.benchmark_group("one_pass_kernel_only");
    group
        .sample_size(20)
        .measurement_time(Duration::from_secs(1));
    for lanes in [1, 2, 4, 8] {
        if dsplib_filter::bench_internals::lane_width(lanes, None) != lanes {
            continue;
        }
        let block = noise(lanes, KERNEL_BLOCK);
        group.throughput(Throughput::Elements(block.len() as u64));
        for order in [2, 4, 8] {
            let sections = spec(HIGHPASS, order, 0, Direction::Forward).sections;
            let mut cascade = Cascade::new(&sections, lanes).unwrap();
            cascade.begin(Start::Rest).unwrap();
            let mut scratch = block.clone();
            let name = format!("order_{order}");
            group.bench_with_input(BenchmarkId::new(name, lanes), &lanes, |b, _| {
                b.iter(|| {
                    scratch.copy_from_slice(&block);
                    cascade.process(&mut scratch, false).unwrap();
                    black_box(&scratch);
                });
            });
        }
    }
    group.finish();

    const FIR_TOTAL: usize = 1 << 22;
    let mut group = c.benchmark_group("one_pass_fir_overlap_save");
    group
        .sample_size(10)
        .measurement_time(Duration::from_secs(2))
        .throughput(Throughput::Elements(FIR_TOTAL as u64));
    let taps_low = BandRequest::lowpass(100.0)
        .resolve(2048.0)
        .unwrap()
        .coefficients()
        .unwrap();
    let taps_high = BandRequest::highpass(0.5)
        .resolve(2048.0)
        .unwrap()
        .coefficients()
        .unwrap();
    for channels in [1, 4, 16, 128] {
        let frames = FIR_TOTAL / channels;
        let input = noise(channels, frames);
        for (name, taps) in [
            (format!("lowpass_100_{}_taps", taps_low.len()), &taps_low),
            (format!("highpass_0.5_{}_taps", taps_high.len()), &taps_high),
        ] {
            group.bench_with_input(BenchmarkId::new(name, channels), &channels, |b, _| {
                b.iter(|| {
                    for row in input.chunks_exact(frames) {
                        black_box(apply_fir(row, taps, PhaseMode::Zero).unwrap());
                    }
                });
            });
        }
    }
    group.finish();
}

/// Measures each stage against the worker count, without pinned threads.
fn stage_curves(c: &mut Criterion) {
    let sections = spec(HIGHPASS, 4, 0, Direction::ForwardBackward).sections;
    let recording = noise(CHANNELS, FRAMES);
    let view = Planar::new(&recording, CHANNELS).unwrap();
    let cancel_free = spec(HIGHPASS, 4, 6144, Direction::ForwardBackward);
    let padded_short = noise(CHANNELS, 6145);
    let padded_view = shared(&padded_short, CHANNELS);
    let whole_view = shared(&recording, CHANNELS);
    let bundles = CHANNELS / LANES;
    let mut targets = vec![1.0_f64; recording.len()];
    let target_rows: Vec<std::sync::Mutex<&mut [f64]>> = targets
        .chunks_mut(FRAMES)
        .map(std::sync::Mutex::new)
        .collect();
    let interleaved = noise(LANES, KERNEL_BLOCK);

    let mut group = c.benchmark_group("stage_curve");
    group
        .sample_size(10)
        .measurement_time(Duration::from_secs(2));
    for workers in WORKERS {
        // Times the recurrence alone. Each worker's data fits in its L1 and L2 caches.
        group.throughput(Throughput::Elements(1 << 26));
        group.bench_with_input(BenchmarkId::new("kernel", workers), &workers, |b, &t| {
            let calls = (1 << 26) / interleaved.len();
            b.iter(|| {
                std::thread::scope(|scope| {
                    for thread in 0..t {
                        let (sections, interleaved) = (&sections, &interleaved);
                        scope.spawn(move || {
                            let mut cascade = Cascade::new(sections, LANES).unwrap();
                            cascade.begin(Start::Rest).unwrap();
                            let mut scratch = interleaved.clone();
                            let share = calls / t + usize::from(thread < calls % t);
                            for _ in 0..share {
                                scratch.copy_from_slice(interleaved);
                                cascade.process(&mut scratch, false).unwrap();
                            }
                            black_box(&scratch);
                        });
                    }
                });
            });
        });
        // The copies from the rows to the kernel's interleaved block, and back.
        group.throughput(Throughput::Elements(recording.len() as u64));
        group.bench_with_input(
            BenchmarkId::new("input_copy", workers),
            &workers,
            |b, &t| {
                b.iter(|| {
                    over_threads(t, bundles, |bundle| {
                        let mut block = vec![0.0; KERNEL_BLOCK * LANES];
                        for start in (0..FRAMES).step_by(KERNEL_BLOCK) {
                            let take = KERNEL_BLOCK.min(FRAMES - start);
                            for lane in 0..LANES {
                                let row = view.channel(bundle * LANES + lane);
                                insert_lane(&mut block, LANES, lane, &row[start..start + take]);
                            }
                            black_box(&block);
                        }
                    });
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("output_copy", workers),
            &workers,
            |b, &t| {
                b.iter(|| {
                    over_threads(t, bundles, |bundle| {
                        let block = vec![1.0; KERNEL_BLOCK * LANES];
                        for lane in 0..LANES {
                            let mut row = target_rows[bundle * LANES + lane].lock().unwrap();
                            for part in row.chunks_mut(KERNEL_BLOCK) {
                                extract_lane(&block, LANES, lane, part);
                            }
                            black_box(&*row);
                        }
                    });
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("row_copy_same_buffer", workers),
            &workers,
            |b, &t| {
                b.iter(|| {
                    over_threads(t, CHANNELS, |channel| {
                        let mut row = target_rows[channel].lock().unwrap();
                        row.copy_from_slice(view.channel(channel));
                        black_box(&*row);
                    });
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("row_copy_fresh", workers),
            &workers,
            |b, &t| {
                b.iter(|| {
                    over_threads(t, CHANNELS, |channel| {
                        black_box(view.channel(channel).to_vec());
                    });
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("fresh_pages", workers),
            &workers,
            |b, &t| {
                b.iter(|| {
                    over_threads(t, CHANNELS, |_| {
                        let mut row = vec![0.0_f64; FRAMES];
                        for page in row.chunks_mut(PAGE_VALUES) {
                            page[0] = 1.0;
                        }
                        black_box(&row);
                    });
                });
            },
        );
        group.throughput(Throughput::Elements(padded_short.len() as u64));
        group.bench_with_input(BenchmarkId::new("padding", workers), &workers, |b, &t| {
            b.iter(|| engine(&padded_view, &cancel_free, t, KERNEL_BLOCK));
        });
        // One reader thread sends windows to `t` workers, which copy them into
        // the kernel's blocks.
        group.throughput(Throughput::Elements(recording.len() as u64));
        group.bench_with_input(
            BenchmarkId::new("reader_thread", workers),
            &workers,
            |b, &t| {
                b.iter(|| {
                    let (sender, windows) = sync_channel::<Vec<f64>>(2);
                    std::thread::scope(|scope| {
                        let source = &view;
                        scope.spawn(move || {
                            for start in (0..FRAMES).step_by(1 << 16) {
                                let end = (start + (1 << 16)).min(FRAMES);
                                let mut window = Vec::with_capacity(CHANNELS * (end - start));
                                for row in source.rows() {
                                    window.extend_from_slice(&row[start..end]);
                                }
                                sender.send(window).unwrap();
                            }
                        });
                        for window in windows {
                            let frames = window.len() / CHANNELS;
                            over_threads(t, bundles, |bundle| {
                                let mut block = vec![0.0; KERNEL_BLOCK * LANES];
                                for lane in 0..LANES {
                                    let row = &window[(bundle * LANES + lane) * frames..][..frames];
                                    for part in row.chunks(KERNEL_BLOCK) {
                                        insert_lane(&mut block, LANES, lane, part);
                                    }
                                }
                                black_box(&block);
                            });
                        }
                    });
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("whole_engine", workers),
            &workers,
            |b, &t| {
                b.iter(|| {
                    engine(&whole_view, &cancel_free, t, KERNEL_BLOCK);
                });
            },
        );
    }
    group.finish();
}

/// Compares one thread per core with threads that share cores.
fn pinned_curves(c: &mut Criterion) {
    let sections = spec(HIGHPASS, 4, 0, Direction::ForwardBackward).sections;
    let recording = noise(CHANNELS, FRAMES);
    let view = Planar::new(&recording, CHANNELS).unwrap();
    let whole = spec(HIGHPASS, 4, 6144, Direction::ForwardBackward);
    let whole_view = shared(&recording, CHANNELS);
    let mut targets = vec![1.0_f64; recording.len()];
    let target_rows: Vec<std::sync::Mutex<&mut [f64]>> = targets
        .chunks_mut(FRAMES)
        .map(std::sync::Mutex::new)
        .collect();
    let interleaved = noise(LANES, KERNEL_BLOCK);
    let one_lane = noise(1, KERNEL_BLOCK);
    let mut cases: Vec<(&str, usize, usize)> = Vec::new();
    for workers in [1, 2, 3, 4, 5] {
        cases.push(("own_cores", workers, own_cores(workers)));
    }
    for workers in [2, 4, 6, 8, 10] {
        cases.push(("shared_cores", workers, shared_cores(workers)));
    }
    let mut group = c.benchmark_group("pinned");
    group
        .sample_size(10)
        .measurement_time(Duration::from_secs(2));
    for (kind, workers, mask) in cases {
        pin(mask);
        for (name, block, lanes) in [
            ("kernel_4_lanes", &interleaved, LANES),
            ("kernel_1_lane", &one_lane, 1),
        ] {
            group.throughput(Throughput::Elements(1 << 26));
            let id = BenchmarkId::new(format!("{name}_{kind}"), workers);
            group.bench_function(id, |b| {
                let calls = (1 << 26) / block.len();
                let sections = &sections;
                b.iter(|| {
                    std::thread::scope(|scope| {
                        for thread in 0..workers {
                            scope.spawn(move || {
                                let mut cascade = Cascade::new(sections, lanes).unwrap();
                                cascade.begin(Start::Rest).unwrap();
                                let mut scratch = block.to_vec();
                                let share = calls / workers + usize::from(thread < calls % workers);
                                for _ in 0..share {
                                    scratch.copy_from_slice(block);
                                    cascade.process(&mut scratch, false).unwrap();
                                }
                                black_box(&scratch);
                            });
                        }
                    });
                });
            });
        }
        group.throughput(Throughput::Elements(recording.len() as u64));
        group.bench_function(
            BenchmarkId::new(format!("row_copy_same_buffer_{kind}"), workers),
            |b| {
                b.iter(|| {
                    over_threads(workers, CHANNELS, |channel| {
                        let mut row = target_rows[channel].lock().unwrap();
                        row.copy_from_slice(view.channel(channel));
                        black_box(&*row);
                    });
                });
            },
        );
        group.bench_function(
            BenchmarkId::new(format!("fresh_pages_{kind}"), workers),
            |b| {
                b.iter(|| {
                    over_threads(workers, CHANNELS, |_| {
                        let mut row = vec![0.0_f64; FRAMES];
                        for page in row.chunks_mut(PAGE_VALUES) {
                            page[0] = 1.0;
                        }
                        black_box(&row);
                    });
                });
            },
        );
        group.bench_function(
            BenchmarkId::new(format!("whole_engine_{kind}"), workers),
            |b| {
                b.iter(|| engine(&whole_view, &whole, workers, KERNEL_BLOCK));
            },
        );
    }
    pin(ALL);
    group.finish();
}

/// Measures the filter and the first write to new memory pages, before and after
/// the process is limited to the processors in [`ALL`].
///
/// Only Windows applies the limit.
fn affinity(c: &mut Criterion) {
    let recording = noise(CHANNELS, FRAMES);
    let view = shared(&recording, CHANNELS);
    let whole = spec(HIGHPASS, 4, 6144, Direction::ForwardBackward);
    let mut group = c.benchmark_group("affinity");
    group
        .sample_size(10)
        .measurement_time(Duration::from_secs(2))
        .throughput(Throughput::Elements(recording.len() as u64));
    for (name, mask) in [("without_mask", None), ("with_mask", Some(ALL))] {
        if let Some(mask) = mask {
            pin(mask);
        }
        for workers in [1, 3, 5, 8, 10] {
            group.bench_function(BenchmarkId::new(format!("engine_{name}"), workers), |b| {
                b.iter(|| engine(&view, &whole, workers, KERNEL_BLOCK));
            });
            group.bench_function(BenchmarkId::new(format!("pages_{name}"), workers), |b| {
                b.iter(|| {
                    over_threads(workers, CHANNELS, |_| {
                        let mut row = vec![0.0_f64; FRAMES];
                        for page in row.chunks_mut(PAGE_VALUES) {
                            page[0] = 1.0;
                        }
                        black_box(&row);
                    });
                });
            });
        }
    }
    group.finish();
}

/// Measures kernel calls from 64 samples of each channel to the whole segment,
/// to show the effect of the processor caches.
fn cache_fit(c: &mut Criterion) {
    const FEW_FRAMES: usize = 153_600;
    let recording = noise(CHANNELS, FEW_FRAMES);
    let view = shared(&recording, CHANNELS);
    let whole = spec(HIGHPASS, 4, 0, Direction::ForwardBackward);
    let mut group = c.benchmark_group("cache_fit");
    group
        .sample_size(10)
        .measurement_time(Duration::from_secs(2))
        .throughput(Throughput::Elements(recording.len() as u64));
    for (workers, mask) in [(1, own_cores(1)), (5, own_cores(5))] {
        pin(mask);
        for block in [64, 256, 1024, 4096, 16_384, 65_536, FEW_FRAMES] {
            group.bench_function(BenchmarkId::new(format!("workers_{workers}"), block), |b| {
                b.iter(|| engine(&view, &whole, workers, block));
            });
        }
    }
    pin(ALL);
    group.finish();
}

/// Measures the cost of starting threads in each call, building a thread pool in
/// each call and keeping one pool.
fn pools(c: &mut Criterion) {
    const TASKS: usize = 32;
    let done = AtomicUsize::new(0);
    let held = rayon::ThreadPoolBuilder::new()
        .num_threads(10)
        .build()
        .unwrap();
    let mut group = c.benchmark_group("pool_overhead");
    group
        .sample_size(20)
        .measurement_time(Duration::from_secs(1));
    let task = |_: usize| {
        done.fetch_add(1, Ordering::Relaxed);
    };
    group.bench_function("threads_started_per_call", |b| {
        b.iter(|| over_threads(10, TASKS, task));
    });
    group.bench_function("rayon_pool_per_call", |b| {
        b.iter(|| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(10)
                .build()
                .unwrap();
            pool.install(|| {
                use rayon::prelude::*;
                (0..TASKS).into_par_iter().for_each(task);
            });
        });
    });
    group.bench_function("rayon_pool_held", |b| {
        b.iter(|| {
            held.install(|| {
                use rayon::prelude::*;
                (0..TASKS).into_par_iter().for_each(task);
            });
        });
    });
    group.finish();
}

/// Compares a low-pass on noise, on zeros and on a burst before zeros.
///
/// After the burst, the filter state decays into subnormal numbers.
fn subnormal(c: &mut Criterion) {
    const FEW: usize = 4;
    const LONG: usize = 1 << 20;
    let lowpass = spec(Band::Lowpass { cutoff_hz: 40.0 }, 4, 0, Direction::Forward);
    let noisy = noise(FEW, LONG);
    let silent = vec![0.0; FEW * LONG];
    let mut burst = silent.clone();
    for row in burst.chunks_mut(LONG) {
        row[..1000].copy_from_slice(&noisy[..1000]);
    }
    let filtered = dsplib_filter::iir_segment(
        Planar::new(&burst, FEW).unwrap(),
        &lowpass,
        &AtomicBool::new(false),
    )
    .unwrap();
    let subnormals = filtered
        .samples()
        .iter()
        .filter(|value| value.is_subnormal())
        .count();
    eprintln!(
        "burst then zeros: {subnormals} of {} outputs are subnormal",
        filtered.samples().len()
    );
    let mut group = c.benchmark_group("subnormal");
    group
        .sample_size(10)
        .measurement_time(Duration::from_secs(2))
        .throughput(Throughput::Elements((FEW * LONG) as u64));
    for (name, input) in [
        ("noise", &noisy),
        ("zeros", &silent),
        ("burst_then_zeros", &burst),
    ] {
        let view = shared(input, FEW);
        group.bench_function(name, |b| {
            b.iter(|| engine(&view, &lowpass, 1, KERNEL_BLOCK));
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    affinity,
    one_pass,
    stage_curves,
    pinned_curves,
    cache_fit,
    pools,
    subnormal
);
criterion_main!(benches);
