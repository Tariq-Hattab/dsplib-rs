// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Measures large fast Fourier transforms (FFTs) of real-valued signals on several
//! threads, with a memory copy as the baseline.

use std::hint::black_box;
use std::sync::Barrier;
use std::time::{Duration, Instant};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use realfft::RealFftPlanner;
use rustfft::num_complex::Complex;

use dsplib_spectrum::{RealPowerPlan, Sampling, Window, tapered_transform};

const THREADS: [usize; 7] = [1, 2, 4, 6, 8, 10, 20];
const SIZES: [usize; 4] = [16_384, 65_536, 262_144, 1_048_576];
/// 8 MiB of `f64`.
const COPY_VALUES: usize = 1 << 20;

fn noise(length: usize) -> Vec<f64> {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// Returns the time `threads` threads take to run `iterations` transforms each.
///
/// Each thread has its own buffers. The clock starts when all buffers are ready.
fn concurrent_run(size: usize, threads: usize, iterations: u64) -> Duration {
    let forward = RealFftPlanner::<f64>::new().plan_fft_forward(size);
    let signal = noise(size);
    let (start, end) = (Barrier::new(threads + 1), Barrier::new(threads + 1));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut input = signal.clone();
                let mut output = vec![Complex::new(0.0, 0.0); size / 2 + 1];
                let mut scratch = forward.make_scratch_vec();
                forward
                    .process_with_scratch(&mut input, &mut output, &mut scratch)
                    .unwrap();
                start.wait();
                for _ in 0..iterations {
                    input.copy_from_slice(&signal);
                    forward
                        .process_with_scratch(&mut input, &mut output, &mut scratch)
                        .unwrap();
                    black_box(&output);
                }
                end.wait();
            });
        }
        start.wait();
        let clock = Instant::now();
        end.wait();
        clock.elapsed()
    })
}

/// Measures concurrent real-input transforms by size and thread count.
fn concurrent(c: &mut Criterion) {
    let mut group = c.benchmark_group("realfft_concurrent");
    group.sample_size(10);
    for size in SIZES {
        for threads in THREADS {
            group.throughput(Throughput::Elements((size * threads) as u64));
            group.bench_with_input(
                BenchmarkId::new(format!("n{size}"), threads),
                &threads,
                |bench, &threads| {
                    bench.iter_custom(|iterations| concurrent_run(size, threads, iterations));
                },
            );
        }
    }
    group.finish();
}

/// Returns the time `threads` threads take to copy their own 8 MiB buffer
/// `iterations` times.
///
/// A real-input transform of 1,048,576 points produces about 8 MiB of complex output.
fn copy_run(threads: usize, iterations: u64) -> Duration {
    let source = noise(COPY_VALUES);
    let (start, end) = (Barrier::new(threads + 1), Barrier::new(threads + 1));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let from = source.clone();
                let mut to = vec![0.0; COPY_VALUES];
                to.copy_from_slice(&from);
                start.wait();
                for _ in 0..iterations {
                    to.copy_from_slice(black_box(&from));
                    black_box(&to);
                }
                end.wait();
            });
        }
        start.wait();
        let clock = Instant::now();
        end.wait();
        clock.elapsed()
    })
}

/// Measures the memory traffic the threads can sustain. Each byte counts as one
/// read and one write.
fn copy(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_copy");
    group.sample_size(10);
    for threads in THREADS {
        group.throughput(Throughput::Bytes((2 * COPY_VALUES * 8 * threads) as u64));
        group.bench_with_input(
            BenchmarkId::new("8MiB", threads),
            &threads,
            |bench, &threads| bench.iter_custom(|iterations| copy_run(threads, iterations)),
        );
    }
    group.finish();
}

/// Samples in one Welch segment, 5 minutes at 2048 Hz. [`welch_run`] pads it to
/// 2^20 points.
const SEGMENT: usize = 614_400;

/// Returns the time `threads` threads take to add `iterations` Welch segments each.
///
/// With `fused`, [`RealPowerPlan`] does the work. Otherwise a `realfft` transform comes first and a
/// second pass squares its output. Each thread has its own spectrum.
fn welch_run(fused: bool, threads: usize, iterations: u64) -> Duration {
    let size = 1 << 20;
    let forward = RealFftPlanner::<f64>::new().plan_fft_forward(size);
    let plan = RealPowerPlan::new(size).unwrap();
    let signal = noise(SEGMENT);
    let taper = Window::HannWithoutZeroEnds
        .values(SEGMENT, Sampling::Symmetric)
        .unwrap();
    let (start, end) = (Barrier::new(threads + 1), Barrier::new(threads + 1));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut column = vec![0.0; size / 2 + 1];
                let mut input = vec![0.0; size];
                let mut output = vec![Complex::new(0.0, 0.0); size / 2 + 1];
                let mut buffers = plan.buffers();
                let mut add = |column: &mut [f64]| {
                    if fused {
                        plan.transform(&signal, &taper, &mut buffers, |bin, power| {
                            column[bin] += power;
                        })
                        .unwrap();
                    } else {
                        tapered_transform(
                            forward.as_ref(),
                            &signal,
                            &taper,
                            &mut input,
                            &mut output,
                        )
                        .unwrap();
                        for (slot, value) in column.iter_mut().zip(&output) {
                            *slot += value.norm_sqr();
                        }
                    }
                };
                add(&mut column);
                start.wait();
                for _ in 0..iterations {
                    add(&mut column);
                }
                black_box(&column);
                end.wait();
            });
        }
        start.wait();
        let clock = Instant::now();
        end.wait();
        clock.elapsed()
    })
}

/// Compares [`RealPowerPlan`] with a transform and a separate squaring pass.
fn welch_segment(c: &mut Criterion) {
    let mut group = c.benchmark_group("welch_segment");
    group.sample_size(10);
    for threads in [1, 10] {
        for (name, fused) in [("realfft", false), ("power", true)] {
            group.bench_with_input(
                BenchmarkId::new(name, threads),
                &threads,
                |bench, &threads| {
                    bench.iter_custom(|iterations| welch_run(fused, threads, iterations));
                },
            );
        }
    }
    group.finish();
}

criterion_group!(benches, concurrent, copy, welch_segment);
criterion_main!(benches);
