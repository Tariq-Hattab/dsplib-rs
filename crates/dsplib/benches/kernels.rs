// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Measures the throughput of convolution, filtering, multitaper weighting and
//! resampling.
//!
//! The filters have an infinite (IIR) or a finite (FIR) impulse response.

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use dsplib::filter::iir::design::notch;
use dsplib::filter::iir::design::{Band, Family, IirDesign};
use dsplib::{
    BandRequest, BatchOptions, ContinuousSegment, Detrend, Direction, DspError, ExecutionOptions,
    FilterSpec, IirBlocks, IirStream, InitialConditions, MultitaperOptions, MultitaperPlan,
    Padding, PhaseMode, PlanarBuf, SampleBlock, SampleSource, SampleWindow, StoragePolicy,
    StreamResample, apply_fir, convolve_direct, convolve_fft, filter_segments, iir_segment,
    resample_stream,
};
use rayon::prelude::*;
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;

/// The sample rate of [`signal`], in hertz.
const RATE: f64 = 500.0;

/// Returns the worker count in the environment variable `DSPLIB_MAX_WORKERS`, else 10.
///
/// Only this benchmark program reads the variable. When it is set, the first call also limits the
/// workers of every later benchmark with [`dsplib::set_worker_ceiling`].
fn bench_workers() -> usize {
    static WORKERS: OnceLock<usize> = OnceLock::new();
    *WORKERS.get_or_init(|| {
        let Ok(value) = std::env::var("DSPLIB_MAX_WORKERS") else {
            return 10;
        };
        let ceiling: NonZeroUsize = value.parse().expect("a positive worker count");
        dsplib::set_worker_ceiling(ceiling).expect("the worker ceiling is already set");
        ceiling.get()
    })
}

/// Returns a linear drift plus tones at 10 and 50 Hz, sampled at [`RATE`].
///
/// `phase` shifts the 10 Hz tone. Some benchmarks take the samples as data at
/// 2048 Hz, where the tones lie at other frequencies.
fn signal(samples: usize, phase: f64) -> Vec<f64> {
    (0..samples)
        .map(|index| {
            let time = index as f64 / RATE;
            0.01 * index as f64
                + 30.0 * (std::f64::consts::TAU * 10.0 * time + phase).sin()
                + 4.0 * (std::f64::consts::TAU * 50.0 * time).cos()
        })
        .collect()
}

/// Compares direct and FFT convolution over signal and kernel lengths.
fn convolution(c: &mut Criterion) {
    let mut group = c.benchmark_group("convolve");
    group
        .warm_up_time(std::time::Duration::from_millis(500))
        .measurement_time(std::time::Duration::from_secs(1))
        .sample_size(20);
    for samples in [64, 256, 1_000, 4_000, 20_000, 200_000] {
        let input = signal(samples, 0.0);
        for taps in [4, 8, 12, 16, 20, 24, 32, 48, 64, 128] {
            let kernel: Vec<f64> = (0..taps).map(|i| 1.0 / (1.0 + i as f64)).collect();
            let id = format!("{samples}x{taps}");
            group.bench_with_input(BenchmarkId::new("direct", &id), &kernel, |b, kernel| {
                b.iter(|| convolve_direct(black_box(&input), black_box(kernel)).unwrap());
            });
            group.bench_with_input(BenchmarkId::new("fft", &id), &kernel, |b, kernel| {
                b.iter(|| convolve_fft(black_box(&input), black_box(kernel)).unwrap());
            });
        }
    }
    group.finish();
}

/// Measures one worker that filters 16 channels, by lane limit and block size.
///
/// A lane is one channel of a SIMD vector. The filter kernel handles at most 1,
/// 2, 4 or 8 lanes at a time.
fn lane_width(c: &mut Criterion) {
    const CHANNELS: usize = 16;
    const SAMPLES: usize = 20_000;
    let spec = FilterSpec {
        sections: IirDesign {
            family: Family::Butterworth,
            band: Band::Bandpass {
                low_hz: 1.0,
                high_hz: 40.0,
            },
            order: 4,
        }
        .sections(RATE)
        .unwrap(),
        padding: Padding::Even,
        pad_samples: 100,
        detrend: Detrend::None,
        initial_conditions: InitialConditions::SteadyState,
        direction: Direction::ForwardBackward,
    };
    let data: Vec<f64> = (0..CHANNELS)
        .flat_map(|channel| signal(SAMPLES, channel as f64))
        .collect();
    let segments: Vec<_> = (0..CHANNELS)
        .map(|channel| ContinuousSegment {
            channel,
            start_sample: 0,
            sample_count: SAMPLES,
        })
        .collect();
    let batch = BatchOptions {
        worker_stack_bytes: 1 << 21,
        workers: 1,
        max_segments: CHANNELS,
    };
    let open = || {
        Ok(Box::new(PlanarBuf::new(data.clone(), CHANNELS).unwrap())
            as Box<dyn SampleSource + Send>)
    };
    let mut group = c.benchmark_group("iir_lanes");
    for block_samples in [256, 4096] {
        for lanes in [1_usize, 2, 4, 8] {
            let execution = ExecutionOptions {
                storage: StoragePolicy::Memory,
                block_samples,
                max_sections: 32,
                max_block_bytes: 64 << 20,
                scratch_directory: std::env::temp_dir(),
                max_lanes: Some(lanes),
            };
            group.bench_function(
                BenchmarkId::new(format!("block_{block_samples}"), lanes),
                |b| {
                    b.iter(|| {
                        filter_segments(
                            open,
                            &segments,
                            &spec,
                            &execution,
                            &batch,
                            &AtomicBool::new(false),
                        )
                        .unwrap()
                    });
                },
            );
        }
    }
    group.finish();
}

/// Compares multitaper spectra with fixed and adaptive taper weights.
fn multitaper_weighting(c: &mut Criterion) {
    let input = signal(8192, 0.0);
    let mut group = c.benchmark_group("multitaper");
    for adaptive in [false, true] {
        let options = MultitaperOptions {
            adaptive,
            ..MultitaperOptions::new(RATE)
        };
        let plan = MultitaperPlan::new(input.len(), &options).unwrap();
        let name = if adaptive { "adaptive" } else { "plain" };
        group.bench_function(name, |b| {
            b.iter(|| plan.spectrum(black_box(&input)).unwrap());
        });
    }
    group.finish();
}

/// Measures [`resample_stream`] at 2048 Hz on 128 channels for 5 min and one channel for 10 min.
///
/// The 256 Hz case compares 1, 2 and 4 windows of read-ahead. To compare worker counts, run the
/// benchmark once for each value of `DSPLIB_MAX_WORKERS`.
fn streamed_resampling(c: &mut Criterion) {
    bench_workers();
    const CHANNELS: usize = 128;
    const FRAMES: usize = 5 * 122_880;
    let samples: Vec<f64> = (0..CHANNELS)
        .flat_map(|channel| signal(FRAMES, channel as f64))
        .collect();
    let block = PlanarBuf::new(samples, CHANNELS).unwrap();
    let channels: Vec<usize> = (0..CHANNELS).collect();
    let cancel = AtomicBool::new(false);
    let mut group = c.benchmark_group("resample_stream");
    group
        .sample_size(10)
        .throughput(Throughput::Elements((CHANNELS * FRAMES) as u64));
    for (output_rate, read_ahead) in [(256.0, 1), (256.0, 2), (256.0, 4), (500.0, 2), (1000.0, 2)] {
        let name = format!("2048_to_{output_rate}_read_ahead_{read_ahead}");
        group.bench_function(name, |b| {
            b.iter(|| {
                let mut source = block.view();
                resample_stream(
                    &mut source,
                    &channels,
                    &StreamResample {
                        input_rate_hz: 2048.0,
                        output_rate_hz: output_rate,
                        window: dsplib::Window::Kaiser { beta: 5.0 },
                        window_frames: 4_096,
                        read_ahead,
                        max_taps: dsplib::DEFAULT_FIR_TAP_LIMIT,
                    },
                    &cancel,
                    |_, window| {
                        black_box(window);
                        Ok(())
                    },
                )
                .unwrap()
            });
        });
    }
    // One channel of 10 minutes at 2048 Hz.
    let one = PlanarBuf::new(signal(2 * FRAMES, 0.0), 1).unwrap();
    group.throughput(Throughput::Elements(2 * FRAMES as u64));
    group.bench_function("one_channel_2048_to_256", |b| {
        b.iter(|| {
            let mut source = one.view();
            resample_stream(
                &mut source,
                &[0],
                &StreamResample {
                    input_rate_hz: 2048.0,
                    output_rate_hz: 256.0,
                    window: dsplib::Window::Kaiser { beta: 5.0 },
                    window_frames: 16_384,
                    read_ahead: 2,
                    max_taps: dsplib::DEFAULT_FIR_TAP_LIMIT,
                },
                &cancel,
                |_, window| {
                    black_box(window);
                    Ok(())
                },
            )
            .unwrap()
        });
    });
    group.finish();
}

/// A [`SampleSource`] over one recording in memory that all workers share.
///
/// A read copies only its window.
struct Shared(std::sync::Arc<PlanarBuf>);

impl SampleSource for Shared {
    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock, DspError> {
        self.0.view().read_window(window)
    }

    fn read_window_into(
        &mut self,
        window: &SampleWindow,
        samples: &mut Vec<f64>,
    ) -> Result<(), DspError> {
        self.0.view().read_window_into(window, samples)
    }

    fn channel_count(&self) -> usize {
        self.0.channels()
    }

    fn sample_count(&self) -> usize {
        self.0.frames()
    }
}

/// Measures filters on a recording of 128 channels, 5 minutes at 2048 Hz.
///
/// To compare worker counts, run the benchmark once for each value of `DSPLIB_MAX_WORKERS`.
///
/// # Cases
///
/// - A high-pass, a low-pass and a notch IIR filter, forward and backward over
///   all channels, on every worker.
/// - A 0.5 Hz FIR high-pass with a Hamming window, on one channel.
/// - The cases of [`iir_whole_recording`] on the same recording.
fn recording_filters(c: &mut Criterion) {
    bench_workers();
    const CHANNELS: usize = 128;
    const FRAMES: usize = 5 * 122_880;
    const RATE_HZ: f64 = 2048.0;
    let recording = std::sync::Arc::new(
        PlanarBuf::new(
            (0..CHANNELS)
                .flat_map(|channel| signal(FRAMES, channel as f64))
                .collect(),
            CHANNELS,
        )
        .unwrap(),
    );
    let segments: Vec<_> = (0..CHANNELS)
        .map(|channel| ContinuousSegment {
            channel,
            start_sample: 0,
            sample_count: FRAMES,
        })
        .collect();
    let design = |band| {
        IirDesign {
            family: Family::Butterworth,
            band,
            order: 4,
        }
        .sections(RATE_HZ)
        .unwrap()
    };
    let filters = [
        ("highpass_0.5", design(Band::Highpass { cutoff_hz: 0.5 })),
        ("lowpass_100", design(Band::Lowpass { cutoff_hz: 100.0 })),
        ("notch_60", vec![notch(60.0, 30.0, RATE_HZ).unwrap()]),
    ];
    let execution = ExecutionOptions {
        storage: StoragePolicy::Memory,
        block_samples: 16_384,
        max_sections: 32,
        max_block_bytes: 1 << 30,
        scratch_directory: std::env::temp_dir(),
        max_lanes: None,
    };
    let batch = BatchOptions {
        worker_stack_bytes: 1 << 21,
        workers: std::thread::available_parallelism().map_or(1, |count| count.get()),
        max_segments: CHANNELS,
    };
    let mut group = c.benchmark_group("recording_filters");
    group
        .sample_size(10)
        .throughput(Throughput::Elements((CHANNELS * FRAMES) as u64));
    for (name, sections) in filters {
        let spec = FilterSpec {
            sections,
            padding: Padding::Odd,
            pad_samples: 6_144,
            detrend: Detrend::None,
            initial_conditions: InitialConditions::SteadyState,
            direction: Direction::ForwardBackward,
        };
        group.bench_function(format!("iir_zero_phase_{name}"), |b| {
            b.iter(|| {
                filter_segments(
                    || Ok(Box::new(Shared(recording.clone())) as Box<dyn SampleSource + Send>),
                    &segments,
                    &spec,
                    &execution,
                    &batch,
                    &AtomicBool::new(false),
                )
                .unwrap()
            });
        });
    }
    let taps = BandRequest::highpass(0.5)
        .resolve(RATE_HZ)
        .unwrap()
        .coefficients()
        .unwrap();
    group.throughput(Throughput::Elements(FRAMES as u64));
    group.bench_function(
        format!("one_channel_fir_highpass_0.5_{}_taps", taps.len()),
        |b| b.iter(|| apply_fir(recording.channel(0), &taps, PhaseMode::Zero).unwrap()),
    );
    group.finish();
    iir_whole_recording(c, "iir_whole_recording", &recording);
}

/// Compares ways to run one forward and backward high-pass over a recording.
///
/// # Cases
///
/// - `in_memory`: one [`iir_segment`] call on the whole recording.
/// - `in_blocks`: an [`IirStream`] that computes at most 65,536 samples of each
///   channel at a time.
/// - `whole_range_reader_on_workers`: an [`IirStream`] that computes the whole
///   recording in one call. Several threads copy its input.
/// - `whole_range`, `limit_one_quarter` and `limit_one_sixteenth`: an
///   [`IirStream`] with a memory limit of all, a quarter or a sixteenth of the
///   recording's bytes.
fn iir_whole_recording(c: &mut Criterion, name: &str, recording: &PlanarBuf) {
    let spec = IirDesign {
        family: Family::Butterworth,
        band: Band::Highpass { cutoff_hz: 0.5 },
        order: 4,
    }
    .spec(2048.0, Padding::Odd, 6_144)
    .unwrap();
    let (channels, frames) = (recording.channels(), recording.frames());
    let cancel = AtomicBool::new(false);
    let mut group = c.benchmark_group(name);
    group
        .sample_size(10)
        .throughput(Throughput::Elements((channels * frames) as u64));
    group.bench_function("in_memory", |b| {
        b.iter(|| iir_segment(recording.view(), &spec, &cancel).unwrap());
    });
    group.bench_function("in_blocks", |b| {
        b.iter(|| {
            let mut stream = IirStream::new(&spec, channels, frames, IirBlocks::default()).unwrap();
            let mut read = |range: std::ops::Range<usize>, samples: &mut Vec<f64>| {
                samples.clear();
                samples.reserve(channels * range.len());
                for row in recording.rows() {
                    samples.extend_from_slice(&row[range.clone()]);
                }
                Ok(())
            };
            let mut start = 0;
            while start < frames {
                let outputs = stream.whole_blocks(start..(start + (1 << 16)).min(frames));
                start = outputs.end;
                black_box(stream.compute_range(outputs, &mut read, &cancel).unwrap());
            }
        });
    });
    let workers = bench_workers();
    let readers = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    group.bench_function("whole_range_reader_on_workers", |b| {
        b.iter(|| {
            let mut stream = IirStream::new(&spec, channels, frames, IirBlocks::default()).unwrap();
            let mut read = |range: std::ops::Range<usize>, samples: &mut Vec<f64>| {
                samples.clear();
                if range == (0..frames) {
                    readers.install(|| samples.par_extend(recording.samples().par_iter().copied()));
                } else {
                    for row in recording.rows() {
                        samples.extend_from_slice(&row[range.clone()]);
                    }
                }
                Ok(())
            };
            black_box(stream.compute_range(0..frames, &mut read, &cancel).unwrap());
        });
    });
    let segment_bytes = channels * frames * 8;
    for (row, memory_limit_bytes) in [
        ("whole_range", segment_bytes),
        ("limit_one_quarter", segment_bytes / 4),
        ("limit_one_sixteenth", segment_bytes / 16),
    ] {
        group.bench_function(row, |b| {
            b.iter(|| {
                let mut stream = IirStream::new(
                    &spec,
                    channels,
                    frames,
                    IirBlocks {
                        memory_limit_bytes,
                        ..IirBlocks::default()
                    },
                )
                .unwrap();
                let mut read = |range: std::ops::Range<usize>, samples: &mut Vec<f64>| {
                    samples.clear();
                    samples.reserve(channels * range.len());
                    for row in recording.rows() {
                        samples.extend_from_slice(&row[range.clone()]);
                    }
                    Ok(())
                };
                let mut start = 0;
                while start < frames {
                    let window = stream.window_frames();
                    let outputs = stream.whole_blocks(start..(start + window).min(frames));
                    start = outputs.end;
                    black_box(stream.compute_range(outputs, &mut read, &cancel).unwrap());
                }
            });
        });
    }
    group.finish();
}

/// Runs the cases of [`iir_whole_recording`] on 4 channels, one SIMD vector of
/// four `f64` values.
fn iir_few_channels(c: &mut Criterion) {
    let (channels, frames) = (4, 614_400);
    let rows: Vec<Vec<f64>> = (0..channels)
        .map(|channel| signal(frames, channel as f64))
        .collect();
    iir_whole_recording(
        c,
        "iir_whole_recording_4_channels",
        &PlanarBuf::from_rows(rows).unwrap(),
    );
}

criterion_group!(
    benches,
    convolution,
    lane_width,
    multitaper_weighting,
    streamed_resampling,
    recording_filters,
    iir_few_channels
);
criterion_main!(benches);
