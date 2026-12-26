// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Time-frequency transforms against references from SciPy and wavelib.

#![cfg(all(feature = "spectrum", feature = "time-frequency"))]

mod common;
#[cfg(any(feature = "cuda", feature = "opencl"))]
#[path = "common/gpu.rs"]
mod gpu;
#[path = "common/test_data.rs"]
mod test_data;

use dsplib::{
    Average, CwtBoundary, CwtNormalization, CwtOptions, CwtPlan, Detrend, DspError,
    MemoryTimeFrequencySink, Planar, PlanarBuf, Sampling, Scaling, Sides, SpectrumOptions,
    StftBoundary, StftFrameTime, StftOptions, StftPlan, TimeFrequencyExecution,
    TimeFrequencyLimits, WaveletFamily, Window, welch,
};
use dsplib::{SampleWindow, read_window_aligned};
use serde::Deserialize;
use std::sync::atomic::AtomicBool;

#[derive(Deserialize)]
struct CwtReference {
    cwt: Vec<CwtCase>,
}

#[derive(Deserialize)]
struct StftReference {
    stft: Vec<StftCase>,
}

fn cwt_cases() -> &'static [CwtCase] {
    static CASES: std::sync::LazyLock<Vec<CwtCase>> = std::sync::LazyLock::new(|| {
        let reference: CwtReference = test_data::json("time_frequency/cwt/reference.json");
        assert_eq!(reference.cwt.len(), 90);
        reference.cwt
    });
    &CASES
}

#[derive(Deserialize)]
struct CwtCase {
    wavelet: WaveletFamily,
    options: CwtOptions,
    interior: Vec<[usize; 2]>,
    real: Vec<f64>,
    imag: Vec<f64>,
}
#[derive(Deserialize)]
struct StftCase {
    options: StftOptions,
    frequencies: Vec<f64>,
    times: Vec<f64>,
    real: Vec<f64>,
    imag: Vec<f64>,
}

fn recorded_samples() -> PlanarBuf {
    let mut source = test_data::open_samples().expect("open the decoded recording");
    let samples = read_window_aligned(
        &mut source,
        &SampleWindow {
            channels: vec![0, 1, 2],
            start_sample: 0,
            sample_count: 1000,
        },
    )
    .expect("read the first 1000 samples")
    .samples;
    PlanarBuf::new(samples, 3).expect("three recorded channels")
}

fn limits() -> TimeFrequencyLimits {
    // These limits fit the recorded window of this test.
    TimeFrequencyLimits {
        max_samples: 1000,
        max_channels: 3,
        max_frequencies: 200,
        max_times: 1000,
        max_fft_samples: 2000,
        max_wavelet_order: 20,
        max_output_bytes: 10_000_000,
        max_buffer_bytes: 10_000_000,
    }
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-10 * (1.0 + expected.abs()),
        "actual={actual:e}, expected={expected:e}"
    );
}

#[cfg(any(feature = "cuda", feature = "opencl"))]
fn compare_gpu_case(
    plan: &CwtPlan,
    input: Planar<'_>,
    case: &CwtCase,
    cancel: &AtomicBool,
    mut execute: impl FnMut(&mut MemoryTimeFrequencySink),
) -> (u128, u128) {
    let mut sink = MemoryTimeFrequencySink::new(10_000_000, 127).unwrap();
    execute(&mut sink);
    let result = sink.into_result().unwrap();
    assert_eq!(result.coefficients.len(), case.real.len());
    assert_eq!(case.real.len(), case.imag.len());
    for ((actual, real), imag) in result.coefficients.iter().zip(&case.real).zip(&case.imag) {
        close(actual.re, *real);
        close(actual.im, *imag);
    }
    let mut cpu = plan.stream_executor();
    let cpu_start = std::time::Instant::now();
    for _ in 0..10 {
        let mut sink = MemoryTimeFrequencySink::new(10_000_000, 127).unwrap();
        cpu.transform_to(input, &mut sink, cancel).unwrap();
        std::hint::black_box(sink.into_result().unwrap());
    }
    let cpu_us = cpu_start.elapsed().as_micros();
    let gpu_start = std::time::Instant::now();
    for _ in 0..10 {
        let mut sink = MemoryTimeFrequencySink::new(10_000_000, 127).unwrap();
        execute(&mut sink);
        std::hint::black_box(sink.into_result().unwrap());
    }
    (cpu_us, gpu_start.elapsed().as_micros())
}

#[cfg(feature = "opencl")]
#[test]
fn opencl_fp64_cwt_matches_reference_on_a_recording() {
    use dsplib::{OpenClCwtOptions, opencl_devices};
    let uuid = gpu::uuid("DSPLIB_OPENCL_UUID");
    let devices = opencl_devices(16, 16).unwrap();
    // Log device capabilities and plan sizes without persistent device identifiers.
    for device in &devices {
        println!(
            "OPENCL_DEVICE {}",
            serde_json::json!({
                "platform_index": device.platform_index,
                "device_index": device.device_index,
                "name": device.name,
                "global_bytes": device.global_bytes,
                "max_allocation_bytes": device.max_allocation_bytes,
            })
        );
    }
    let device = devices
        .iter()
        .find(|device| device.uuid == uuid)
        .expect("no OpenCL device has the UUID in DSPLIB_OPENCL_UUID");
    let options = OpenClCwtOptions {
        platform_index: device.platform_index,
        device_index: device.device_index,
        expected_device_uuid: uuid,
        batch_scales: 2,
        threads_per_group: 128,
        max_device_bytes: 64 * 1024 * 1024,
        max_device_buffers: 64,
        max_host_bytes: 64 * 1024 * 1024,
        pipeline: dsplib::GpuCwtPipelineOptions {
            channel_batch: 3,
            in_flight_batches: 3,
            resident_response_scales: 3,
        },
    };
    let input = recorded_samples();
    let cancel = AtomicBool::new(false);
    for (index, case) in cwt_cases().iter().enumerate() {
        let plan = CwtPlan::new(1000, 3, &case.options, case.wavelet, &limits(), &cancel).unwrap();
        let construction = std::time::Instant::now();
        let mut gpu = plan.opencl_executor(&options).unwrap();
        let construction_us = construction.elapsed().as_micros();
        let info = gpu.info();
        println!(
            "OPENCL_PLAN {}",
            serde_json::json!({
                "name": info.name,
                "batch_scales": info.batch_scales,
                "device_allocation_total_bytes": info.device_allocation_total_bytes,
                "numeric_host_bytes": info.numeric_host_bytes,
                "pipeline": info.pipeline,
            })
        );
        let (cpu_us, gpu_us) = compare_gpu_case(&plan, input.view(), case, &cancel, |sink| {
            gpu.transform_to(input.view(), sink, &cancel).unwrap()
        });
        assert_eq!(gpu.statistics().response_upload_bytes, 0);
        assert_eq!(gpu.statistics().channel_batches, 1);
        assert_eq!(gpu.statistics().peak_in_flight_batches, 2);
        gpu.prepare_input(input.view(), &cancel).unwrap();
        compare_gpu_case(&plan, input.view(), case, &cancel, |sink| {
            gpu.transform_prepared_to(sink, &cancel).unwrap()
        });
        assert_eq!(gpu.statistics().input_upload_bytes, 0);
        assert_eq!(gpu.statistics().response_upload_bytes, 0);
        println!(
            "OPENCL_COMPARISON {}",
            serde_json::json!({"case":index, "iterations":10,
            "channels":3, "samples":1000, "frequencies":case.options.frequencies_hz.len(),
            "cpu_workers":1, "construction_us":construction_us, "cpu_total_us":cpu_us,
            "gpu_total_us":gpu_us, "includes":"allocation, compute, transfers, memory sink writes; warm executors"})
        );
        gpu.close().unwrap();
        let mut windowed_options = options.clone();
        windowed_options.pipeline.channel_batch = 2;
        windowed_options.pipeline.in_flight_batches = 2;
        windowed_options.pipeline.resident_response_scales = 2;
        let mut windowed = plan.opencl_executor(&windowed_options).unwrap();
        compare_gpu_case(&plan, input.view(), case, &cancel, |sink| {
            windowed.transform_to(input.view(), sink, &cancel).unwrap()
        });
        assert_eq!(windowed.statistics().channel_batches, 2);
        assert_eq!(windowed.statistics().fft_batches, 4);
        assert_eq!(windowed.statistics().peak_in_flight_batches, 2);
        assert_eq!(
            windowed.statistics().response_upload_bytes,
            4 * 2 * case.options.fft_samples as u64 * 16
        );
        windowed.close().unwrap();
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_fp64_cwt_matches_reference_on_a_recording() {
    use cudarc::driver::CudaContext;
    use dsplib::CudaCwtOptions;
    let expected_uuid = gpu::uuid("DSPLIB_CUDA_UUID");
    let count = CudaContext::device_count().unwrap();
    let mut selected = None;
    for ordinal in 0..count as usize {
        let device = CudaContext::new(ordinal).unwrap();
        let uuid = device.uuid().unwrap().bytes.map(|b| b as u8);
        let name = device.name().unwrap();
        println!("CUDA_DEVICE ordinal={ordinal} name={name}");
        if uuid == expected_uuid {
            selected = Some(ordinal);
        }
    }
    let options = CudaCwtOptions {
        device_ordinal: selected.expect("no CUDA device has the UUID in DSPLIB_CUDA_UUID"),
        expected_device_uuid: Some(expected_uuid),
        batch_scales: 2,
        threads_per_block: 128,
        max_device_bytes: 64 * 1024 * 1024,
        max_host_bytes: 64 * 1024 * 1024,
        pipeline: dsplib::GpuCwtPipelineOptions {
            channel_batch: 3,
            in_flight_batches: 3,
            resident_response_scales: 3,
        },
    };
    let input = recorded_samples();
    let cancel = AtomicBool::new(false);
    for (index, case) in cwt_cases().iter().enumerate() {
        let plan = CwtPlan::new(1000, 3, &case.options, case.wavelet, &limits(), &cancel).unwrap();
        let construction = std::time::Instant::now();
        let mut gpu = plan.cuda_executor(&options).unwrap();
        let construction_us = construction.elapsed().as_micros();
        let info = gpu.info();
        println!(
            "CUDA_PLAN {}",
            serde_json::json!({
                "name": info.name,
                "batch_scales": info.batch_scales,
                "numeric_device_bytes": info.numeric_device_bytes,
                "numeric_host_bytes": info.numeric_host_bytes,
                "fft_workspace_bytes": info.fft_workspace_bytes,
                "cufft_version": info.cufft_version,
                "pipeline": info.pipeline,
            })
        );
        let (cpu_us, gpu_us) = compare_gpu_case(&plan, input.view(), case, &cancel, |sink| {
            gpu.transform_to(input.view(), sink, &cancel).unwrap()
        });
        assert_eq!(gpu.statistics().response_upload_bytes, 0);
        assert_eq!(gpu.statistics().channel_batches, 1);
        assert_eq!(gpu.statistics().peak_in_flight_batches, 2);
        gpu.prepare_input(input.view(), &cancel).unwrap();
        compare_gpu_case(&plan, input.view(), case, &cancel, |sink| {
            gpu.transform_prepared_to(sink, &cancel).unwrap()
        });
        assert_eq!(gpu.statistics().input_upload_bytes, 0);
        assert_eq!(gpu.statistics().response_upload_bytes, 0);
        println!(
            "CUDA_COMPARISON {}",
            serde_json::json!({
                "case": index, "iterations": 10, "channels": 3, "samples": 1000,
                "frequencies": case.options.frequencies_hz.len(), "cpu_workers": 1,
                "construction_us": construction_us, "cpu_total_us": cpu_us,
                "gpu_total_us": gpu_us,
                "includes": "allocation, compute, transfers, memory sink writes; warm executors"
            })
        );
        gpu.close().unwrap();
        let mut windowed_options = options.clone();
        windowed_options.pipeline.channel_batch = 2;
        windowed_options.pipeline.in_flight_batches = 2;
        windowed_options.pipeline.resident_response_scales = 2;
        let mut windowed = plan.cuda_executor(&windowed_options).unwrap();
        compare_gpu_case(&plan, input.view(), case, &cancel, |sink| {
            windowed.transform_to(input.view(), sink, &cancel).unwrap()
        });
        assert_eq!(windowed.statistics().channel_batches, 2);
        assert_eq!(windowed.statistics().fft_batches, 4);
        assert_eq!(windowed.statistics().peak_in_flight_batches, 2);
        assert_eq!(
            windowed.statistics().response_upload_bytes,
            4 * 2 * case.options.fft_samples as u64 * 16
        );
        windowed.close().unwrap();
    }
}

#[derive(Deserialize)]
struct ClassicalOracle {
    cases: Vec<ClassicalCase>,
}
#[derive(Deserialize)]
struct ClassicalCase {
    samples: usize,
    wavelet: WaveletFamily,
    periods: Vec<f64>,
    boundary: Vec<f64>,
}

#[test]
fn classical_coi_matches_reference_on_a_recording() {
    let input = recorded_samples();
    let oracle: ClassicalOracle = test_data::json("time_frequency/cwt/cone_of_influence.json");
    assert_eq!(oracle.cases.len(), 14);
    let cancel = AtomicBool::new(false);
    for case in oracle.cases {
        for boundary in [
            CwtBoundary::Periodic,
            CwtBoundary::Zero { pad_samples: 100 },
            CwtBoundary::OddReflect { pad_samples: 100 },
        ] {
            let options = CwtOptions {
                sample_rate_hz: 500.0,
                frequencies_hz: vec![8.0, 30.0, 90.0],
                normalization: CwtNormalization::PeakAmplitude,
                boundary,
                fft_samples: if matches!(boundary, CwtBoundary::Periodic) {
                    case.samples
                } else {
                    2000
                },
                edge_energy_fraction: 0.01,
            };
            let plan =
                CwtPlan::new(case.samples, 1, &options, case.wavelet, &limits(), &cancel).unwrap();
            let result = plan
                .transform(
                    Planar::new(&input.channel(0)[..case.samples], 1).unwrap(),
                    &cancel,
                )
                .unwrap();
            assert_eq!(result.times_seconds.len(), case.samples);
            let coi = plan.classical_coi().unwrap();
            for (actual, expected) in coi.periods_seconds.iter().zip(&case.periods) {
                close(*actual, *expected);
            }
            for (actual, expected) in coi.boundary_period_seconds.iter().zip(&case.boundary) {
                close(*actual, *expected);
            }
            assert_eq!(coi.boundary_period_seconds.len(), case.samples);
            for (f, range) in coi.interior_times.iter().enumerate() {
                for i in 0..case.samples {
                    let distance = i.min(case.samples - 1 - i) as f64 / 500.0;
                    assert_eq!(range.contains(&i), distance >= coi.widths_seconds[f]);
                    assert_eq!(range.contains(&i), case.periods[f] <= case.boundary[i]);
                }
            }
            if let WaveletFamily::GaussianDerivative { order: 2 } = case.wavelet {
                let alias = CwtPlan::new(
                    case.samples,
                    1,
                    &options,
                    WaveletFamily::MexicanHat,
                    &limits(),
                    &cancel,
                )
                .unwrap();
                assert_eq!(coi, alias.classical_coi().unwrap());
            }
        }
    }
    let options = CwtOptions {
        sample_rate_hz: 500.0,
        frequencies_hz: vec![0.5, 8.0, 90.0],
        normalization: CwtNormalization::UnitEnergy,
        boundary: CwtBoundary::Periodic,
        fft_samples: 1000,
        edge_energy_fraction: 0.01,
    };
    let morlet = WaveletFamily::AnalyticMorlet { omega0: 6.0 };
    let plan = CwtPlan::new(1000, 1, &options, morlet, &limits(), &cancel).unwrap();
    assert!(plan.classical_coi().unwrap().interior_times[0].is_empty());
    let custom = CwtPlan::with_wavelet(1000, 1, &options, &morlet, &limits(), &cancel).unwrap();
    assert!(custom.classical_coi().is_err());
    // Table 1 of Torrence and Compo (1998) gives no constant for these wavelets. They must not
    // take the Gaussian-derivative value.
    for family in [
        WaveletFamily::GeneralizedMorse {
            beta: 20.0,
            gamma: 3.0,
        },
        WaveletFamily::AnalyticGaussianDerivative { order: 2 },
        WaveletFamily::Bump {
            omega0: 5.0,
            bandwidth: 1.0,
        },
        WaveletFamily::Shannon {
            omega0: 5.0,
            bandwidth: 2.0,
        },
        WaveletFamily::FrequencyBSpline {
            order: 3,
            omega0: 5.0,
            bandwidth: 2.0,
        },
    ] {
        // These frequencies put the passband of every wavelet on the FFT grid.
        let mut supported_grid = options.clone();
        supported_grid.frequencies_hz = vec![8.0, 30.0, 90.0];
        let plan = CwtPlan::new(1000, 1, &supported_grid, family, &limits(), &cancel).unwrap();
        assert!(plan.classical_coi().is_err());
    }
}

#[test]
fn cwt_stft_and_welch_match_reference_on_a_recording() {
    let input = recorded_samples();
    let cancel = AtomicBool::new(false);
    for case in cwt_cases() {
        let plan = CwtPlan::new(1000, 3, &case.options, case.wavelet, &limits(), &cancel).unwrap();
        assert_eq!(plan.builtin_wavelet(), Some(case.wavelet));
        let actual = plan.transform(input.view(), &cancel).unwrap();
        let mut streamed = MemoryTimeFrequencySink::new(limits().max_output_bytes, 127).unwrap();
        plan.stream_executor()
            .transform_to(input.view(), &mut streamed, &cancel)
            .unwrap();
        assert_eq!(actual, streamed.into_result().unwrap());
        let regenerated = CwtPlan::new_streaming_with_storage(
            1000,
            3,
            &case.options,
            case.wavelet,
            &limits(),
            &cancel,
            dsplib::CwtResponseStorage::Regenerate,
        )
        .unwrap();
        let mut compact = MemoryTimeFrequencySink::new(10_000_000, 127).unwrap();
        regenerated
            .stream_executor()
            .transform_to(input.view(), &mut compact, &cancel)
            .unwrap();
        assert_eq!(actual, compact.into_result().unwrap());
        let mut parallel = regenerated
            .parallel_stream_executor(&TimeFrequencyExecution {
                workers: 3,
                worker_stack_bytes: 262_144,
            })
            .unwrap();
        let mut streamed = MemoryTimeFrequencySink::new(10_000_000, 127).unwrap();
        parallel
            .transform_to(input.view(), &mut streamed, &cancel)
            .unwrap();
        assert_eq!(actual, streamed.into_result().unwrap());
        for workers in [1, 2, 3] {
            let mut regenerated_dense = regenerated
                .executor(&TimeFrequencyExecution {
                    workers,
                    worker_stack_bytes: 262_144,
                })
                .unwrap();
            assert_eq!(
                &actual,
                regenerated_dense.transform(input.view(), &cancel).unwrap()
            );
            let mut executor = plan
                .executor(&TimeFrequencyExecution {
                    workers,
                    worker_stack_bytes: 262_144,
                })
                .unwrap();
            for _ in 0..2 {
                assert_eq!(&actual, executor.transform(input.view(), &cancel).unwrap());
            }
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            assert!(matches!(
                executor.transform(input.view(), &cancel),
                Err(DspError::Cancelled)
            ));
            cancel.store(false, std::sync::atomic::Ordering::Relaxed);
            assert!(
                executor
                    .transform(Planar::new(&input.samples()[..2997], 3).unwrap(), &cancel,)
                    .is_err()
            );
            assert_eq!(&actual, executor.transform(input.view(), &cancel).unwrap());
        }
        assert_eq!(
            actual.interior_times,
            case.interior.iter().map(|p| p[0]..p[1]).collect::<Vec<_>>(),
            "wavelet {:?}, options {:?}",
            case.wavelet,
            case.options
        );
        assert_eq!(actual.coefficients.len(), case.real.len());
        assert_eq!(case.real.len(), case.imag.len());
        for ((value, &re), &im) in actual.coefficients.iter().zip(&case.real).zip(&case.imag) {
            close(value.re, re);
            close(value.im, im);
        }
        assert_eq!(actual, plan.transform(input.view(), &cancel).unwrap());
        assert!(actual.row(3, 0).is_none());
        for range in &actual.interior_times {
            assert!(range.start <= range.end && range.end <= 1000);
        }
    }
    let oracle: StftReference = test_data::json("time_frequency/stft/reference.json");
    assert_eq!(oracle.stft.len(), 4);
    for case in oracle.stft {
        let plan = StftPlan::new(1000, 3, &case.options, &limits()).unwrap();
        let actual = plan.transform(input.view(), &cancel).unwrap();
        for tile_frames in [1, 7, 1000] {
            let mut streamed =
                MemoryTimeFrequencySink::new(limits().max_output_bytes, tile_frames).unwrap();
            plan.stream_executor(tile_frames)
                .unwrap()
                .transform_to(input.view(), &mut streamed, &cancel)
                .unwrap();
            assert_eq!(actual, streamed.into_result().unwrap());
        }
        for workers in [1, 2, 3] {
            let mut executor = plan
                .executor(&TimeFrequencyExecution {
                    workers,
                    worker_stack_bytes: 262_144,
                })
                .unwrap();
            for _ in 0..2 {
                assert_eq!(&actual, executor.transform(input.view(), &cancel).unwrap());
            }
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            assert!(matches!(
                executor.transform(input.view(), &cancel),
                Err(DspError::Cancelled)
            ));
            cancel.store(false, std::sync::atomic::Ordering::Relaxed);
            assert!(
                executor
                    .transform(Planar::new(&input.samples()[..2997], 3).unwrap(), &cancel,)
                    .is_err()
            );
            assert_eq!(&actual, executor.transform(input.view(), &cancel).unwrap());
        }
        assert_eq!(actual.coefficients.len(), case.real.len());
        assert_eq!(actual.times_seconds.len(), case.times.len());
        assert_eq!(actual.frequencies_hz.len(), case.frequencies.len());
        for (a, b) in actual.frequencies_hz.iter().zip(case.frequencies) {
            close(*a, b);
        }
        let centered = StftPlan::new(
            1000,
            3,
            &StftOptions {
                frame_time: StftFrameTime::WindowCenter,
                ..case.options.clone()
            },
            &limits(),
        )
        .unwrap()
        .metadata();
        assert_eq!(centered.times.count, case.times.len());
        for (frame, (a, b)) in actual.times_seconds.iter().zip(&case.times).enumerate() {
            close(*a, *b);
            // `WindowCenter` is half a sample before SciPy's time.
            let center = (frame as f64 * centered.times.hop_samples as f64
                + centered.times.first_sample)
                / centered.times.sample_rate_hz;
            close(center, b - 0.5 / case.options.sample_rate_hz);
        }
        for ((value, re), im) in actual.coefficients.iter().zip(case.real).zip(case.imag) {
            close(value.re, re);
            close(value.im, im);
        }
        let o = &case.options;
        let spectrum_options = SpectrumOptions {
            rate: o.sample_rate_hz,
            segment: o.window_samples,
            overlap: o.window_samples - o.hop_samples,
            window: o.window,
            window_sampling: Sampling::Periodic,
            detrend: o.detrend,
            scaling: o.scaling,
            average: Average::Mean,
            padded_length: Some(o.fft_samples),
            sides: Sides::OneSided,
            frequency_range: None,
        };
        for channel in 0..3 {
            let spectrum = welch(input.channel(channel), &spectrum_options).unwrap();
            for (bin, expected) in spectrum.power.iter().enumerate() {
                let row = actual.row(channel, bin).unwrap();
                let multiplier =
                    if bin == 0 || (o.fft_samples.is_multiple_of(2) && bin == o.fft_samples / 2) {
                        1.0
                    } else {
                        2.0
                    };
                close(
                    row.iter().map(|v| v.norm_sqr()).sum::<f64>() / row.len() as f64 * multiplier,
                    *expected,
                );
            }
        }
    }
}

#[test]
fn bounds_cancellation_padding_and_custom_wavelets_on_a_recording() {
    let input = recorded_samples();
    let options = CwtOptions {
        sample_rate_hz: 500.,
        frequencies_hz: vec![8., 30., 90.],
        normalization: CwtNormalization::PeakAmplitude,
        boundary: CwtBoundary::Periodic,
        fft_samples: 1000,
        edge_energy_fraction: 0.01,
    };
    let wavelet = WaveletFamily::GeneralizedMorse {
        beta: 20.,
        gamma: 3.,
    };
    let cancel = AtomicBool::new(false);
    let plan = CwtPlan::new(1000, 3, &options, wavelet, &limits(), &cancel).unwrap();
    let custom = CwtPlan::with_wavelet(1000, 3, &options, &wavelet, &limits(), &cancel).unwrap();
    assert!(
        plan.executor(&TimeFrequencyExecution {
            workers: 0,
            worker_stack_bytes: 262_144
        })
        .is_err()
    );
    if dsplib::resolved_workers(2, 3) > 1 {
        assert!(
            plan.executor(&TimeFrequencyExecution {
                workers: 2,
                worker_stack_bytes: 0
            })
            .is_err()
        );
    }
    assert_eq!(custom.builtin_wavelet(), None);
    assert_eq!(custom.wavelet_name(), "generalized_morse");
    assert_eq!(
        plan.transform(input.view(), &cancel).unwrap(),
        custom.transform(input.view(), &cancel).unwrap()
    );
    let mut custom_output = MemoryTimeFrequencySink::new(limits().max_output_bytes, 127).unwrap();
    custom
        .parallel_stream_executor(&TimeFrequencyExecution {
            workers: 2,
            worker_stack_bytes: 262_144,
        })
        .unwrap()
        .transform_to(input.view(), &mut custom_output, &cancel)
        .unwrap();
    assert_eq!(
        custom_output.into_result().unwrap(),
        custom.transform(input.view(), &cancel).unwrap()
    );
    assert!(matches!(
        plan.transform(input.view(), &AtomicBool::new(true)),
        Err(DspError::Cancelled)
    ));
    assert!(matches!(
        CwtPlan::new(
            1000,
            3,
            &options,
            wavelet,
            &limits(),
            &AtomicBool::new(true)
        ),
        Err(DspError::Cancelled)
    ));
    assert!(
        plan.transform(Planar::new(&input.samples()[..2997], 3).unwrap(), &cancel)
            .is_err()
    );
    let mut nonfinite = input.clone();
    nonfinite.samples_mut()[20] = f64::NAN;
    assert!(matches!(
        plan.transform(nonfinite.view(), &cancel),
        Err(DspError::NonFinite(_))
    ));
    let mut ceiling = limits();
    ceiling.max_wavelet_order = usize::MAX;
    assert!(CwtPlan::new(1000, 3, &options, wavelet, &ceiling, &cancel).is_ok());
    ceiling = limits();
    ceiling.max_output_bytes = 1;
    assert!(CwtPlan::new(1000, 3, &options, wavelet, &ceiling, &cancel).is_err());
    ceiling = limits();
    ceiling.max_buffer_bytes = 1;
    assert!(CwtPlan::new(1000, 3, &options, wavelet, &ceiling, &cancel).is_err());
    let mut bad = options.clone();
    bad.frequencies_hz = vec![30., 8.];
    assert!(CwtPlan::new(1000, 3, &bad, wavelet, &limits(), &cancel).is_err());
    bad = options.clone();
    bad.boundary = CwtBoundary::OddReflect { pad_samples: 1000 };
    assert!(CwtPlan::new(1000, 3, &bad, wavelet, &limits(), &cancel).is_err());
    for family in [
        WaveletFamily::Paul { order: 0 },
        WaveletFamily::FrequencyBSpline {
            order: 0,
            omega0: 5.,
            bandwidth: 2.,
        },
        WaveletFamily::GeneralizedMorse {
            beta: 0.,
            gamma: 3.,
        },
        WaveletFamily::Bump {
            omega0: 1.,
            bandwidth: 2.,
        },
    ] {
        assert!(CwtPlan::new(1000, 3, &options, family, &limits(), &cancel).is_err());
    }
    let stft_options = StftOptions {
        sample_rate_hz: 500.,
        window_samples: 128,
        hop_samples: 43,
        fft_samples: 256,
        window: Window::Hann,
        detrend: Detrend::Constant,
        scaling: Scaling::Density,
        frame_time: StftFrameTime::HalfWindow,
        boundary: StftBoundary::None,
        padded: false,
    };
    let stft = StftPlan::new(1000, 3, &stft_options, &limits()).unwrap();
    assert_eq!(
        stft.transform(input.view(), &cancel)
            .unwrap()
            .uncovered_tail_samples,
        12
    );
    assert!(matches!(
        stft.transform(input.view(), &AtomicBool::new(true)),
        Err(DspError::Cancelled)
    ));
    assert!(
        stft.transform(Planar::new(&input.samples()[..2997], 3).unwrap(), &cancel)
            .is_err()
    );
    assert!(StftPlan::new(1000, 3, &stft_options, &ceiling).is_err());
    let mut bad_stft = stft_options.clone();
    bad_stft.hop_samples = 0;
    assert!(StftPlan::new(1000, 3, &bad_stft, &limits()).is_err());
    bad_stft = stft_options.clone();
    bad_stft.fft_samples = 127;
    assert!(StftPlan::new(1000, 3, &bad_stft, &limits()).is_err());
}

#[test]
fn array_limits_do_not_change_the_results() {
    let input = recorded_samples();
    let cancel = AtomicBool::new(false);
    let one_sample_options = StftOptions {
        sample_rate_hz: 500.,
        window_samples: 1,
        hop_samples: 1,
        fft_samples: 1,
        window: Window::Rectangular,
        detrend: Detrend::None,
        scaling: Scaling::Spectrum,
        frame_time: StftFrameTime::HalfWindow,
        boundary: StftBoundary::None,
        padded: false,
    };
    let mut one_sample_limits = limits();
    let one_sample_fft = realfft::RealFftPlanner::<f64>::new().plan_fft_forward(1);
    one_sample_limits.max_buffer_bytes = (one_sample_fft.get_scratch_len() * 16).max(24) as u64;
    let one_sample = StftPlan::new(1, 1, &one_sample_options, &one_sample_limits).unwrap();
    close(
        one_sample
            .transform(Planar::new(&input.samples()[..1], 1).unwrap(), &cancel)
            .unwrap()
            .coefficients[0]
            .re,
        input.samples()[0],
    );
    let cwt_options = CwtOptions {
        sample_rate_hz: 500.,
        frequencies_hz: vec![8., 30., 90.],
        normalization: CwtNormalization::PeakAmplitude,
        boundary: CwtBoundary::Periodic,
        fft_samples: 1000,
        edge_energy_fraction: 0.01,
    };
    let wavelet = WaveletFamily::GeneralizedMorse {
        beta: 20.,
        gamma: 3.,
    };
    let baseline = CwtPlan::new(1000, 3, &cwt_options, wavelet, &limits(), &cancel)
        .unwrap()
        .transform(input.view(), &cancel)
        .unwrap();
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let scratch = planner
        .plan_fft_forward(1000)
        .get_inplace_scratch_len()
        .max(planner.plan_fft_inverse(1000).get_inplace_scratch_len());
    let mut ceiling = limits();
    ceiling.max_output_bytes = (baseline.coefficients.len() * 16) as u64;
    ceiling.max_buffer_bytes = (1000 * 16).max(scratch * 16) as u64;
    assert!(
        ceiling.max_output_bytes + (baseline.times_seconds.len() * 8) as u64
            > ceiling.max_output_bytes
    );
    assert!((1000 * 16 + 1000 * 8 + scratch * 16) as u64 > ceiling.max_buffer_bytes);
    let actual = CwtPlan::new(1000, 3, &cwt_options, wavelet, &ceiling, &cancel)
        .unwrap()
        .transform(input.view(), &cancel)
        .unwrap();
    assert_eq!(actual, baseline);
    let mut too_small = ceiling;
    too_small.max_output_bytes -= 1;
    assert!(CwtPlan::new(1000, 3, &cwt_options, wavelet, &too_small, &cancel).is_err());
    too_small = ceiling;
    too_small.max_buffer_bytes = 1000 * 16 - 1;
    assert!(CwtPlan::new(1000, 3, &cwt_options, wavelet, &too_small, &cancel).is_err());

    let stft_options = StftOptions {
        sample_rate_hz: 500.,
        window_samples: 128,
        hop_samples: 43,
        fft_samples: 256,
        window: Window::Hann,
        detrend: Detrend::Constant,
        scaling: Scaling::Density,
        frame_time: StftFrameTime::HalfWindow,
        boundary: StftBoundary::None,
        padded: false,
    };
    let baseline = StftPlan::new(1000, 3, &stft_options, &limits())
        .unwrap()
        .transform(input.view(), &cancel)
        .unwrap();
    let fft = realfft::RealFftPlanner::<f64>::new().plan_fft_forward(256);
    ceiling = limits();
    ceiling.max_output_bytes = (baseline.coefficients.len() * 16) as u64;
    ceiling.max_buffer_bytes = (129 * 16).max(fft.get_scratch_len() * 16) as u64;
    assert!(
        (128 * 8 + 256 * 8 + 129 * 16 + fft.get_scratch_len() * 16) as u64
            > ceiling.max_buffer_bytes
    );
    let actual = StftPlan::new(1000, 3, &stft_options, &ceiling)
        .unwrap()
        .transform(input.view(), &cancel)
        .unwrap();
    assert_eq!(actual, baseline);
    too_small = ceiling;
    too_small.max_output_bytes -= 1;
    assert!(StftPlan::new(1000, 3, &stft_options, &too_small).is_err());
    too_small = ceiling;
    too_small.max_buffer_bytes = 129 * 16 - 1;
    assert!(StftPlan::new(1000, 3, &stft_options, &too_small).is_err());
}
