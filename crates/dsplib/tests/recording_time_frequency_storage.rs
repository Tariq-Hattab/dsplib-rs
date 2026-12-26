// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Storage of time-frequency coefficients of recorded samples.

#![cfg(all(feature = "time-frequency", feature = "arrow"))]

mod common;
#[cfg(any(feature = "cuda", feature = "opencl"))]
#[path = "common/gpu.rs"]
mod gpu;
#[path = "common/test_data.rs"]
mod test_data;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use dsplib::{
    ArrowTimeFrequencySink, ArrowTimeFrequencyStore, CoefficientCacheOptions, CwtBoundary,
    CwtNormalization, CwtOptions, CwtPlan, Detrend, DspError, MemoryTimeFrequencySink, PlanarBuf,
    Scaling, ScratchCompression, ScratchOptions, StftBoundary, StftFrameTime, StftOptions,
    StftPlan, TimeFrequencyLimits, TimeFrequencySink, WaveletFamily, Window,
};
use dsplib::{SampleWindow, read_window_aligned};
use num_complex::Complex;

fn scratch(name: &str, compression: ScratchCompression) -> ScratchOptions {
    ScratchOptions {
        directory: PathBuf::from(
            std::env::var_os("DSPLIB_ANALYSIS_SCRATCH")
                .expect("DSPLIB_ANALYSIS_SCRATCH must name a local scratch directory"),
        ),
        file_name: format!("{}-{name}.arrow", std::process::id()),
        protected_roots: vec![
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data"),
            test_data::root(),
        ],
        tile_times: 127,
        max_disk_bytes: 64 * 1024 * 1024,
        max_buffer_bytes: 8 * 1024 * 1024,
        max_metadata_bytes: 8 * 1024 * 1024,
        compression,
    }
}

fn limits() -> TimeFrequencyLimits {
    TimeFrequencyLimits {
        max_samples: 1000,
        max_channels: 32,
        max_frequencies: 256,
        max_times: 1000,
        max_fft_samples: 2048,
        max_wavelet_order: 20,
        max_output_bytes: 64 * 1024 * 1024,
        max_buffer_bytes: 8 * 1024 * 1024,
    }
}

fn cache() -> CoefficientCacheOptions {
    CoefficientCacheOptions {
        max_entries: 2,
        max_bytes: 2 * 127 * 16,
        ttl: Duration::from_secs(30),
    }
}

fn recorded_input() -> PlanarBuf {
    let samples = read_window_aligned(
        &mut test_data::open_samples().unwrap(),
        &SampleWindow {
            channels: (0..32).collect(),
            start_sample: 0,
            sample_count: 1000,
        },
    )
    .unwrap()
    .samples;
    PlanarBuf::new(samples, 32).unwrap()
}

#[cfg(any(feature = "cuda", feature = "opencl"))]
fn gpu_failure_recovery(
    name: &str,
    plan: &CwtPlan,
    input: dsplib::Planar<'_>,
    mut transform: impl FnMut(
        &mut dyn TimeFrequencySink,
        &AtomicBool,
    ) -> std::result::Result<(), DspError>,
) {
    let cancel = AtomicBool::new(false);
    let expected = plan.transform(input, &cancel).unwrap();
    let mut options = scratch(name, ScratchCompression::None);
    options.max_disk_bytes = 2048;
    let mut disk = ArrowTimeFrequencySink::new(options, plan.cache_key(input).unwrap()).unwrap();
    assert!(transform(&mut disk, &cancel).is_err());
    let receipt = disk.receipt().unwrap();
    assert!(!receipt.complete && receipt.bytes <= 2048);
    println!(
        "SCRATCH_RECEIPT {}",
        serde_json::to_string(&receipt).unwrap()
    );
    assert!(disk.into_store(cache()).is_err());
    let mut memory = MemoryTimeFrequencySink::new(64 * 1024 * 1024, 127).unwrap();
    cancel.store(true, Ordering::Relaxed);
    assert!(matches!(
        transform(&mut memory, &cancel),
        Err(DspError::Cancelled)
    ));
    assert!(memory.into_result().is_err());
    cancel.store(false, Ordering::Relaxed);
    let mut memory = MemoryTimeFrequencySink::new(64 * 1024 * 1024, 127).unwrap();
    transform(&mut memory, &cancel).unwrap();
    let actual = memory.into_result().unwrap();
    assert_eq!(actual.frequencies_hz, expected.frequencies_hz);
    assert_eq!(actual.times_seconds, expected.times_seconds);
    for (a, b) in actual.coefficients.iter().zip(&expected.coefficients) {
        assert!((a.re - b.re).abs() <= 2e-10 * (1.0 + b.re.abs()));
        assert!((a.im - b.im).abs() <= 2e-10 * (1.0 + b.im.abs()));
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_cwt_recovers_after_the_disk_limit_and_cancellation() {
    let input = recorded_input();
    let cancel = AtomicBool::new(false);
    let plan = CwtPlan::new(
        1000,
        32,
        &cwt(CwtBoundary::OddReflect { pad_samples: 120 }),
        WaveletFamily::AnalyticMorlet { omega0: 6.0 },
        &limits(),
        &cancel,
    )
    .unwrap();
    let uuid = gpu::uuid("DSPLIB_CUDA_UUID");
    let ordinal = (0..cudarc::driver::CudaContext::device_count().unwrap() as usize)
        .find(|&ordinal| {
            cudarc::driver::CudaContext::new(ordinal)
                .unwrap()
                .uuid()
                .unwrap()
                .bytes
                .map(|b| b as u8)
                == uuid
        })
        .unwrap();
    let options = dsplib::CudaCwtOptions {
        device_ordinal: ordinal,
        expected_device_uuid: Some(uuid),
        batch_scales: 2,
        threads_per_block: 128,
        max_device_bytes: 64 * 1024 * 1024,
        max_host_bytes: 64 * 1024 * 1024,
        pipeline: dsplib::GpuCwtPipelineOptions {
            channel_batch: 5,
            in_flight_batches: 3,
            resident_response_scales: 3,
        },
    };
    let mut gpu = plan.cuda_executor(&options).unwrap();
    gpu_failure_recovery(
        "cuda-ring-disk-failure",
        &plan,
        input.view(),
        |sink, cancel| gpu.transform_to(input.view(), sink, cancel),
    );
    assert_eq!(gpu.statistics().peak_in_flight_batches, 3);
    assert_eq!(gpu.statistics().channel_batches, 7);
    assert_eq!(gpu.statistics().response_upload_bytes, 0);
    gpu.close().unwrap();
}

#[cfg(feature = "opencl")]
#[test]
fn opencl_cwt_recovers_after_the_disk_limit_and_cancellation() {
    let input = recorded_input();
    let cancel = AtomicBool::new(false);
    let plan = CwtPlan::new(
        1000,
        32,
        &cwt(CwtBoundary::OddReflect { pad_samples: 120 }),
        WaveletFamily::AnalyticMorlet { omega0: 6.0 },
        &limits(),
        &cancel,
    )
    .unwrap();
    let uuid = gpu::uuid("DSPLIB_OPENCL_UUID");
    let device = dsplib::opencl_devices(16, 16)
        .unwrap()
        .into_iter()
        .find(|d| d.uuid == uuid)
        .unwrap();
    let options = dsplib::OpenClCwtOptions {
        platform_index: device.platform_index,
        device_index: device.device_index,
        expected_device_uuid: uuid,
        batch_scales: 2,
        threads_per_group: 128,
        max_device_bytes: 64 * 1024 * 1024,
        max_device_buffers: 64,
        max_host_bytes: 64 * 1024 * 1024,
        pipeline: dsplib::GpuCwtPipelineOptions {
            channel_batch: 5,
            in_flight_batches: 3,
            resident_response_scales: 3,
        },
    };
    let mut gpu = plan.opencl_executor(&options).unwrap();
    gpu_failure_recovery(
        "opencl-ring-disk-failure",
        &plan,
        input.view(),
        |sink, cancel| gpu.transform_to(input.view(), sink, cancel),
    );
    assert_eq!(gpu.statistics().peak_in_flight_batches, 3);
    assert_eq!(gpu.statistics().channel_batches, 7);
    assert_eq!(gpu.statistics().response_upload_bytes, 0);
    gpu.close().unwrap();
}

#[test]
fn writer_pipeline_keeps_coefficients_and_reports_storage_errors() {
    use dsplib::{PipelinedTimeFrequencySink, TimeFrequencyPipelineLimits};
    let input = recorded_input();
    let cancel = AtomicBool::new(false);
    let plan = CwtPlan::new(
        1000,
        32,
        &cwt(CwtBoundary::Periodic),
        WaveletFamily::Paul { order: 4 },
        &limits(),
        &cancel,
    )
    .unwrap();
    let expected = plan.transform(input.view(), &cancel).unwrap();
    let bounds = TimeFrequencyPipelineLimits {
        max_queued_tiles: 2,
        max_inflight_bytes: 4096,
        max_tile_bytes: 2032,
    };
    for fail in [false, true] {
        let mut options = scratch(
            if fail { "pipeline-failure" } else { "pipeline" },
            ScratchCompression::Zstd,
        );
        if fail {
            options.max_disk_bytes = 2048;
        }
        let sink =
            ArrowTimeFrequencySink::new(options, plan.cache_key(input.view()).unwrap()).unwrap();
        let mut pipeline = PipelinedTimeFrequencySink::new(sink, bounds).unwrap();
        let result = plan
            .parallel_stream_executor(&dsplib::TimeFrequencyExecution {
                workers: 5,
                worker_stack_bytes: 262_144,
            })
            .unwrap()
            .transform_to(input.view(), &mut pipeline, &cancel);
        if fail {
            assert!(result.is_err());
            let (sink, _) = pipeline.recover().unwrap();
            let receipt = sink.receipt().unwrap();
            assert!(!receipt.complete);
            println!(
                "SCRATCH_RECEIPT {}",
                serde_json::to_string(&receipt).unwrap()
            );
        } else {
            result.unwrap();
            let sink = pipeline.into_sink().unwrap();
            println!(
                "SCRATCH_RECEIPT {}",
                serde_json::to_string(&sink.receipt().unwrap()).unwrap()
            );
            let mut store = sink.into_store(cache()).unwrap();
            let mut row = vec![Complex::new(0.0, 0.0); 1000];
            for channel in 0..32 {
                for frequency in 0..3 {
                    store
                        .read_row_into(channel, frequency, 0..1000, &mut row)
                        .unwrap();
                    assert_eq!(
                        row,
                        expected.coefficients[(channel * 3 + frequency) * 1000
                            ..(channel * 3 + frequency + 1) * 1000]
                    );
                }
            }
        }
    }
}

fn cwt(boundary: CwtBoundary) -> CwtOptions {
    CwtOptions {
        sample_rate_hz: 500.0,
        frequencies_hz: vec![8.0, 30.0, 90.0],
        normalization: CwtNormalization::PeakAmplitude,
        boundary,
        fft_samples: if boundary == CwtBoundary::Periodic {
            1000
        } else {
            2048
        },
        edge_energy_fraction: 0.01,
    }
}

#[test]
fn lossless_and_streamed_arrow_storage_match_the_cwt() {
    let input = recorded_input();
    let cancel = AtomicBool::new(false);
    for (i, (family, boundary)) in [
        (
            WaveletFamily::AnalyticMorlet { omega0: 6.0 },
            CwtBoundary::OddReflect { pad_samples: 500 },
        ),
        (WaveletFamily::Paul { order: 4 }, CwtBoundary::Periodic),
        (
            WaveletFamily::MexicanHat,
            CwtBoundary::Zero { pad_samples: 500 },
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let plan = CwtPlan::new(1000, 32, &cwt(boundary), family, &limits(), &cancel).unwrap();
        let expected = plan.transform(input.view(), &cancel).unwrap();
        let mut low_memory = limits();
        low_memory.max_output_bytes = 128;
        assert!(CwtPlan::new(1000, 32, &cwt(boundary), family, &low_memory, &cancel).is_err());
        let plan =
            CwtPlan::new_streaming(1000, 32, &cwt(boundary), family, &low_memory, &cancel).unwrap();
        assert!(plan.transform(input.view(), &cancel).is_err());
        let mut resident = MemoryTimeFrequencySink::new(64 * 1024 * 1024, 127).unwrap();
        plan.parallel_stream_executor(&dsplib::TimeFrequencyExecution {
            workers: 3,
            worker_stack_bytes: 262_144,
        })
        .unwrap()
        .transform_source_to(
            &mut test_data::open_samples().unwrap(),
            &mut resident,
            &cancel,
        )
        .unwrap();
        assert_eq!(resident.into_result().unwrap(), expected);
        let key = plan.cache_key(input.view()).unwrap();
        for (j, compression) in [
            ScratchCompression::None,
            ScratchCompression::Lz4,
            ScratchCompression::Zstd,
        ]
        .into_iter()
        .enumerate()
        {
            let options = scratch(&format!("cwt-{i}-{j}"), compression);
            let mut sink = ArrowTimeFrequencySink::new(options.clone(), key.clone()).unwrap();
            if j == 2 {
                plan.parallel_stream_executor(&dsplib::TimeFrequencyExecution {
                    workers: 3,
                    worker_stack_bytes: 262_144,
                })
                .unwrap()
                .transform_source_to(&mut test_data::open_samples().unwrap(), &mut sink, &cancel)
                .unwrap();
            } else {
                plan.stream_executor()
                    .transform_source_to(
                        &mut test_data::open_samples().unwrap(),
                        &mut sink,
                        &cancel,
                    )
                    .unwrap();
            }
            let receipt = sink.receipt().unwrap();
            assert!(receipt.complete && receipt.bytes > 0);
            println!(
                "SCRATCH_RECEIPT {}",
                serde_json::to_string(&receipt).unwrap()
            );
            let mut store = sink.into_store(cache()).unwrap();
            assert_eq!(store.metadata(), &plan.metadata());
            for channel in 0..32 {
                for frequency in 0..3 {
                    for region in [0..1000, 126..129, 999..1000, 19..19] {
                        let mut values = vec![Complex::new(0.0, 0.0); region.len()];
                        store
                            .read_row_into(channel, frequency, region.clone(), &mut values)
                            .unwrap();
                        assert_eq!(values, expected.row(channel, frequency).unwrap()[region]);
                        assert!(store.retained_cache_bytes() <= cache().max_bytes);
                    }
                }
            }
            store.clear_cache();
            let mut values = vec![Complex::new(0.0, 0.0); 100];
            store.read_row_into(0, 0, 0..100, &mut values).unwrap();
            let misses = store.cache_misses;
            store.read_row_into(0, 0, 0..100, &mut values).unwrap();
            assert_eq!(store.cache_misses, misses);
            assert!(store.cache_hits > 0);
            drop(store);
            let mut reopened = ArrowTimeFrequencyStore::open(&options, &key, cache()).unwrap();
            reopened.read_row_into(31, 2, 0..100, &mut values).unwrap();
            assert_eq!(values, expected.row(31, 2).unwrap()[..100]);
            drop(reopened);
            // After 1 ns, the next read drops the expired tile and updates the byte count.
            let expiring = CoefficientCacheOptions {
                ttl: Duration::from_nanos(1),
                ..cache()
            };
            let mut expired = ArrowTimeFrequencyStore::open(&options, &key, expiring).unwrap();
            expired.read_row_into(0, 0, 0..100, &mut values).unwrap();
            let (first_misses, last_tile) = (expired.cache_misses, expired.retained_cache_bytes());
            assert!(first_misses > 0 && last_tile > 0);
            std::thread::sleep(Duration::from_millis(2));
            expired.read_row_into(0, 0, 0..100, &mut values).unwrap();
            assert_eq!(expired.cache_hits, 0);
            assert_eq!(expired.cache_misses, 2 * first_misses);
            assert_eq!(expired.retained_cache_bytes(), last_tile);
            drop(expired);
            assert!(ArrowTimeFrequencyStore::open(&options, &"0".repeat(64), cache()).is_err());
            let mut collision = ArrowTimeFrequencySink::new(options, key.clone()).unwrap();
            assert!(collision.begin(&plan.metadata()).is_err());
            assert!(collision.receipt().is_err());
            assert!(receipt.path.exists());
        }
        let mut changed = input.clone();
        changed.samples_mut()[0] += 1.0;
        assert_ne!(key, plan.cache_key(changed.view()).unwrap());
        let mut changed_options = cwt(boundary);
        changed_options.normalization = CwtNormalization::UnitEnergy;
        let different =
            CwtPlan::new(1000, 32, &changed_options, family, &limits(), &cancel).unwrap();
        assert_ne!(key, different.cache_key(input.view()).unwrap());
    }
}

#[test]
fn arrow_storage_and_bounded_tiles_match_the_stft() {
    let input = recorded_input();
    let cancel = AtomicBool::new(false);
    let options = StftOptions {
        sample_rate_hz: 500.0,
        window_samples: 128,
        hop_samples: 16,
        fft_samples: 256,
        window: Window::Hann,
        detrend: Detrend::Constant,
        scaling: Scaling::Spectrum,
        frame_time: StftFrameTime::HalfWindow,
        boundary: StftBoundary::None,
        padded: false,
    };
    let plan = StftPlan::new(1000, 32, &options, &limits()).unwrap();
    let expected = plan.transform(input.view(), &cancel).unwrap();
    let mut low_memory = limits();
    low_memory.max_output_bytes = 128;
    assert!(StftPlan::new(1000, 32, &options, &low_memory).is_err());
    let plan = StftPlan::new_streaming(1000, 32, &options, &low_memory).unwrap();
    assert!(plan.transform(input.view(), &cancel).is_err());
    for (i, compression) in [
        ScratchCompression::None,
        ScratchCompression::Lz4,
        ScratchCompression::Zstd,
    ]
    .into_iter()
    .enumerate()
    {
        let mut config = scratch(&format!("stft-{i}"), compression);
        config.tile_times = 7;
        let mut sink =
            ArrowTimeFrequencySink::new(config.clone(), plan.cache_key(input.view()).unwrap())
                .unwrap();
        plan.stream_executor(7)
            .unwrap()
            .transform_source_to(&mut test_data::open_samples().unwrap(), &mut sink, &cancel)
            .unwrap();
        println!(
            "SCRATCH_RECEIPT {}",
            serde_json::to_string(&sink.receipt().unwrap()).unwrap()
        );
        let mut store = sink.into_store(cache()).unwrap();
        assert_eq!(store.metadata(), &plan.metadata());
        for channel in 0..32 {
            for frequency in 0..129 {
                let mut values = vec![Complex::new(0.0, 0.0); expected.times_seconds.len()];
                store
                    .read_row_into(channel, frequency, 0..values.len(), &mut values)
                    .unwrap();
                assert_eq!(values, expected.row(channel, frequency).unwrap());
            }
        }
    }
}

#[test]
fn scratch_rejects_partial_output_and_limits_without_cleanup() {
    let input = recorded_input();
    let cancel = AtomicBool::new(false);
    let plan = CwtPlan::new(
        1000,
        32,
        &cwt(CwtBoundary::Periodic),
        WaveletFamily::Paul { order: 4 },
        &limits(),
        &cancel,
    )
    .unwrap();
    let key = plan.cache_key(input.view()).unwrap();
    let mut options = scratch("disk-limit", ScratchCompression::None);
    options.max_disk_bytes = 2048;
    let mut sink = ArrowTimeFrequencySink::new(options.clone(), key.clone()).unwrap();
    assert!(
        plan.stream_executor()
            .transform_to(input.view(), &mut sink, &cancel)
            .is_err()
    );
    let receipt = sink.receipt().unwrap();
    assert!(!receipt.complete && receipt.bytes <= options.max_disk_bytes);
    println!(
        "SCRATCH_RECEIPT {}",
        serde_json::to_string(&receipt).unwrap()
    );
    assert!(sink.into_store(cache()).is_err());
    assert!(receipt.path.exists());
    assert!(ArrowTimeFrequencyStore::open(&options, &key, cache()).is_err());

    let mut partial =
        ArrowTimeFrequencySink::new(scratch("partial", ScratchCompression::Lz4), key.clone())
            .unwrap();
    partial.begin(&plan.metadata()).unwrap();
    assert!(partial.finish().is_err());
    println!(
        "SCRATCH_RECEIPT {}",
        serde_json::to_string(&partial.receipt().unwrap()).unwrap()
    );
    assert!(partial.into_store(cache()).is_err());

    let mut memory = MemoryTimeFrequencySink::new(64 * 1024 * 1024, 127).unwrap();
    cancel.store(true, Ordering::Relaxed);
    assert!(matches!(
        plan.stream_executor()
            .transform_to(input.view(), &mut memory, &cancel),
        Err(DspError::Cancelled)
    ));
    assert!(memory.into_result().is_err());

    // A write initializes only its own range. An incomplete in-memory output must
    // never expose its uninitialized elements.
    let expected = plan
        .transform(input.view(), &AtomicBool::new(false))
        .unwrap();
    let mut partial_memory = MemoryTimeFrequencySink::new(64 * 1024 * 1024, 127).unwrap();
    partial_memory.begin(&plan.metadata()).unwrap();
    partial_memory
        .write_row(0, 0, 0, &expected.row(0, 0).unwrap()[..17])
        .unwrap();
    assert!(partial_memory.finish().is_err());
    assert!(partial_memory.into_result().is_err());

    let mut fragmented = MemoryTimeFrequencySink::new(64 * 1024 * 1024, 127).unwrap();
    fragmented.begin(&plan.metadata()).unwrap();
    for channel in 0..32 {
        for frequency in 0..3 {
            let row = expected.row(channel, frequency).unwrap();
            fragmented
                .write_row(channel, frequency, 0, &row[..17])
                .unwrap();
            assert!(
                fragmented
                    .write_row(channel, frequency, 0, &row[..17])
                    .is_err()
            );
            assert!(
                fragmented
                    .write_row(channel, frequency, 18, &row[18..])
                    .is_err()
            );
            fragmented
                .write_row(channel, frequency, 17, &row[17..])
                .unwrap();
        }
    }
    fragmented.finish().unwrap();
    assert_eq!(fragmented.into_result().unwrap(), expected);

    let mut unsafe_config = scratch("unsafe-root", ScratchCompression::None);
    unsafe_config.directory = unsafe_config.protected_roots[0].clone();
    assert!(ArrowTimeFrequencySink::new(unsafe_config, key).is_err());
}
