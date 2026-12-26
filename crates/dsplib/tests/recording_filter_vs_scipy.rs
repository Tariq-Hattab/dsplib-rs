// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Filtering against SciPy on a recording and on a long generated signal, across
//! block sizes, padding, offsets, lanes and storage.

#![cfg(all(feature = "resample", feature = "time-frequency"))]

use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

mod common;
#[path = "common/test_data.rs"]
mod test_data;

use dsplib::{
    ContinuousSegment, DspError, ExecutionOptions, FilterPlan, FilterSpec, IirBlocks, IirStream,
    Planar, StoragePolicy, filter_segment, iir_segment,
};
use dsplib::{SampleSource, SampleWindow, read_window_aligned};
use serde::Deserialize;
use sha2::{Digest, Sha256};

/// The largest accepted relative difference from SciPy on the long generated
/// signal. Rounding in the two recurrences sets it.
const LONG_SIGNAL_BOUND: f64 = 1e-9;

#[cfg(any(windows, target_os = "linux"))]
const STORAGE: &[StoragePolicy] = &[StoragePolicy::Disk, StoragePolicy::Memory];
#[cfg(not(any(windows, target_os = "linux")))]
const STORAGE: &[StoragePolicy] = &[StoragePolicy::Memory];

#[derive(Deserialize)]
struct Reference {
    sampling_frequency_hz: f64,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    segment: ContinuousSegment,
    filter: FilterSpec,
    input: Vec<f64>,
    expected: Vec<f64>,
}

/// Keeps the empty directory so test cleanup cannot remove files added by another process.
fn recording_scratch() -> tempfile::TempDir {
    tempfile::Builder::new()
        .prefix("dsplib-recording-")
        .disable_cleanup(true)
        .tempdir()
        .unwrap()
}

fn reference() -> &'static Reference {
    static REFERENCE: std::sync::LazyLock<Reference> = std::sync::LazyLock::new(|| {
        let reference: Reference = test_data::json("filter/iir/forward_backward/reference.json");
        assert!(!reference.cases.is_empty());
        reference
    });
    &REFERENCE
}

fn source() -> Box<dyn SampleSource + Send> {
    Box::new(test_data::open_samples().expect("open the decoded samples"))
}

fn options(directory: PathBuf, block_samples: usize) -> ExecutionOptions {
    ExecutionOptions {
        storage: STORAGE[0],
        block_samples,
        max_sections: 16,
        max_block_bytes: 1024 * 1024,
        scratch_directory: directory,
        max_lanes: None,
    }
}

#[test]
fn whole_segments_match_reference_across_blocks_padding_and_offsets() {
    let reference = reference();
    let mut source = source();
    let scratch = recording_scratch();
    let cancel = AtomicBool::new(false);
    let mut worst_error = 0.0_f64;
    let mut comparisons = 0;
    for case in &reference.cases {
        let input = read_window_aligned(
            &mut *source,
            &SampleWindow {
                channels: vec![case.segment.channel],
                start_sample: case.segment.start_sample,
                sample_count: case.segment.sample_count,
            },
        )
        .unwrap();
        assert_eq!(input.samples.len(), case.input.len());
        for (actual, expected) in input.samples.iter().zip(&case.input) {
            assert!(
                (actual - expected).abs() <= 1e-9,
                "the decoded input differs from the reference: {}",
                case.name
            );
        }
        let mut previous: Option<Vec<f64>> = None;
        for (block_samples, storage) in [1, 7, 64, 257, 4096]
            .into_iter()
            .flat_map(|size| STORAGE.iter().map(move |&storage| (size, storage)))
        {
            let mut options = options(scratch.path().into(), block_samples);
            options.storage = storage;
            let filtered =
                filter_segment(&mut *source, case.segment, &case.filter, &options, &cancel)
                    .unwrap_or_else(|error| panic!("{} block={block_samples}: {error}", case.name));
            let mut result_source = filtered.open_source();
            if storage == StoragePolicy::Memory {
                assert_eq!(filtered.plan.storage, StoragePolicy::Memory);
                assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
                let additional_reader = filtered.open_source();
                assert_eq!(
                    additional_reader.channel_count(),
                    1,
                    "a second reader of the output has one channel"
                );
                assert_eq!(additional_reader.sample_count(), case.segment.sample_count);
            }
            let output = result_source
                .read_window(&SampleWindow {
                    channels: vec![0],
                    start_sample: 0,
                    sample_count: case.segment.sample_count,
                })
                .unwrap();
            assert_eq!(output.samples.len(), case.expected.len());
            for (index, (actual, expected)) in output.samples.iter().zip(&case.expected).enumerate()
            {
                let error = (actual - expected).abs();
                worst_error = worst_error.max(error);
                // The tolerance is in the unit of the recording. Every sample is
                // checked, also at the block edges and at both ends.
                assert!(
                    error <= 1e-8 + 1e-10 * expected.abs(),
                    "{} block={block_samples} index={index} actual={actual} expected={expected} error={error}",
                    case.name
                );
            }
            if let Some(previous) = &previous {
                assert_eq!(
                    previous, &output.samples,
                    "the block size changed {}",
                    case.name
                );
            }
            let mut exported = Vec::new();
            filtered.write_f64_le(&mut exported, block_samples).unwrap();
            assert_eq!(exported.len(), output.samples.len() * 8);
            for (&bytes, sample) in exported.as_chunks::<8>().0.iter().zip(&output.samples) {
                assert_eq!(
                    bytes,
                    sample.to_le_bytes(),
                    "the little-endian export changed a sample"
                );
            }
            assert!(filtered.write_f64_le(&mut Vec::new(), 0).is_err());
            previous = Some(output.samples);
            drop(result_source);
            drop(filtered);
            assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
            comparisons += 1;
        }
    }
    println!(
        "RECORDING_ERRORS comparisons={comparisons} max_absolute_error={worst_error:e} block_outputs=bit_identical"
    );
}

#[test]
fn input_size_rejection_and_cancellation_create_no_output() {
    let reference = reference();
    let case = &reference.cases[0];
    let mut source = source();
    let scratch = recording_scratch();
    let options = options(scratch.path().into(), 64);
    let plan = FilterPlan::new(&*source, case.segment, &case.filter, &options).unwrap();
    assert_eq!(
        plan.extended_samples,
        case.segment.sample_count + 2 * case.filter.pad_samples
    );
    assert_eq!(plan.storage, STORAGE[0]);
    for invalid in [
        ExecutionOptions {
            block_samples: 0,
            ..options.clone()
        },
        ExecutionOptions {
            block_samples: case.segment.sample_count,
            max_block_bytes: (case.segment.sample_count * 8 - 1) as u64,
            ..options.clone()
        },
        ExecutionOptions {
            max_block_bytes: (plan.max_source_window_samples * 8 - 1) as u64,
            ..options.clone()
        },
        ExecutionOptions {
            max_sections: 0,
            ..options.clone()
        },
    ] {
        assert!(matches!(
            filter_segment(
                &mut *source,
                case.segment,
                &case.filter,
                &invalid,
                &AtomicBool::new(false)
            ),
            Err(DspError::Invalid(_))
        ));
    }
    assert!(matches!(
        filter_segment(
            &mut *source,
            case.segment,
            &case.filter,
            &options,
            &AtomicBool::new(true)
        ),
        Err(DspError::Cancelled)
    ));
    let mut invalid = case.filter.clone();
    invalid.pad_samples = case.segment.sample_count;
    assert!(FilterPlan::new(&*source, case.segment, &invalid, &options).is_err());
    invalid = case.filter.clone();
    invalid.sections[0][3] = 0.0;
    assert!(FilterPlan::new(&*source, case.segment, &invalid, &options).is_err());
    invalid = case.filter.clone();
    invalid.sections[0][5] = 1.0;
    assert!(FilterPlan::new(&*source, case.segment, &invalid, &options).is_err());
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
}

#[test]
fn a_batch_keeps_the_segment_order_and_matches_single_segments() {
    use dsplib::{BatchOptions, BatchPlan, filter_segments};
    let reference = reference();
    let case = &reference.cases[0];
    let scratch = recording_scratch();
    let execution = options(scratch.path().into(), 64);
    // Five recorded channels, reordered.
    let segments: Vec<_> = [4, 1, 0, 3, 2]
        .into_iter()
        .map(|channel| ContinuousSegment {
            channel,
            start_sample: 137,
            sample_count: 731,
        })
        .collect();
    let batch_options = BatchOptions {
        worker_stack_bytes: 2 * 1024 * 1024,
        workers: 5,
        max_segments: 5,
    };
    let open =
        || test_data::open_samples().map(|source| Box::new(source) as Box<dyn SampleSource + Send>);
    let source = open().unwrap();
    let plan = BatchPlan::new(
        &*source,
        &segments,
        &case.filter,
        &execution,
        &batch_options,
    )
    .unwrap();
    let invalid = BatchOptions {
        max_segments: segments.len() - 1,
        ..batch_options.clone()
    };
    assert!(
        filter_segments(
            open,
            &segments,
            &case.filter,
            &execution,
            &invalid,
            &AtomicBool::new(false)
        )
        .is_err()
    );
    let invalid_execution = ExecutionOptions {
        max_block_bytes: (execution.block_samples * 8 - 1) as u64,
        ..execution.clone()
    };
    assert!(
        filter_segments(
            open,
            &segments,
            &case.filter,
            &invalid_execution,
            &batch_options,
            &AtomicBool::new(false)
        )
        .is_err()
    );
    assert_eq!(plan.segments, segments.len());
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    let batch = filter_segments(
        open,
        &segments,
        &case.filter,
        &execution,
        &batch_options,
        &AtomicBool::new(false),
    )
    .unwrap();
    // The worker ceiling of the process can lower the number of workers. The plan
    // reports the number it started.
    assert_eq!(
        batch.plan.workers,
        dsplib::resolved_workers(5, segments.len())
    );
    assert_eq!(batch.segments.len(), segments.len());
    for (result, segment) in batch.segments.iter().zip(&segments) {
        assert_eq!(result.plan.segment.channel, segment.channel);
        let mut source = open().unwrap();
        let serial = filter_segment(
            &mut *source,
            *segment,
            &case.filter,
            &execution,
            &AtomicBool::new(false),
        )
        .unwrap();
        let window = SampleWindow {
            channels: vec![0],
            start_sample: 0,
            sample_count: segment.sample_count,
        };
        assert_eq!(
            result.open_source().read_window(&window).unwrap().samples,
            serial.open_source().read_window(&window).unwrap().samples
        );
    }
    drop(batch);
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
}

#[cfg(any(windows, target_os = "linux"))]
#[test]
fn memory_and_disk_batches_match_and_input_caps_are_enforced() {
    use dsplib::{BatchOptions, filter_segments};
    let reference = reference();
    let case = &reference.cases[0];
    let scratch = recording_scratch();
    let segments: Vec<_> = [4, 1, 0, 3, 2, 5]
        .into_iter()
        .map(|channel| ContinuousSegment {
            channel,
            start_sample: 137,
            sample_count: 731,
        })
        .collect();
    let open =
        || test_data::open_samples().map(|source| Box::new(source) as Box<dyn SampleSource + Send>);
    let batch_options = BatchOptions {
        worker_stack_bytes: 2 * 1024 * 1024,
        workers: 5,
        max_segments: 6,
    };
    let mut execution = options(scratch.path().into(), 64);
    execution.storage = StoragePolicy::Memory;
    let memory = filter_segments(
        open,
        &segments,
        &case.filter,
        &execution,
        &batch_options,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert!(
        memory
            .plan
            .segment_plans
            .iter()
            .all(|plan| plan.storage == StoragePolicy::Memory)
    );
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    execution.storage = StoragePolicy::Disk;
    let disk = filter_segments(
        open,
        &segments,
        &case.filter,
        &execution,
        &batch_options,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert!(
        disk.plan
            .segment_plans
            .iter()
            .all(|plan| plan.storage == StoragePolicy::Disk)
    );
    for batch in [&memory, &disk] {
        assert_eq!(
            batch.plan.workers,
            dsplib::resolved_workers(5, segments.len())
        );
        assert_eq!(batch.segments.len(), segments.len());
    }
    for ((resident, disk), segment) in memory.segments.iter().zip(&disk.segments).zip(&segments) {
        assert_eq!(resident.plan.segment.channel, segment.channel);
        assert_eq!(disk.plan.segment.channel, segment.channel);
        let window = SampleWindow {
            channels: vec![0],
            start_sample: 0,
            sample_count: segment.sample_count,
        };
        let actual = resident.open_source().read_window(&window).unwrap().samples;
        let expected = disk.open_source().read_window(&window).unwrap().samples;
        assert_eq!(
            actual
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        let serial = filter_segment(
            &mut *open().unwrap(),
            *segment,
            &case.filter,
            &execution,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(
            expected,
            serial.open_source().read_window(&window).unwrap().samples
        );
    }
    drop(memory);
    drop(disk);
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
    // One byte below the size of one decoded block. The limit applies to each
    // block alone.
    execution.max_block_bytes = (execution.block_samples * 8 - 1) as u64;
    assert!(matches!(
        filter_segments(
            open,
            &segments,
            &case.filter,
            &execution,
            &batch_options,
            &AtomicBool::new(false)
        ),
        Err(DspError::Invalid(_))
    ));
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
}

#[test]
fn memory_storage_needs_no_scratch_directory_and_preserves_cancellation() {
    let reference = reference();
    let case = &reference.cases[0];
    let directory = recording_scratch();
    let mut execution = options(directory.path().join("not-created"), 64);
    execution.storage = StoragePolicy::Memory;
    let mut input = source();
    let result = filter_segment(
        &mut *input,
        case.segment,
        &case.filter,
        &execution,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(result.plan.storage, StoragePolicy::Memory);
    assert!(!execution.scratch_directory.exists());
    let window = SampleWindow {
        channels: vec![0],
        start_sample: 0,
        sample_count: case.segment.sample_count,
    };
    let mut first = result.open_source();
    let mut second = result.open_source();
    assert_eq!(
        first.read_window(&window).unwrap().samples,
        second.read_window(&window).unwrap().samples
    );
    assert!(matches!(
        filter_segment(
            &mut *input,
            case.segment,
            &case.filter,
            &execution,
            &AtomicBool::new(true)
        ),
        Err(DspError::Cancelled)
    ));
    // Memory storage returns an error when one buffer exceeds the limit. It does
    // not switch to disk storage.
    execution.max_block_bytes = (result.plan.extended_samples * 8 - 1) as u64;
    assert!(
        filter_segment(
            &mut *input,
            case.segment,
            &case.filter,
            &execution,
            &AtomicBool::new(false)
        )
        .is_err()
    );
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
}

/// Every lane width gives bit-identical samples on the same recorded channels,
/// with the coefficients of the whole-segment test.
#[test]
fn the_lane_width_and_storage_do_not_change_a_batch() {
    use dsplib::{BatchOptions, filter_segments};
    let reference = reference();
    let case = &reference.cases[0];
    let scratch = recording_scratch();
    let segments: Vec<_> = [0, 1, 2, 3, 4, 5]
        .into_iter()
        .map(|channel| ContinuousSegment {
            channel,
            start_sample: 137,
            sample_count: 731,
        })
        .collect();
    let open =
        || test_data::open_samples().map(|source| Box::new(source) as Box<dyn SampleSource + Send>);
    let batch_options = BatchOptions {
        worker_stack_bytes: 2 * 1024 * 1024,
        workers: 3,
        max_segments: 6,
    };
    let mut expected: Option<Vec<Vec<f64>>> = None;
    for &storage in STORAGE {
        for lanes in [1_usize, 2, 4, 8] {
            for detrend in [
                dsplib::Detrend::None,
                dsplib::Detrend::Constant,
                dsplib::Detrend::Linear,
            ] {
                let mut execution = options(scratch.path().into(), 64);
                execution.storage = storage;
                execution.max_lanes = Some(lanes);
                execution.max_block_bytes = 8 * 1024 * 1024;
                let mut spec = case.filter.clone();
                spec.detrend = detrend;
                let batch = filter_segments(
                    open,
                    &segments,
                    &spec,
                    &execution,
                    &batch_options,
                    &AtomicBool::new(false),
                )
                .unwrap();
                assert_eq!(batch.segments.len(), segments.len());
                let samples: Vec<Vec<f64>> = batch
                    .segments
                    .iter()
                    .enumerate()
                    .map(|(index, filtered)| {
                        assert_eq!(filtered.plan.segment.channel, segments[index].channel);
                        let mut reader = filtered.open_source();
                        reader
                            .read_window(&SampleWindow {
                                channels: vec![0],
                                start_sample: 0,
                                sample_count: 731,
                            })
                            .unwrap()
                            .samples
                    })
                    .collect();
                // The runs without a detrend are compared with the first of them.
                if detrend == dsplib::Detrend::None {
                    match &expected {
                        None => expected = Some(samples.clone()),
                        Some(first) => assert_eq!(
                            first, &samples,
                            "{storage:?} at {lanes} lanes changed the output"
                        ),
                    }
                }
                drop(batch);
                assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
            }
        }
    }
    // Detrending must change the output on this recording.
    let mut execution = options(scratch.path().into(), 64);
    execution.storage = StoragePolicy::Memory;
    let mut trended = case.filter.clone();
    trended.detrend = dsplib::Detrend::Linear;
    let mut origin = source();
    let plain = filter_segment(
        &mut *origin,
        segments[0],
        &case.filter,
        &execution,
        &AtomicBool::new(false),
    )
    .unwrap();
    let removed = filter_segment(
        &mut *origin,
        segments[0],
        &trended,
        &execution,
        &AtomicBool::new(false),
    )
    .unwrap();
    let read = |result: &dsplib::FilteredSegment| {
        let mut reader = result.open_source();
        reader
            .read_window(&SampleWindow {
                channels: vec![0],
                start_sample: 0,
                sample_count: 731,
            })
            .unwrap()
            .samples
    };
    assert_ne!(read(&plain), read(&removed), "detrending changed nothing");
    println!("RECORDING_LANE_INVARIANCE widths=1,2,4,8 policies=2 detrend=3 outputs=bit_identical");
}

#[test]
fn decimated_samples_match_reference_indices_and_exports() {
    use dsplib::{DecimationRequest, decimate_segment};

    let reference = reference();
    assert_eq!(reference.sampling_frequency_hz, 500.0);
    let cases: Vec<_> = reference
        .cases
        .iter()
        .filter(|case| {
            matches!(
                case.name.as_str(),
                "lowpass-odd-27-ch0-start0" | "lowpass-odd-27-ch1-start137"
            )
        })
        .collect();
    assert_eq!(
        cases.len(),
        2,
        "the reference must hold both low-pass segments"
    );
    assert!(
        cases
            .iter()
            .any(|case| case.segment.start_sample == 137 && case.segment.sample_count == 731)
    );
    let request = DecimationRequest {
        factor: 2,
        sample_rate_hz: reference.sampling_frequency_hz,
        // After decimation by two, the folding band starts at 125 Hz. The
        // fourth-order 40 Hz low-pass of the reference meets this two-pass
        // requirement.
        min_attenuation_db: 60.0,
    };
    let scratch = recording_scratch();
    let mut origin = source();
    let mut comparisons = 0;
    for case in cases {
        assert_eq!(case.expected.len(), case.segment.sample_count);
        let independent: Vec<_> = case
            .expected
            .iter()
            .step_by(request.factor)
            .copied()
            .collect();
        let mut previous: Option<Vec<f64>> = None;
        for &storage in STORAGE {
            for block_samples in [1, 7, 64, 257, 4096] {
                let mut execution = options(scratch.path().into(), block_samples);
                execution.storage = storage;
                let decimated = decimate_segment(
                    &mut *origin,
                    case.segment,
                    &case.filter,
                    &execution,
                    &request,
                    &AtomicBool::new(false),
                )
                .unwrap_or_else(|error| panic!("{} block={block_samples}: {error}", case.name));
                assert_eq!(decimated.factor(), request.factor);
                assert_eq!(decimated.sample_rate_hz(), 250.0);
                assert_eq!(
                    decimated.sample_count(),
                    case.segment.sample_count.div_ceil(2)
                );
                assert_eq!(decimated.plan().segment.channel, case.segment.channel);
                assert_eq!(
                    decimated.plan().segment.start_sample,
                    case.segment.start_sample
                );
                assert_eq!(
                    decimated.plan().segment.sample_count,
                    case.segment.sample_count
                );
                let window = SampleWindow {
                    channels: vec![0],
                    start_sample: 0,
                    sample_count: decimated.sample_count(),
                };
                let mut reader = decimated.open_source();
                let mut additional_reader = decimated.open_source();
                assert_eq!(reader.channel_count(), 1);
                assert_eq!(reader.sample_count(), independent.len());
                let kept = reader.read_window(&window).unwrap().samples;
                assert_eq!(kept.len(), independent.len());
                assert_eq!(
                    additional_reader.read_window(&window).unwrap().samples,
                    kept,
                    "a second reader gave other samples"
                );
                let full = decimated
                    .filtered()
                    .open_source()
                    .read_window(&SampleWindow {
                        channels: vec![0],
                        start_sample: 0,
                        sample_count: case.segment.sample_count,
                    })
                    .unwrap()
                    .samples;
                for (index, (actual, expected)) in kept.iter().zip(&independent).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        full[index * request.factor].to_bits(),
                        "{} retained index={index} changed the filtered sample bits",
                        case.name
                    );
                    // The tolerance of the full-rate SciPy comparison, applied to
                    // every kept sample.
                    let error = (actual - expected).abs();
                    assert!(
                        error <= 1e-8 + 1e-10 * expected.abs(),
                        "{} retained index={index} actual={actual} expected={expected} error={error}",
                        case.name
                    );
                }
                let middle = additional_reader
                    .read_window(&SampleWindow {
                        channels: vec![0],
                        start_sample: 3,
                        sample_count: 17,
                    })
                    .unwrap()
                    .samples;
                assert_eq!(middle, kept[3..20]);
                let last = reader
                    .read_window(&SampleWindow {
                        channels: vec![0],
                        start_sample: kept.len() - 1,
                        sample_count: 1,
                    })
                    .unwrap()
                    .samples;
                assert_eq!(last, kept[kept.len() - 1..]);
                assert!(
                    reader
                        .read_window(&SampleWindow {
                            channels: vec![0],
                            start_sample: kept.len(),
                            sample_count: 0,
                        })
                        .unwrap()
                        .samples
                        .is_empty()
                );
                for invalid in [
                    SampleWindow {
                        channels: vec![1],
                        start_sample: 0,
                        sample_count: 1,
                    },
                    SampleWindow {
                        channels: vec![0],
                        start_sample: kept.len(),
                        sample_count: 1,
                    },
                ] {
                    assert!(matches!(
                        reader.read_window(&invalid),
                        Err(DspError::Invalid(_))
                    ));
                }
                for export_block in [1, 7, 64] {
                    let mut bytes = Vec::new();
                    decimated.write_f64_le(&mut bytes, export_block).unwrap();
                    assert_eq!(bytes.len(), kept.len() * 8);
                    for (&bytes, sample) in bytes.as_chunks::<8>().0.iter().zip(&kept) {
                        assert_eq!(
                            bytes,
                            sample.to_le_bytes(),
                            "the export changed a kept sample"
                        );
                    }
                }
                assert!(matches!(
                    decimated.write_f64_le(&mut Vec::new(), 0),
                    Err(DspError::Invalid(_))
                ));
                if let Some(previous) = &previous {
                    assert_eq!(
                        previous
                            .iter()
                            .map(|value| value.to_bits())
                            .collect::<Vec<_>>(),
                        kept.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                        "the block size or storage changed the decimated samples: {}",
                        case.name
                    );
                }
                previous = Some(kept);
                drop(reader);
                drop(additional_reader);
                drop(decimated);
                assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
                comparisons += 1;
            }
        }
    }
    assert_eq!(comparisons, 10 * STORAGE.len());
    println!(
        "RECORDING_DECIMATION comparisons={comparisons} independent_scipy_indices=all retained_samples=bit_identical exports=little_endian_exact"
    );
}

#[derive(Deserialize)]
struct LongReference {
    channels: usize,
    frames: usize,
    samples_file: RawFile,
    cases: Vec<LongCase>,
}

#[derive(Deserialize)]
struct RawFile {
    name: String,
    sha256: String,
}

#[derive(Deserialize)]
struct LongCase {
    name: String,
    filter: FilterSpec,
    expected_file: RawFile,
}

/// Reads raw little-endian `f64` values and verifies the file digest.
fn read_raw(directory: &std::path::Path, file: &RawFile) -> Vec<f64> {
    assert_eq!(std::path::Path::new(&file.name).components().count(), 1);
    let bytes = std::fs::read(directory.join(&file.name)).expect("read a raw reference file");
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        file.sha256,
        "{} differs from its digest in the reference",
        file.name
    );
    assert_eq!(bytes.len() % 8, 0, "partial f64 in {}", file.name);
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&word| f64::from_le_bytes(word))
        .collect()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
}

/// The filter in memory and in blocks against SciPy's `sosfilt` and
/// `sosfiltfilt` on a long generated signal.
#[test]
fn long_signal_matches_reference_in_memory_and_in_blocks() {
    let path = test_data::path("filter/iir/long_signal/reference.json");
    let directory = path.parent().expect("the reference has a folder");
    let reference: LongReference =
        serde_json::from_slice(&std::fs::read(&path).expect("read the long reference"))
            .expect("parse the long reference");
    let metadata: serde_json::Value = serde_json::from_slice(
        &std::fs::read(test_data::path("signals/synthetic/metadata.json"))
            .expect("read signal metadata"),
    )
    .expect("parse signal metadata");
    assert_eq!(reference.samples_file.name, "samples.f64");
    assert_eq!(
        metadata["samples_file"]["sha256"],
        reference.samples_file.sha256
    );
    let samples = read_raw(
        &test_data::root().join("signals/synthetic"),
        &reference.samples_file,
    );
    assert_eq!(samples.len(), reference.channels * reference.frames);
    assert!(reference.frames >= 1_000_000, "{}", reference.frames);
    let cancel = AtomicBool::new(false);
    let input = Planar::new(&samples, reference.channels).unwrap();
    let mut worst = 0.0_f64;
    for case in &reference.cases {
        let expected = read_raw(directory, &case.expected_file);
        let largest = expected.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        let whole = iir_segment(input, &case.filter, &cancel).unwrap();
        let mut stream = IirStream::new(
            &case.filter,
            reference.channels,
            reference.frames,
            IirBlocks::default(),
        )
        .unwrap();
        let mut read = |range: Range<usize>, samples: &mut Vec<f64>| {
            samples.clear();
            for row in input.rows() {
                samples.extend_from_slice(&row[range.clone()]);
            }
            Ok(())
        };
        let mut rows = vec![Vec::new(); reference.channels];
        let mut start = 0;
        while start < reference.frames {
            let outputs = stream.whole_blocks(start..start + 1);
            start = outputs.end;
            let part = stream.compute_range(outputs, &mut read, &cancel).unwrap();
            for (row, values) in rows.iter_mut().zip(part.rows()) {
                row.extend_from_slice(values);
            }
        }
        let blocks = rows.concat();
        let in_memory = largest_difference(whole.samples(), &expected) / largest;
        let in_blocks = largest_difference(&blocks, &expected) / largest;
        println!(
            "{}: in memory {in_memory:e}, in blocks {in_blocks:e}",
            case.name
        );
        assert_eq!(
            largest_difference(&blocks, whole.samples()),
            0.0,
            "{}: blocks against in memory",
            case.name
        );
        worst = worst.max(in_blocks);
    }
    println!(
        "worst against SciPy over {} cases: {worst:e}",
        reference.cases.len()
    );
    assert!(worst <= LONG_SIGNAL_BOUND, "{worst:e}");
}
