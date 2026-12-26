// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Checks that infinite impulse response (IIR) filters give the same samples across block sizes,
//! lane widths and storage modes.

use std::sync::atomic::AtomicBool;

use dsplib_filter::primitives::design::iir::{Band, Family, IirDesign};
use dsplib_filter::{
    BatchOptions, ContinuousSegment, Direction, DspError, ExecutionOptions, FilterPlan, FilterSpec,
    FilteredSegment, InitialConditions, Padding, Planar, PlanarBuf, SampleWindow, StoragePolicy,
    estimate_ringing_samples, estimate_ringing_samples_with_limit, filter_segment, filter_segments,
    iir_segment, reflect_limited_into,
};

const RATE: f64 = 500.0;
const SAMPLES: usize = 3000;

/// A drifting, oscillating planar block.
fn channels(count: usize) -> Vec<f64> {
    let mut data = Vec::with_capacity(count * SAMPLES);
    for channel in 0..count {
        let drift = 0.004 * (channel as f64 + 1.0);
        let offset = 15.0 - 4.0 * channel as f64;
        for index in 0..SAMPLES {
            let time = index as f64;
            data.push(
                offset
                    + drift * time
                    + 30.0 * (time * 0.07 + channel as f64).sin()
                    + 4.0 * (time * 0.9).cos(),
            );
        }
    }
    data
}

fn source(count: usize, data: Vec<f64>) -> PlanarBuf {
    PlanarBuf::new(data, count).unwrap()
}

fn bandpass() -> Vec<[f64; 6]> {
    IirDesign {
        family: Family::Butterworth,
        band: Band::Bandpass {
            low_hz: 1.0,
            high_hz: 40.0,
        },
        order: 4,
    }
    .sections(RATE)
    .unwrap()
}

fn options(block_samples: usize) -> ExecutionOptions {
    ExecutionOptions {
        storage: StoragePolicy::Memory,
        block_samples,
        max_sections: 32,
        max_block_bytes: 64 << 20,
        scratch_directory: std::env::temp_dir(),
        max_lanes: None,
    }
}

fn samples_of(filtered: &FilteredSegment) -> Vec<f64> {
    let count = filtered.plan.segment.sample_count;
    let mut reader = filtered.open_source();
    reader
        .read_window(&SampleWindow {
            channels: vec![0],
            start_sample: 0,
            sample_count: count,
        })
        .unwrap()
        .samples
}

fn run(origin: &mut PlanarBuf, spec: &FilterSpec, block: usize) -> Vec<f64> {
    let segment = ContinuousSegment {
        channel: 0,
        start_sample: 0,
        sample_count: SAMPLES,
    };
    samples_of(
        &filter_segment(
            origin,
            segment,
            spec,
            &options(block),
            &AtomicBool::new(false),
        )
        .unwrap(),
    )
}

#[test]
fn detrending_in_the_driver_equals_detrending_the_input_first() {
    for mode in [
        dsplib_filter::Detrend::Constant,
        dsplib_filter::Detrend::Linear,
    ] {
        let data = channels(1);
        let mut fit = dsplib_filter::detrend::Fit::new(mode, 1, SAMPLES).unwrap();
        fit.observe(&data, 0);
        let trend = fit.finish(SAMPLES).unwrap();
        let mut removed = data.clone();
        dsplib_filter::detrend::remove(&mut removed, 1, &trend, 0);

        let spec_trended = FilterSpec {
            sections: bandpass(),
            padding: Padding::Odd,
            pad_samples: 33,
            detrend: mode,
            initial_conditions: dsplib_filter::InitialConditions::SteadyState,
            direction: dsplib_filter::Direction::ForwardBackward,
        };
        let spec_plain = FilterSpec {
            detrend: dsplib_filter::Detrend::None,
            ..spec_trended.clone()
        };
        let driver = run(&mut source(1, data.clone()), &spec_trended, 256);
        let prepared = run(&mut source(1, removed), &spec_plain, 256);
        assert_eq!(
            driver, prepared,
            "{mode:?} in the driver diverged from detrending the input"
        );
        let untouched = run(&mut source(1, data), &spec_plain, 256);
        assert_ne!(driver, untouched, "{mode:?} changed nothing");
    }
}

#[test]
fn detrended_output_is_bit_identical_across_block_sizes() {
    let spec = FilterSpec {
        sections: bandpass(),
        padding: Padding::Odd,
        pad_samples: 33,
        detrend: dsplib_filter::Detrend::Linear,
        initial_conditions: dsplib_filter::InitialConditions::SteadyState,
        direction: dsplib_filter::Direction::ForwardBackward,
    };
    let data = channels(1);
    let reference = run(&mut source(1, data.clone()), &spec, 4096);
    for block in [1_usize, 7, 64, 257, 1024] {
        assert_eq!(
            reference,
            run(&mut source(1, data.clone()), &spec, block),
            "block size {block} changed a detrended result"
        );
    }
}

#[test]
fn every_lane_width_matches_the_single_segment_result() {
    let spec = FilterSpec {
        sections: bandpass(),
        padding: Padding::Even,
        pad_samples: 50,
        detrend: dsplib_filter::Detrend::Linear,
        initial_conditions: dsplib_filter::InitialConditions::SteadyState,
        direction: dsplib_filter::Direction::ForwardBackward,
    };
    let data = channels(6);
    let segments: Vec<_> = (0..6)
        .map(|channel| ContinuousSegment {
            channel,
            start_sample: 0,
            sample_count: SAMPLES,
        })
        .collect();
    let batch_options = BatchOptions {
        worker_stack_bytes: 1 << 21,
        workers: 2,
        max_segments: 6,
    };
    let mut widths: Vec<Vec<Vec<f64>>> = Vec::new();
    for lanes in [1_usize, 2, 4, 8] {
        let mut execution = options(128);
        execution.max_lanes = Some(lanes);
        let payload = data.clone();
        let batch = filter_segments(
            || {
                Ok(Box::new(source(6, payload.clone()))
                    as Box<dyn dsplib_filter::SampleSource + Send>)
            },
            &segments,
            &spec,
            &execution,
            &batch_options,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(batch.segments.len(), 6);
        for (index, filtered) in batch.segments.iter().enumerate() {
            assert_eq!(
                filtered.plan.segment.channel, index,
                "request order was lost"
            );
        }
        widths.push(batch.segments.iter().map(samples_of).collect());
    }
    for (lanes, result) in [2_usize, 4, 8].iter().zip(&widths[1..]) {
        assert_eq!(&widths[0], result, "a {lanes}-lane bundle diverged");
    }
    for channel in 0..6 {
        let serial = samples_of(
            &filter_segment(
                &mut source(6, data.clone()),
                segments[channel],
                &spec,
                &options(128),
                &AtomicBool::new(false),
            )
            .unwrap(),
        );
        assert_eq!(serial, widths[0][channel], "channel {channel} diverged");
    }
}

#[test]
fn a_zero_lane_cap_is_rejected() {
    let spec = FilterSpec {
        sections: bandpass(),
        padding: Padding::Odd,
        pad_samples: 10,
        detrend: dsplib_filter::Detrend::None,
        initial_conditions: dsplib_filter::InitialConditions::SteadyState,
        direction: dsplib_filter::Direction::ForwardBackward,
    };
    let mut origin = source(1, channels(1));
    let mut execution = options(64);
    execution.max_lanes = Some(0);
    assert!(matches!(
        filter_segment(
            &mut origin,
            ContinuousSegment {
                channel: 0,
                start_sample: 0,
                sample_count: SAMPLES,
            },
            &spec,
            &execution,
            &AtomicBool::new(false),
        ),
        Err(DspError::Invalid(_))
    ));
}

/// A band-pass spec with this padding, start state and direction.
fn applied(
    padding: Padding,
    pad_samples: usize,
    initial_conditions: InitialConditions,
    direction: Direction,
) -> FilterSpec {
    FilterSpec {
        sections: bandpass(),
        padding,
        pad_samples,
        detrend: dsplib_filter::Detrend::None,
        initial_conditions,
        direction,
    }
}

/// Filters `row` as one channel held in memory.
fn filter_row(row: &[f64], spec: &FilterSpec, block: usize) -> Vec<f64> {
    let mut origin = source(1, row.to_vec());
    samples_of(
        &filter_segment(
            &mut origin,
            ContinuousSegment {
                channel: 0,
                start_sample: 0,
                sample_count: row.len(),
            },
            spec,
            &options(block),
            &AtomicBool::new(false),
        )
        .unwrap(),
    )
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn reversed(values: &[f64]) -> Vec<f64> {
    values.iter().rev().copied().collect()
}

#[test]
fn reflect_limited_padding_equals_filtering_the_padded_signal() {
    let signal = channels(1);
    // Shorter than the signal, one less than it, and past it, where zeros follow.
    for (count, pad) in [(SAMPLES, 40), (200, 199), (60, 150)] {
        let row = &signal[..count];
        let engine = filter_row(
            row,
            &applied(
                Padding::ReflectLimited,
                pad,
                InitialConditions::SteadyState,
                Direction::ForwardBackward,
            ),
            64,
        );
        let mut padded = Vec::new();
        reflect_limited_into(row, pad, &mut padded);
        let by_hand = filter_row(
            &padded,
            &applied(
                Padding::Odd,
                0,
                InitialConditions::SteadyState,
                Direction::ForwardBackward,
            ),
            64,
        );
        assert_eq!(
            bits(&engine),
            bits(&by_hand[pad..pad + count]),
            "{count} samples, {pad} padding"
        );
    }
}

#[test]
fn the_directions_are_time_reversals_and_the_average_of_each_other() {
    let row = channels(1);
    let back = reversed(&row);
    for initial in [InitialConditions::SteadyState, InitialConditions::Rest] {
        let run = |values: &[f64], direction| {
            filter_row(values, &applied(Padding::Odd, 33, initial, direction), 100)
        };
        assert_eq!(
            bits(&run(&row, Direction::Reverse)),
            bits(&reversed(&run(&back, Direction::Forward))),
            "{initial:?} reverse"
        );
        let backward_forward = run(&row, Direction::BackwardForward);
        assert_eq!(
            bits(&backward_forward),
            bits(&reversed(&run(&back, Direction::ForwardBackward))),
            "{initial:?} backward-forward"
        );
        let mean: Vec<f64> = run(&row, Direction::ForwardBackward)
            .iter()
            .zip(&backward_forward)
            .map(|(a, b)| (a + b) / 2.0)
            .collect();
        assert_eq!(
            bits(&run(&row, Direction::AverageOfBothOrders)),
            bits(&mean),
            "{initial:?} average"
        );
    }
}

#[test]
fn one_forward_pass_from_rest_is_the_plain_recurrence() {
    let row = channels(1);
    let sections = bandpass();
    let mut expected = row.clone();
    for section in &sections {
        let (mut first, mut second) = (0.0, 0.0);
        for value in &mut expected {
            let input = *value;
            let output = section[0] * input + first;
            first = section[1] * input + (-section[4] * output + second);
            second = section[2] * input + -section[5] * output;
            *value = output;
        }
    }
    let engine = filter_row(
        &row,
        &applied(Padding::Odd, 0, InitialConditions::Rest, Direction::Forward),
        77,
    );
    assert_eq!(bits(&engine), bits(&expected));
}

/// Every padding, start and direction gives the same bits for each block size,
/// lane width and storage.
#[test]
fn every_application_is_bit_identical_across_blocks_lanes_and_storage() {
    let data = channels(4);
    let segments: Vec<_> = (0..4)
        .map(|channel| ContinuousSegment {
            channel,
            start_sample: 0,
            sample_count: SAMPLES,
        })
        .collect();
    // Keep the empty directory. Dropping it must never remove files added by another process.
    let scratch = tempfile::Builder::new()
        .prefix("dsplib-iir-")
        .disable_cleanup(true)
        .tempdir()
        .unwrap();
    let mut specs = Vec::new();
    for direction in [
        Direction::Forward,
        Direction::Reverse,
        Direction::ForwardBackward,
        Direction::BackwardForward,
        Direction::AverageOfBothOrders,
    ] {
        for (padding, pad) in [
            (Padding::Odd, 40),
            (Padding::Even, 40),
            (Padding::Constant, 40),
            (Padding::ReflectLimited, SAMPLES + 20),
        ] {
            for initial in [InitialConditions::SteadyState, InitialConditions::Rest] {
                specs.push(applied(padding, pad, initial, direction));
            }
        }
    }
    for impulse_samples in [None, Some(200)] {
        specs.push(applied(
            Padding::Odd,
            0,
            InitialConditions::Gustafsson { impulse_samples },
            Direction::ForwardBackward,
        ));
    }
    for spec in &specs {
        let mut results: Vec<Vec<Vec<u64>>> = Vec::new();
        for (block, lanes, storage) in [
            (4096, None, StoragePolicy::Memory),
            (7, Some(1), StoragePolicy::Memory),
            (256, None, StoragePolicy::Disk),
        ] {
            let mut execution = options(block);
            execution.max_lanes = lanes;
            execution.storage = storage;
            execution.scratch_directory = scratch.path().into();
            let payload = data.clone();
            let batch = filter_segments(
                || {
                    Ok(Box::new(source(4, payload.clone()))
                        as Box<dyn dsplib_filter::SampleSource + Send>)
                },
                &segments,
                spec,
                &execution,
                &BatchOptions {
                    worker_stack_bytes: 1 << 21,
                    workers: 2,
                    max_segments: 4,
                },
                &AtomicBool::new(false),
            );
            if storage == StoragePolicy::Disk && !cfg!(any(windows, target_os = "linux")) {
                assert!(matches!(
                    batch,
                    Err(DspError::Io(error)) if error.kind() == std::io::ErrorKind::Unsupported
                ));
                continue;
            }
            let batch = batch.unwrap();
            // Linux disk buffers must remain unnamed even while in use.
            #[cfg(target_os = "linux")]
            assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
            results.push(
                batch
                    .segments
                    .iter()
                    .map(|filtered| bits(&samples_of(filtered)))
                    .collect(),
            );
        }
        assert_eq!(results[0], results[1], "{spec:?} lanes and blocks");
        if cfg!(any(windows, target_os = "linux")) {
            assert_eq!(results[0], results[2], "{spec:?} disk");
        }
    }
    assert_eq!(std::fs::read_dir(scratch.path()).unwrap().count(), 0);
}

#[test]
fn plans_reject_unsupported_settings() {
    let origin = source(1, channels(1));
    let segment = ContinuousSegment {
        channel: 0,
        start_sample: 0,
        sample_count: 100,
    };
    let gustafsson = InitialConditions::Gustafsson {
        impulse_samples: None,
    };
    for (spec, allowed) in [
        (
            applied(
                Padding::Odd,
                99,
                InitialConditions::Rest,
                Direction::Forward,
            ),
            true,
        ),
        (
            applied(
                Padding::Odd,
                100,
                InitialConditions::Rest,
                Direction::Forward,
            ),
            false,
        ),
        (
            applied(
                Padding::ReflectLimited,
                100_000,
                InitialConditions::Rest,
                Direction::Forward,
            ),
            true,
        ),
        (
            applied(Padding::Odd, 0, gustafsson, Direction::ForwardBackward),
            true,
        ),
        (
            applied(Padding::Odd, 1, gustafsson, Direction::ForwardBackward),
            false,
        ),
        (
            applied(Padding::Odd, 0, gustafsson, Direction::BackwardForward),
            false,
        ),
        (
            applied(Padding::Odd, 0, gustafsson, Direction::Forward),
            false,
        ),
        (
            applied(
                Padding::Odd,
                0,
                InitialConditions::Gustafsson {
                    impulse_samples: Some(0),
                },
                Direction::ForwardBackward,
            ),
            false,
        ),
    ] {
        let plan = FilterPlan::new(&origin, segment, &spec, &options(64));
        assert_eq!(plan.is_ok(), allowed, "{spec:?}: {plan:?}");
        if !allowed {
            assert!(matches!(plan, Err(DspError::Invalid(_))));
        }
    }
}

#[test]
fn iir_segment_equals_filtering_each_channel_alone() {
    let data = channels(5);
    let spec = applied(
        Padding::ReflectLimited,
        120,
        InitialConditions::SteadyState,
        Direction::ForwardBackward,
    );
    let all = iir_segment(
        Planar::new(&data, 5).unwrap(),
        &spec,
        &AtomicBool::new(false),
    )
    .unwrap();
    for channel in 0..5 {
        let alone = filter_row(
            &data[channel * SAMPLES..(channel + 1) * SAMPLES],
            &spec,
            512,
        );
        assert_eq!(
            bits(all.channel(channel)),
            bits(&alone),
            "channel {channel}"
        );
    }
    assert!(matches!(
        iir_segment(
            Planar::new(&data, 5).unwrap(),
            &spec,
            &AtomicBool::new(true)
        ),
        Err(DspError::Cancelled)
    ));
}

/// The ringing estimate against MNE 1.11's `estimate_ringing_samples` on SciPy's
/// design of the same filters.
#[test]
fn the_ringing_estimate_matches_reference() {
    let design = |band, rate| {
        IirDesign {
            family: Family::Butterworth,
            band,
            order: 4,
        }
        .sections(rate)
        .unwrap()
    };
    for (sections, mne) in [
        (design(Band::Highpass { cutoff_hz: 1.0 }, 500.0), 482),
        (
            design(
                Band::Bandpass {
                    low_hz: 1.0,
                    high_hz: 40.0,
                },
                500.0,
            ),
            789,
        ),
        (
            design(
                Band::Bandstop {
                    low_hz: 59.35,
                    high_hz: 60.65,
                },
                1000.0,
            ),
            825,
        ),
    ] {
        assert_eq!(estimate_ringing_samples(&sections).unwrap(), mne);
    }
    // The limit is rounded up to chunks of 1000 samples. One chunk ends before the
    // response does, so the result is the number of samples searched.
    let highpass = design(Band::Highpass { cutoff_hz: 1.0 }, 500.0);
    for (max_try, mne) in [(0, 0), (1, 1000), (1000, 1000), (1001, 482), (1500, 482)] {
        assert_eq!(
            estimate_ringing_samples_with_limit(&highpass, max_try).unwrap(),
            mne
        );
    }
    // A filter with no response has a ringing length of zero.
    assert_eq!(
        estimate_ringing_samples(&[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]).unwrap(),
        0
    );
    assert!(matches!(
        estimate_ringing_samples(&[]),
        Err(DspError::Invalid(_))
    ));
}
