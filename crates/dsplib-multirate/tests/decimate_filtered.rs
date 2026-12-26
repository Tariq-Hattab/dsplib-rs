// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Decimation of a filtered segment against the filtered samples.

use std::sync::atomic::AtomicBool;

use dsplib_filter::primitives::design::iir::{Band, Family, IirDesign};
use dsplib_filter::{
    ContinuousSegment, ExecutionOptions, FilterSpec, FilteredSegment, StoragePolicy, filter_segment,
};
use dsplib_multirate::{
    DecimationRequest, Padding, PlanarBuf, SampleWindow, decimate_segment, rate_factors,
    rate_factors_within, verify_antialias, verify_antialias_on,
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
fn decimation_keeps_the_reported_filtered_samples() {
    let sections = IirDesign {
        family: Family::Butterworth,
        band: Band::Lowpass { cutoff_hz: 40.0 },
        order: 8,
    }
    .sections(RATE)
    .unwrap();
    let spec = FilterSpec {
        sections,
        padding: Padding::Odd,
        pad_samples: 33,
        detrend: dsplib_multirate::Detrend::None,
        initial_conditions: dsplib_filter::InitialConditions::SteadyState,
        direction: dsplib_multirate::Direction::ForwardBackward,
    };
    let request = DecimationRequest {
        factor: 4,
        sample_rate_hz: RATE,
        // An eighth-order Butterworth at 40 Hz is about 30 dB down per pass at the
        // new Nyquist of 62.5 Hz. The two passes reject at least 60 dB.
        min_attenuation_db: 60.0,
    };
    let data = channels(1);
    let full = run(&mut source(1, data.clone()), &spec, 256);
    let decimated = decimate_segment(
        &mut source(1, data),
        ContinuousSegment {
            channel: 0,
            start_sample: 0,
            sample_count: SAMPLES,
        },
        &spec,
        &options(256),
        &request,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(decimated.sample_count(), SAMPLES.div_ceil(4));
    assert_eq!(decimated.sample_rate_hz(), RATE / 4.0);
    assert_eq!(decimated.factor(), 4);
    let mut reader = decimated.open_source();
    let kept = reader
        .read_window(&SampleWindow {
            channels: vec![0],
            start_sample: 0,
            sample_count: decimated.sample_count(),
        })
        .unwrap()
        .samples;
    for (index, value) in kept.iter().enumerate() {
        assert_eq!(*value, full[index * 4], "retained sample {index}");
    }
    let middle = reader
        .read_window(&SampleWindow {
            channels: vec![0],
            start_sample: 100,
            sample_count: 37,
        })
        .unwrap()
        .samples;
    assert_eq!(middle, kept[100..137]);
    let mut bytes = Vec::new();
    decimated.write_f64_le(&mut bytes, 64).unwrap();
    assert_eq!(bytes.len(), kept.len() * 8);
    for (chunk, value) in bytes.as_chunks::<8>().0.iter().zip(&kept) {
        assert_eq!(*chunk, value.to_le_bytes());
    }
}

#[test]
fn the_rate_tolerance_and_the_anti_alias_grid_are_settings() {
    for (input, output) in [(1000.0, 250.0), (44_100.0, 48_000.0), (512.0, 200.0)] {
        assert_eq!(
            rate_factors(input, output).unwrap(),
            rate_factors_within(input, output, 1e-12).unwrap()
        );
    }
    assert_eq!(rate_factors_within(1000.0, 333.3, 1e-3).unwrap(), (1, 3));
    assert_eq!(rate_factors(1000.0, 333.3).unwrap(), (3333, 10_000));
    assert!(rate_factors_within(1000.0, 250.0, -1.0).is_err());

    let sections = IirDesign {
        family: Family::Butterworth,
        band: Band::Lowpass { cutoff_hz: 40.0 },
        order: 8,
    }
    .sections(1000.0)
    .unwrap();
    let request = DecimationRequest {
        factor: 4,
        sample_rate_hz: 1000.0,
        min_attenuation_db: 60.0,
    };
    let default = verify_antialias(&sections, &request).unwrap();
    assert_eq!(
        default.to_bits(),
        verify_antialias_on(&sections, &request, 4096)
            .unwrap()
            .to_bits()
    );
    // The response falls with frequency, so the worst level is the first
    // grid point on any grid.
    assert_eq!(
        default.to_bits(),
        verify_antialias_on(&sections, &request, 16)
            .unwrap()
            .to_bits()
    );
    assert!(verify_antialias_on(&sections, &request, 0).is_err());
}
