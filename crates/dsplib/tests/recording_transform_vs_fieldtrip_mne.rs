// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Signal transforms against FieldTrip and MNE on the test recording.

#![cfg(all(feature = "filter", feature = "time-frequency"))]

mod common;
#[path = "common/test_data.rs"]
mod test_data;
use dsplib::{
    MedianBoundary, MedianMiddle, Planar, RegressionCentering, SignalBlockLimits,
    StandardizationScale, derivative, fit_polynomial_trend, fit_regression_denoise, median_filter,
    rectify, sliding_range, standardize,
};
use dsplib::{SampleWindow, read_window_aligned};
use serde::Deserialize;
use std::{collections::BTreeMap, sync::atomic::AtomicBool};

#[derive(Deserialize)]
struct Oracle {
    samples_sha256: String,
    cases: BTreeMap<String, Vec<f64>>,
}

#[test]
fn signal_transforms_match_reference_on_a_recording() {
    let oracle: Oracle = test_data::json("eeg_transforms/reference.json");
    // SHA-256 of the decoded samples of the test recording.
    assert_eq!(
        oracle.samples_sha256,
        "0826df49c26ed25ec870d415c8adbc6bfee0bf14e959802514bbff34f556cc25"
    );
    let mut source = common::open_samples().unwrap();
    let block = read_window_aligned(
        &mut source,
        &SampleWindow {
            channels: vec![0, 1, 2, 3, 4],
            start_sample: 0,
            sample_count: 1000,
        },
    )
    .unwrap();
    let x = Planar::new(&block.samples[..3000], 3).unwrap();
    let refs = Planar::new(&block.samples[3000..], 2).unwrap();
    let limits = SignalBlockLimits {
        max_channels: 3,
        max_frames: 1000,
        max_block_bytes: 40000,
    };
    let cancel = AtomicBool::new(false);
    let compare = |name: &str, actual: &[f64]| {
        let expected = &oracle.cases[name];
        assert_eq!(actual.len(), expected.len());
        let mut maximum = 0.0_f64;
        for (&a, &b) in actual.iter().zip(expected) {
            let error = (a - b).abs();
            maximum = maximum.max(error);
            assert!(
                error <= 2e-9 * b.abs().max(1.0),
                "{name}: {a} != {b}, error {error}"
            );
        }
        println!("{name}: max absolute difference {maximum:e}");
    };
    compare("rectify", rectify(x, &limits, &cancel).unwrap().samples());
    for order in [0, 1, 2, 3] {
        compare(
            &format!("derivative_{order}"),
            derivative(x, &limits, order, 3, 1.0 / 500.0, &cancel)
                .unwrap()
                .samples(),
        );
    }
    for order in [0, 1, 2, 4] {
        compare(
            &format!("polynomial_{order}"),
            fit_polynomial_trend(x, &limits, order, 4, 0..1000, &cancel)
                .unwrap()
                .apply(x, &limits, &cancel)
                .unwrap()
                .samples(),
        );
    }
    compare(
        "polynomial_fit",
        fit_polynomial_trend(x, &limits, 4, 4, 100..800, &cancel)
            .unwrap()
            .apply(x, &limits, &cancel)
            .unwrap()
            .samples(),
    );
    for (name, range) in [("standardize", 0..1000), ("standardize_fit", 100..800)] {
        compare(
            name,
            standardize(x, &limits, range, StandardizationScale::Sample, &cancel)
                .unwrap()
                .0
                .samples(),
        );
    }
    for width in [1, 4, 7, 25] {
        compare(
            &format!("median_{width}"),
            median_filter(
                x,
                &limits,
                width,
                MedianBoundary::LocalMean,
                MedianMiddle::Mean,
                &cancel,
            )
            .unwrap()
            .samples(),
        );
    }
    compare(
        "population",
        standardize(
            x,
            &limits,
            0..1000,
            StandardizationScale::Population,
            &cancel,
        )
        .unwrap()
        .0
        .samples(),
    );
    for (name, boundary) in [
        ("shrink", MedianBoundary::Shrink),
        ("edge", MedianBoundary::Edge),
    ] {
        for width in [4, 7] {
            compare(
                &format!("median_{name}_{width}"),
                median_filter(x, &limits, width, boundary, MedianMiddle::Mean, &cancel)
                    .unwrap()
                    .samples(),
            );
        }
    }
    for width in [1, 7, 25] {
        for norm in [false, true] {
            compare(
                &format!("range_{width}_{}", usize::from(norm)),
                sliding_range(x, &limits, width, norm, &cancel)
                    .unwrap()
                    .samples(),
            );
        }
    }
    let model = fit_regression_denoise(x, refs, &limits, 2, 0..1000, &cancel).unwrap();
    compare(
        "regression",
        model
            .apply(x, refs, &limits, RegressionCentering::Fit, &cancel)
            .unwrap()
            .samples(),
    );
    compare(
        "mne_regression",
        model
            .apply(x, refs, &limits, RegressionCentering::Application, &cancel)
            .unwrap()
            .samples(),
    );
    let model = fit_regression_denoise(x, refs, &limits, 2, 0..500, &cancel).unwrap();
    compare(
        "mne_regression_fit",
        model
            .apply(x, refs, &limits, RegressionCentering::Application, &cancel)
            .unwrap()
            .samples(),
    );
    let duplicate: Vec<f64> = refs.channel(0).repeat(2);
    let duplicate = Planar::new(&duplicate, 2).unwrap();
    compare(
        "regression_duplicate",
        fit_regression_denoise(x, duplicate, &limits, 2, 0..1000, &cancel)
            .unwrap()
            .apply(x, duplicate, &limits, RegressionCentering::Fit, &cancel)
            .unwrap()
            .samples(),
    );
    assert!(rectify(x, &limits, &AtomicBool::new(true)).is_err());
    assert!(
        rectify(
            x,
            &SignalBlockLimits {
                max_block_bytes: 23999,
                ..limits
            },
            &cancel
        )
        .is_err()
    );
    assert!(fit_polynomial_trend(x, &limits, 4, 3, 0..1000, &cancel).is_err());
    let singleton = Planar::new(&x.samples()[..1], 1).unwrap();
    assert_eq!(
        derivative(singleton, &limits, 0, 3, 1.0 / 500.0, &cancel)
            .unwrap()
            .samples(),
        singleton.samples()
    );
    assert!(derivative(singleton, &limits, 1, 3, 1.0 / 500.0, &cancel).is_err());
    assert!(sliding_range(x, &limits, 4, false, &cancel).is_err());
    assert!(standardize(x, &limits, 100..100, StandardizationScale::Sample, &cancel).is_err());
}
