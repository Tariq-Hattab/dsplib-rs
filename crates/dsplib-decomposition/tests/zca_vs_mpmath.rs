// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `zca` against mpmath 1.3.0 with 50 digits, and its defining identities.

use dsplib_core::{DspError, Planar, PlanarBuf};
use dsplib_decomposition::zca;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    samples: Vec<Vec<f64>>,
    mean: Vec<f64>,
    whitening: Vec<Vec<f64>>,
    rank: usize,
    output: Vec<Vec<f64>>,
}

fn reference() -> Vec<Case> {
    let text = include_str!("data/zca_reference_mpmath.json");
    let reference: Reference = serde_json::from_str(text).expect("read the reference");
    assert_eq!(reference.cases.len(), 6);
    reference.cases
}

/// The largest difference over the largest entry of `want`.
fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    got.iter()
        .zip(want)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
        / scale
}

#[test]
fn fits_and_outputs_match_mpmath() {
    for case in reference() {
        let samples = PlanarBuf::from_rows(&case.samples).expect("equal rows");
        let fitted = zca(samples.view()).expect("data with variance");
        assert_eq!(fitted.rank, case.rank, "{}", case.name);
        let output = fitted.transform(samples.view()).expect("the same channels");
        let errors = [
            worst(&fitted.mean, &case.mean),
            worst(&fitted.whitening, &case.whitening.concat()),
            worst(output.samples(), &case.output.concat()),
        ];
        eprintln!("{}: {errors:?}", case.name);
        assert!(
            errors.iter().all(|error| *error < 1e-12),
            "{}: {errors:?}",
            case.name
        );
    }
}

#[test]
fn the_output_covariance_is_the_identity_or_a_projection() {
    for case in reference() {
        let samples = PlanarBuf::from_rows(&case.samples).expect("equal rows");
        let fitted = zca(samples.view()).expect("data with variance");
        let output = fitted.transform(samples.view()).expect("the same channels");
        let size = samples.channels();
        let degrees = (samples.frames() - 1) as f64;
        let covariance: Vec<f64> = (0..size * size)
            .map(|i| {
                let pairs = output
                    .channel(i / size)
                    .iter()
                    .zip(output.channel(i % size));
                pairs.map(|(a, b)| a * b).sum::<f64>() / degrees
            })
            .collect();
        let trace: f64 = covariance.iter().step_by(size + 1).sum();
        assert!((trace - case.rank as f64).abs() < 1e-11, "{}", case.name);
        for r in 0..size {
            for c in 0..size {
                let at = |r: usize, c: usize| covariance[r * size + c];
                assert_eq!(
                    fitted.whitening[r * size + c],
                    fitted.whitening[c * size + r]
                );
                let want = if case.rank == size {
                    f64::from(u8::from(r == c))
                } else {
                    // A projection is its own square.
                    (0..size).map(|k| at(r, k) * at(k, c)).sum()
                };
                assert!((at(r, c) - want).abs() < 1e-11, "{} {r} {c}", case.name);
            }
        }
    }
}

#[test]
fn invalid_input_is_an_error() {
    let fit = |values: &[f64], channels| zca(Planar::new(values, channels).expect("a layout"));
    assert!(matches!(fit(&[1.0, 2.0], 2), Err(DspError::Invalid(_))));
    assert!(matches!(fit(&[3.0; 8], 2), Err(DspError::Invalid(_))));
    for bad in [f64::NAN, f64::INFINITY] {
        let result = fit(&[1.0, bad, 2.0, 0.0], 2);
        assert!(matches!(result, Err(DspError::NonFinite(_))));
    }
    let fitted = fit(&[1.0, 2.0, 4.0, 0.0, 3.0, 1.0], 2).expect("two channels");
    let one = Planar::new(&[1.0, 2.0], 1).expect("one channel");
    assert!(matches!(fitted.transform(one), Err(DspError::Invalid(_))));
    let broken = Planar::new(&[1.0, f64::NAN], 2).expect("two channels");
    assert!(matches!(
        fitted.transform(broken),
        Err(DspError::NonFinite(_))
    ));
}
