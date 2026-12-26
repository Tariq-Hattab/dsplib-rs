// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `precision_matrix` and `partial_correlation` against NumPy 1.26.4.

use dsplib_stats::{DspError, partial_correlation, precision_matrix};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    covariance: Vec<Vec<f64>>,
    precision: Vec<Vec<f64>>,
    partial_correlation: Vec<Vec<f64>>,
}

fn reference() -> Vec<Case> {
    let text = include_str!("data/precision_matrix_reference_numpy.json");
    let reference: Reference = serde_json::from_str(text).expect("read the reference");
    assert_eq!(reference.cases.len(), 4);
    reference.cases
}

#[test]
fn values_match_numpy() {
    for case in reference() {
        let size = case.covariance.len();
        let precision = precision_matrix(&case.covariance.concat(), size).expect("invertible");
        let want = case.precision.concat();
        let partial = partial_correlation(&precision, size).expect("a definite matrix");
        for (i, value) in precision.iter().enumerate() {
            // Channels can differ in unit, so each entry compares with its own diagonal.
            let scale = (want[i / size * (size + 1)] * want[i % size * (size + 1)]).sqrt();
            assert!((value - want[i]).abs() < 1e-12 * scale, "{} {i}", case.name);
        }
        for (value, want) in partial.iter().zip(case.partial_correlation.concat()) {
            assert!(
                (value - want).abs() < 1e-12,
                "{}: {value} {want}",
                case.name
            );
        }
    }
}

#[test]
fn precision_times_covariance_is_the_identity() {
    for case in reference() {
        let (covariance, size) = (case.covariance.concat(), case.covariance.len());
        let precision = precision_matrix(&covariance, size).expect("invertible");
        let deviation = |k: usize| covariance[k * (size + 1)].sqrt();
        for r in 0..size {
            for c in 0..size {
                assert_eq!(precision[r * size + c], precision[c * size + r]);
                let product: f64 = (0..size)
                    .map(|k| precision[r * size + k] * covariance[k * size + c])
                    .sum();
                let scaled = product * deviation(r) / deviation(c);
                let want = f64::from(u8::from(r == c));
                assert!((scaled - want).abs() < 1e-12, "{} {r} {c}", case.name);
            }
        }
    }
}

#[test]
fn invalid_input_is_an_error() {
    let invalid = |result: Result<Vec<f64>, DspError>| matches!(result, Err(DspError::Invalid(_)));
    for bad in [
        vec![1.0; 4],
        vec![0.0; 4],
        vec![1.0, 2.0, 2.0, 1.0],
        vec![1.0, 0.5, 0.4, 1.0],
        vec![f64::INFINITY, 0.0, 0.0, 1.0],
        vec![1.0; 3],
    ] {
        assert!(invalid(precision_matrix(&bad, 2)), "{bad:?}");
        assert!(invalid(partial_correlation(&bad, 2)), "{bad:?}");
    }
    assert!(invalid(precision_matrix(&[], 0)));
    // The average reference: every row sums to zero.
    let third = 1.0 / 3.0;
    let referenced: Vec<f64> = (0..9)
        .map(|i| if i % 4 == 0 { 1.0 - third } else { -third })
        .collect();
    assert!(invalid(precision_matrix(&referenced, 3)));
}
