// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `graphical_lasso` against scikit-learn 1.8.0.

use dsplib_stats::{DspError, GraphicalLassoOptions, graphical_lasso, precision_matrix};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    input: Vec<Vec<f64>>,
    alpha: f64,
    tolerance: f64,
    lasso_tolerance: f64,
    max_iterations: usize,
    covariance: Vec<Vec<f64>>,
    precision: Vec<Vec<f64>>,
    iterations: usize,
    dual_gap: f64,
}

/// Returns the largest absolute error divided by the largest magnitude in `want`.
fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let scale = want.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
        / scale
}

#[test]
fn estimates_match_sklearn() {
    let reference: Reference =
        serde_json::from_str(include_str!("data/graphical_lasso_reference_sklearn.json"))
            .expect("read the reference");
    assert_eq!(reference.cases.len(), 20);
    for case in &reference.cases {
        let options = GraphicalLassoOptions {
            tolerance: case.tolerance,
            lasso_tolerance: case.lasso_tolerance,
            max_iterations: case.max_iterations,
        };
        let size = case.input.len();
        let got = graphical_lasso(&case.input.concat(), size, case.alpha, &options)
            .expect("a valid covariance");
        let errors = [
            worst(&got.covariance, &case.covariance.concat()),
            worst(&got.precision, &case.precision.concat()),
        ];
        eprintln!(
            "{}: {errors:?}, sweeps {} and {}, gap {:e} and {:e}",
            case.name, got.iterations, case.iterations, got.dual_gap, case.dual_gap
        );
        assert!(errors.iter().all(|error| *error < 1e-9), "{}", case.name);
        assert_eq!(got.iterations, case.iterations, "{}", case.name);
        let zeros = |values: &[f64]| values.iter().map(|v| *v == 0.0).collect::<Vec<_>>();
        assert_eq!(zeros(&got.precision), zeros(&case.precision.concat()));
    }
}

#[test]
fn no_penalty_gives_the_input_and_its_inverse() {
    let covariance = [2.0, 0.5, 0.5, 1.0];
    let options = GraphicalLassoOptions::default();
    let got = graphical_lasso(&covariance, 2, 0.0, &options).expect("invertible");
    assert_eq!(got.covariance, covariance);
    let precision = precision_matrix(&covariance, 2).expect("invertible");
    assert_eq!(got.precision, precision);
    assert!(graphical_lasso(&[1.0; 4], 2, 0.0, &options).is_err());
    let one = graphical_lasso(&[4.0], 1, 0.3, &options).expect("one channel");
    assert_eq!((one.covariance[0], one.precision[0]), (4.0, 0.25));
}

#[test]
fn invalid_input_is_an_error() {
    let options = GraphicalLassoOptions::default();
    let good = [2.0, 0.5, 0.5, 1.0];
    let invalid = |values: &[f64], alpha: f64, options: &GraphicalLassoOptions| {
        matches!(
            graphical_lasso(values, 2, alpha, options),
            Err(DspError::Invalid(_))
        )
    };
    for alpha in [-0.1, f64::NAN, f64::INFINITY] {
        assert!(invalid(&good, alpha, &options), "{alpha}");
    }
    for bad in [
        [0.0, 0.0, 0.0, 1.0],
        [1.0, 2.0, 2.0, 1.0],
        [1.0, 0.5, 0.4, 1.0],
    ] {
        assert!(invalid(&bad, 0.1, &options), "{bad:?}");
    }
    for changed in [
        GraphicalLassoOptions {
            tolerance: 0.0,
            ..options
        },
        GraphicalLassoOptions {
            lasso_tolerance: f64::NAN,
            ..options
        },
        GraphicalLassoOptions {
            max_iterations: 0,
            ..options
        },
    ] {
        assert!(invalid(&good, 0.1, &changed), "{changed:?}");
    }
}
