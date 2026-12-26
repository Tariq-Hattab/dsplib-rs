// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `mean_riemann` against pyriemann 0.12 on covariances of an EEG recording, and against closed
//! forms by SciPy 1.17.1.

use dsplib_stats::{DspError, mean_riemann};
use serde::Deserialize;

#[derive(Deserialize)]
struct Recording {
    matrices: Vec<Vec<Vec<f64>>>,
    weights: Vec<f64>,
    mean: Vec<Vec<f64>>,
    weighted_mean: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct ClosedForms {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    matrices: Vec<Vec<Vec<f64>>>,
    weights: Option<Vec<f64>>,
    mean: Vec<Vec<f64>>,
}

fn flat(matrices: &[Vec<Vec<f64>>]) -> Vec<Vec<f64>> {
    matrices.iter().map(|m| m.concat()).collect()
}

fn worst(got: &[f64], want: &[Vec<f64>]) -> f64 {
    let want = want.concat();
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let scale = want.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    got.iter()
        .zip(&want)
        .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
        / scale
}

#[test]
fn means_of_a_recording_match_pyriemann() {
    let reference: Recording =
        serde_json::from_str(include_str!("data/mean_riemann_reference_pyriemann.json"))
            .expect("read the reference");
    let matrices = flat(&reference.matrices);
    let size = reference.mean.len();
    let equal = mean_riemann(&matrices, size, None, 1e-8, 50).expect("definite matrices");
    let weighted = mean_riemann(&matrices, size, Some(&reference.weights), 1e-8, 50)
        .expect("definite matrices");
    let errors = [
        worst(&equal, &reference.mean),
        worst(&weighted, &reference.weighted_mean),
    ];
    eprintln!("{errors:?}");
    assert!(errors.iter().all(|error| *error < 1e-12), "{errors:?}");
}

#[test]
fn means_with_a_closed_form_match_scipy() {
    let reference: ClosedForms =
        serde_json::from_str(include_str!("data/mean_riemann_reference_scipy.json"))
            .expect("read the reference");
    assert_eq!(reference.cases.len(), 4);
    for case in &reference.cases {
        let matrices = flat(&case.matrices);
        let size = case.mean.len();
        let mean = mean_riemann(&matrices, size, case.weights.as_deref(), 1e-12, 200)
            .expect("definite matrices");
        let error = worst(&mean, &case.mean);
        assert!(error < 1e-11, "{}: {error:e}", case.name);
    }
}

#[test]
fn one_matrix_is_its_own_mean() {
    let matrix = vec![2.0, 0.5, 0.5, 1.0];
    let mean = mean_riemann(std::slice::from_ref(&matrix), 2, None, 1e-8, 50).expect("one matrix");
    assert!(mean.iter().zip(&matrix).all(|(a, b)| (a - b).abs() < 1e-15));
}

#[test]
fn invalid_input_is_an_error() {
    let good = vec![2.0, 0.5, 0.5, 1.0];
    let check = |matrices: &[Vec<f64>], size, weights: Option<&[f64]>| {
        matches!(
            mean_riemann(matrices, size, weights, 1e-8, 50),
            Err(DspError::Invalid(_))
        )
    };
    assert!(check(&[], 2, None));
    assert!(check(&[vec![]], 0, None));
    assert!(check(&[good.clone(), vec![1.0]], 2, None));
    assert!(check(&[good.clone(), vec![1.0, 2.0, 2.0, 1.0]], 2, None));
    assert!(check(&[good.clone(), vec![2.0, 0.5, 0.4, 1.0]], 2, None));
    assert!(check(&[vec![1.0; 4]], 2, None));
    assert!(check(std::slice::from_ref(&good), 2, Some(&[1.0, 1.0])));
    assert!(check(&[good.clone(), good], 2, Some(&[1.0, -1.0])));
}
