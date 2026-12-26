// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Levenberg-Marquardt reference fit and callback behavior.

use std::hint::black_box;
use std::time::Instant;

use serde::Deserialize;

use dsplib_stats::least_squares::{LeastSquaresMethod, LeastSquaresOptions, least_squares};

fn options() -> LeastSquaresOptions {
    LeastSquaresOptions {
        method: LeastSquaresMethod::Lm,
        ..LeastSquaresOptions::default()
    }
}

#[derive(Deserialize)]
struct Reference {
    t: Vec<f64>,
    y: Vec<f64>,
    method_cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    problem: String,
    settings: serde_json::Value,
    x0: Vec<f64>,
    x: Vec<f64>,
    cost: f64,
    nfev: usize,
    status: u8,
}

#[test]
fn decay_fit_matches_reference() {
    let data: Reference =
        serde_json::from_str(include_str!("data/least_squares_reference_scipy.json")).unwrap();
    let case = data
        .method_cases
        .iter()
        .find(|case| case.problem == "decay" && case.settings == serde_json::json!({"method":"lm"}))
        .unwrap();
    let solve = || {
        least_squares(
            |x, residuals| {
                for ((out, t), y) in residuals.iter_mut().zip(&data.t).zip(&data.y) {
                    *out = x[0] + x[1] * (x[2] * t).exp() - y;
                }
            },
            data.y.len(),
            &case.x0,
            &[f64::NEG_INFINITY; 3],
            &[f64::INFINITY; 3],
            &options(),
        )
        .unwrap()
    };
    let fit = solve();
    assert_eq!((fit.status, fit.evaluations), (case.status, case.nfev));
    assert_eq!(fit.x.len(), case.x.len());
    for (actual, expected) in fit.x.iter().zip(&case.x) {
        assert!((actual - expected).abs() <= 1e-6 * expected.abs().max(1.0));
    }
    assert!((fit.cost - case.cost).abs() <= 2e-8 * case.cost);
    const REPEATS: usize = 1_000;
    let start = Instant::now();
    for _ in 0..REPEATS {
        black_box(solve());
    }
    let elapsed = start.elapsed();
    let backend = if cfg!(feature = "minpack") {
        "MINPACK"
    } else {
        "built-in"
    };
    println!("{backend} exponential decay: {REPEATS} fits in {elapsed:?}");
}

fn scalar_fit(mut residual: impl FnMut(f64) -> f64) -> Result<f64, dsplib_stats::DspError> {
    let fit = least_squares(
        |x, out| out[0] = residual(x[0]),
        1,
        &[0.0],
        &[f64::NEG_INFINITY],
        &[f64::INFINITY],
        &options(),
    )?;
    Ok(fit.x[0])
}

#[test]
fn nested_fits_keep_separate_residuals() {
    let x = scalar_fit(|outer| {
        let inner = scalar_fit(|value| value - 2.0).unwrap();
        outer - inner - 1.0
    })
    .unwrap();
    assert_eq!(x, 3.0);
}

#[test]
fn nonfinite_start_rejected_before_jacobian() {
    let mut calls = 0;
    let result = scalar_fit(|_| {
        calls += 1;
        f64::NAN
    });
    assert!(matches!(result, Err(dsplib_stats::DspError::Invalid(_))));
    assert_eq!(calls, 1);
}

#[test]
#[should_panic(expected = "residual callback panic")]
fn callback_panic_reaches_the_rust_caller() {
    let _ = scalar_fit(|_| panic!("residual callback panic"));
}
