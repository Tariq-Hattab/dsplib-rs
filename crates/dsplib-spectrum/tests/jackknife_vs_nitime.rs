// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Adaptive weights and jackknife variance estimates against nitime.

use num_complex::Complex64;
use serde_json::Value;

use dsplib_spectrum::{Sides, adaptive_taper_weights, jackknife_log_variance};

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

fn flat(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().flat_map(numbers).collect()
}

fn sides(value: &Value) -> Sides {
    match value.as_str().unwrap() {
        "onesided" => Sides::OneSided,
        "twosided" => Sides::TwoSided,
        other => panic!("sides {other}"),
    }
}

fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(a, b)| if a == b { 0.0 } else { (a - b).abs() / b.abs() })
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0, f64::max)
}

#[test]
fn adaptive_weights_and_jackknife_variance_match_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/jackknife_reference_nitime.json"
    );
    let value: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the nitime reference")).unwrap();
    assert_eq!(
        value["nitime_version"], "0.12.1",
        "references were made with another nitime"
    );
    let (mut worst_weights, mut worst_variance) = (0.0_f64, 0.0_f64);
    for input in value["inputs"].as_array().unwrap() {
        let length = input["length"].as_u64().unwrap() as usize;
        let yk: Vec<Complex64> = flat(&input["re"])
            .into_iter()
            .zip(flat(&input["im"]))
            .map(|(re, im)| Complex64::new(re, im))
            .collect();
        let eigvals = numbers(&input["eigvals"]);
        for case in input["weights"].as_array().unwrap() {
            let tapers = case["tapers"].as_u64().unwrap() as usize;
            let got = adaptive_taper_weights(
                &yk[..tapers * length],
                &eigvals[..tapers],
                sides(&case["sides"]),
                150,
            )
            .unwrap();
            assert!(got.converged);
            worst_weights = worst_weights.max(relative(&got.weights, &flat(&case["weights"])));
            worst_weights = worst_weights.max(relative(&got.nu, &numbers(&case["nu"])));
        }
        for case in input["variance"].as_array().unwrap() {
            let tapers = case["tapers"].as_u64().unwrap() as usize;
            let got = jackknife_log_variance(
                &yk[..tapers * length],
                &eigvals[..tapers],
                sides(&case["sides"]),
                case["adaptive"].as_bool().unwrap(),
            )
            .unwrap();
            worst_variance = worst_variance.max(relative(&got, &numbers(&case["variance"])));
        }
    }
    assert!(worst_weights < 1e-13, "weights differ by {worst_weights}");
    assert!(
        worst_variance < 1e-11,
        "variances differ by {worst_variance}"
    );
}

#[test]
fn malformed_transforms_are_rejected() {
    let yk = vec![Complex64::new(1.0, 0.0); 12];
    assert!(jackknife_log_variance(&yk, &[0.9; 5], Sides::OneSided, true).is_err());
    assert!(jackknife_log_variance(&yk[..4], &[0.9], Sides::OneSided, true).is_err());
    assert!(jackknife_log_variance(&yk, &[0.9, -0.1, 0.5], Sides::OneSided, false).is_err());
    assert!(adaptive_taper_weights(&[], &[], Sides::TwoSided, 150).is_err());
}
