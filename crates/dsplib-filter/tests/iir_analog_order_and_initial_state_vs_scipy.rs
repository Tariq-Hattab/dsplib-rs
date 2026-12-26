// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Analog filter order selection and second-order section initial states against SciPy.

use serde_json::Value;

use dsplib_filter::primitives::design::order::{FamilyKind, estimate_order_analog};
use dsplib_filter::sosfilt;

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/iir_analog_order_and_initial_state_reference_scipy.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    reference
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn analog_order_estimates_match_reference() {
    let reference = reference();
    let cases = reference["orders"].as_array().unwrap();
    let mut worst = 0.0_f64;
    for case in cases {
        let kind: FamilyKind = serde_json::from_value(case["kind"].clone()).unwrap();
        let edges = |key: &str| {
            let values = numbers(&case[key]);
            (values[0], values.get(1).copied())
        };
        let estimate = estimate_order_analog(
            kind,
            edges("wp"),
            edges("ws"),
            case["gpass"].as_f64().unwrap(),
            case["gstop"].as_f64().unwrap(),
        )
        .unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(
            estimate.order as u64,
            case["order"].as_u64().unwrap(),
            "{case}"
        );
        let want = numbers(&case["wn"]);
        let mut got = vec![estimate.cutoff_hz.0];
        got.extend(estimate.cutoff_hz.1);
        assert_eq!(got.len(), want.len(), "{case}");
        for (a, b) in got.iter().zip(&want) {
            let error = (a - b).abs() / b.abs();
            assert!(error.is_finite(), "{case}: {a} vs {b}");
            if error > 1e-12 {
                println!("{} {} {}: {a} vs {b}", case["kind"], case["wp"], case["ws"]);
            }
            worst = worst.max(error);
        }
    }
    println!("analog orders {} cases, cutoff {worst:e}", cases.len());
    println!(
        "MEASURED iir_analog_order_and_initial_state_vs_scipy::estimate_order_analog_cutoff {worst:e}"
    );
    assert!(worst <= CUTOFF_BOUND, "{worst:e}");
}

#[test]
fn sosfilt_with_a_given_state_matches_reference() {
    let reference = reference();
    let x = numbers(&reference["x"]);
    let pairs = |value: &Value| -> Vec<[f64; 2]> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|row| numbers(row).try_into().unwrap())
            .collect()
    };
    let (mut worst, mut equal) = (0.0_f64, 0);
    let cases = reference["sosfilt"].as_array().unwrap();
    for case in cases {
        let sections: Vec<[f64; 6]> = case["sos"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| numbers(row).try_into().unwrap())
            .collect();
        let zi = pairs(&case["zi"]);
        let got = sosfilt(&sections, &x, Some(&zi)).unwrap();
        let (want, want_state) = (numbers(&case["y"]), pairs(&case["zf"]));
        equal += usize::from(got.output == want && got.final_state == want_state);
        let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (a, b) in got.output.iter().zip(&want) {
            worst = worst.max((a - b).abs() / scale);
        }
        for (a, b) in got
            .final_state
            .iter()
            .flatten()
            .zip(want_state.iter().flatten())
        {
            worst = worst.max((a - b).abs() / scale);
        }
        if case["state"] == "rest" {
            assert_eq!(got, sosfilt(&sections, &x, None).unwrap());
        }
    }
    println!("sosfilt {worst:e}, bit-equal {equal} of {}", cases.len());
    assert_eq!(equal, cases.len(), "{worst:e}");
    let section = [[1.0, 0.0, 0.0, 2.0, 0.0, 0.0]];
    assert!(sosfilt(&section, &x, None).is_err());
    assert!(sosfilt(&[], &x, None).is_err());
    let unit = [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]];
    assert!(sosfilt(&unit, &x, Some(&[])).is_err());
}

/// The largest accepted relative difference from SciPy's cutoffs. The bound allows
/// for the rounding of another math library.
const CUTOFF_BOUND: f64 = 1e-13;
