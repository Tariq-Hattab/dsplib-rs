// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Prony and Steiglitz-McBride fits and ringing reduction against meegkit.

use std::sync::atomic::AtomicBool;

use serde_json::Value;

use dsplib_filter::primitives::transients::ringing_suppression::RingingSuppression;
use dsplib_filter::ringing_suppression;
use dsplib_filter::{
    PlanarBuf, SignalBlockLimits, SteiglitzMcBrideOptions, SteiglitzMcBrideStart, prony,
    steiglitz_mcbride,
};

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/reduce_ringing_reference.json"
    );
    let value: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the meegkit reference")).unwrap();
    assert_eq!(
        value["meegkit_version"], "0.2.0",
        "references were made with another meegkit"
    );
    value
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn count(value: &Value) -> usize {
    value.as_u64().unwrap() as usize
}

/// The largest absolute difference of two coefficient lists of one length.
fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0, f64::max)
}

#[test]
fn prony_matches_reference() {
    let reference = reference();
    let mut largest = 0.0_f64;
    for case in reference["prony"].as_array().unwrap() {
        let fit = prony(&numbers(&case["h"]), count(&case["nb"]), count(&case["na"])).unwrap();
        let error = worst(&fit.numerator, &numbers(&case["b"]))
            .max(worst(&fit.denominator, &numbers(&case["a"])));
        println!(
            "PRONY nb {} na {} samples {} error {error:e}",
            case["nb"],
            case["na"],
            numbers(&case["h"]).len()
        );
        largest = largest.max(error);
    }
    // Measured 2.9e-15 on coefficients of order one.
    assert!(largest < 2e-14, "{largest:e}");
}

#[test]
fn stmcb_matches_reference() {
    let reference = reference();
    let mut largest_low = 0.0_f64;
    let mut largest_high = 0.0_f64;
    for case in reference["stmcb"].as_array().unwrap() {
        let start = match case["start"].as_str().unwrap() {
            // meegkit starts from a constant denominator, which cancels.
            "default" => SteiglitzMcBrideStart::Unit,
            "prony" => SteiglitzMcBrideStart::Prony,
            "given" => SteiglitzMcBrideStart::Given(numbers(&case["a_in"])),
            other => panic!("unknown start {other}"),
        };
        let options = SteiglitzMcBrideOptions {
            iterations: count(&case["niter"]),
            start,
        };
        let (q, p) = (count(&case["q"]), count(&case["p"]));
        let fit = steiglitz_mcbride(&numbers(&case["x"]), None, q, p, &options).unwrap();
        let error = worst(&fit.numerator, &numbers(&case["b"]))
            .max(worst(&fit.denominator, &numbers(&case["a"])));
        println!(
            "STMCB q {q} p {p} niter {} start {} error {error:e}",
            case["niter"], case["start"]
        );
        if p + q > 8 {
            largest_high = largest_high.max(error);
        } else {
            largest_low = largest_low.max(error);
        }
    }
    // Measured 7.8e-15 up to order 5. Measured 2.8e-13 for the fit with 8 zeros
    // and 8 poles in 20 passes. Its poles reach a radius of 0.99.
    assert!(largest_low < 1e-13, "{largest_low:e}");
    assert!(largest_high < 5e-12, "{largest_high:e}");
}

#[test]
fn reduce_ringing_matches_reference() {
    let reference = reference();
    let ringing = &reference["reduce_ringing"];
    let rows: Vec<Vec<f64>> = ringing["x"]
        .as_array()
        .unwrap()
        .iter()
        .map(numbers)
        .collect();
    let block = PlanarBuf::from_rows(&rows).unwrap();
    let events: Vec<usize> = ringing["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(count)
        .collect();
    let limits = SignalBlockLimits {
        max_channels: 8,
        max_frames: 4096,
        max_block_bytes: 1 << 20,
    };
    let cancel = AtomicBool::new(false);
    let mut errors = Vec::new();
    for case in ringing["cases"].as_array().unwrap() {
        let options = RingingSuppression {
            fit_samples: count(&case["n_samples"]),
            lead_samples: count(&case["extra"]),
            ..RingingSuppression::default()
        };
        let cleaned =
            ringing_suppression(block.view(), &events, &options, &limits, &cancel).unwrap();
        let want: Vec<Vec<f64>> = case["y"].as_array().unwrap().iter().map(numbers).collect();
        let mut error = 0.0_f64;
        for (channel, want) in want.iter().enumerate() {
            let got = cleaned.channel(channel);
            error = error.max(worst(got, want));
            // Outside the fitted spans both keep the input, bit for bit.
            for (index, value) in got.iter().enumerate() {
                if *value == rows[channel][index] {
                    assert_eq!(want[index], *value);
                }
            }
        }
        println!(
            "REDUCE_RINGING n_samples {} extra {} error {error:e}",
            case["n_samples"], case["extra"]
        );
        errors.push(error);
    }
    // The samples are of order one. Measured 1.2e-13 with 60 samples, where
    // every fit is well conditioned. Measured 2.9e-8 with 100.
    assert!(errors[1] < 5e-12, "{:e}", errors[1]);
    // The fit at 520 spans the event at 580. Its design has a condition number
    // near 1e8. NumPy's two solvers differ there by up to 1.3e-6.
    assert!(errors[0] < 2e-6, "{:e}", errors[0]);
}
