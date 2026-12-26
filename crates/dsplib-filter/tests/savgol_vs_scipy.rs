// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Savitzky-Golay coefficients, even windows and derivatives against SciPy.

use std::sync::atomic::AtomicBool;

use dsplib_filter::{
    CoefficientOrder, Planar, SavitzkyGolay, SignalBlockLimits, savgol_coeffs, savitzky_golay,
};

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Largest difference relative to the reference's largest magnitude.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1e-300);
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0_f64, f64::max)
        / scale
}

#[test]
fn even_windows_and_coefficients_match_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/savgol_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let delta = reference["delta"].as_f64().unwrap();
    let signal = numbers(&reference["signal"]);
    let input = Planar::new(&signal, 1).unwrap();
    let limits = SignalBlockLimits {
        max_channels: 1,
        max_frames: 64,
        max_block_bytes: 1 << 20,
    };
    let cancel = AtomicBool::new(false);
    let mut worst = 0.0_f64;
    for case in reference["filters"].as_array().unwrap() {
        let settings = SavitzkyGolay {
            window: case["window"].as_u64().unwrap() as usize,
            order: case["order"].as_u64().unwrap() as usize,
            derivative: case["derivative"].as_u64().unwrap() as usize,
            sample_interval: delta,
            boundary: serde_json::from_value(case["boundary"].clone()).unwrap(),
        };
        let got = savitzky_golay(input, &limits, &settings, &cancel).unwrap();
        let want = numbers(&case["output"]);
        if want.iter().all(|v| *v == 0.0) {
            assert!(got.samples().iter().all(|v| *v == 0.0), "{settings:?}");
            continue;
        }
        let error = relative_error(got.samples(), &want);
        assert!(error < 1e-10, "{settings:?}: {error}");
        worst = worst.max(error);
    }
    for case in reference["coefficients"].as_array().unwrap() {
        let order = match case["use"].as_str().unwrap() {
            "conv" => CoefficientOrder::Convolution,
            _ => CoefficientOrder::Dot,
        };
        let got = savgol_coeffs(
            case["window"].as_u64().unwrap() as usize,
            case["order"].as_u64().unwrap() as usize,
            case["derivative"].as_u64().unwrap() as usize,
            delta,
            case["position"].as_f64(),
            order,
        )
        .unwrap();
        let error = relative_error(&got, &numbers(&case["coefficients"]));
        assert!(error < 1e-10, "{case}: {error}");
        worst = worst.max(error);
    }
    println!("SAVGOL_ERRORS worst {worst:e}");
    println!("MEASURED savgol_vs_scipy::even_windows_and_coefficients {worst:e}");
}
