// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Denoising source separation and detrending options against meegkit.

#![cfg(feature = "decomposition")]

use std::sync::atomic::AtomicBool;

use dsplib::{
    DetrendBasis, DetrendOptions, DssOptions, DssRotation, Planar, PlanarBuf, SignalBlockLimits,
    detrend, detrend_trials, dss_from_covariances, dss_from_trials,
};
use faer::Mat;
use serde_json::Value;

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/dss_detrend_options_reference.json"
    );
    let value: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the meegkit reference")).unwrap();
    assert_eq!(
        value["meegkit_version"], "0.2.0",
        "references were made with another meegkit"
    );
    value
}

fn rows(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
        .collect()
}

fn matrix(value: &Value) -> Mat<f64> {
    let rows = rows(value);
    Mat::from_fn(rows.len(), rows[0].len(), |r, c| rows[r][c])
}

fn block(value: &Value) -> PlanarBuf {
    PlanarBuf::from_rows(rows(value)).unwrap()
}

/// The largest error of a `dss_from_covariances` result against meegkit's, relative to the
/// largest reference value of each output. An eigenvector's sign is arbitrary.
fn dss_error(got: &DssRotation, case: &Value) -> f64 {
    let rotation = matrix(&case["todss"]);
    let rotation_inverse = matrix(&case["fromdss"]);
    assert_eq!(
        (got.rotation.nrows(), got.rotation.ncols()),
        (rotation.nrows(), rotation.ncols())
    );
    let unmixing = got.rotation_inverse.as_ref().expect("the unmixing matrix");
    let largest = |m: &Mat<f64>| {
        (0..m.ncols())
            .flat_map(|c| (0..m.nrows()).map(move |r| (r, c)))
            .fold(0.0_f64, |most, (r, c)| most.max(m[(r, c)].abs()))
    };
    let mut worst = 0.0_f64;
    for component in 0..rotation.ncols() {
        let dot: f64 = (0..rotation.nrows())
            .map(|r| got.rotation[(r, component)] * rotation[(r, component)])
            .sum();
        let sign = dot.signum();
        for r in 0..rotation.nrows() {
            assert!(sign.is_finite() && got.rotation[(r, component)].is_finite());
            assert!(unmixing[(component, r)].is_finite());
            worst = worst.max(
                (sign * got.rotation[(r, component)] - rotation[(r, component)]).abs()
                    / largest(&rotation),
            );
            worst = worst.max(
                (sign * unmixing[(component, r)] - rotation_inverse[(component, r)]).abs()
                    / largest(&rotation_inverse),
            );
        }
    }
    for (got, name) in [(&got.series_power, "pwr0"), (&got.biased_power, "pwr1")] {
        let want: Vec<f64> = case[name]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert_eq!(got.len(), want.len());
        for (a, b) in got.iter().zip(&want) {
            assert!(a.is_finite(), "{name}: {a} vs {b}");
            worst = worst.max((a - b).abs() / b);
        }
    }
    worst
}

fn options(case: &Value) -> DssOptions {
    DssOptions {
        keep: case["keep"].as_u64().map(|v| v as usize),
        threshold: case["threshold"].as_f64().unwrap(),
        unmixing: true,
    }
}

#[test]
fn covariance_dss_keep_and_threshold_match_reference() {
    let value = reference();
    let (c0, c1) = (matrix(&value["dss0"]["c0"]), matrix(&value["dss0"]["c1"]));
    for case in value["dss0"]["cases"].as_array().unwrap() {
        let fit = dss_from_covariances(&c0, &c1, &options(case)).unwrap();
        let error = dss_error(&fit, case);
        eprintln!("dss_from_covariances {:?}: {error:e}", options(case));
        // Measured: at most 1.3e-13.
        assert!(
            error < 1e-11,
            "dss_from_covariances {:?}: {error:e}",
            options(case)
        );
    }
    let plain = DssOptions {
        unmixing: false,
        ..DssOptions::default()
    };
    assert!(
        dss_from_covariances(&c0, &c1, &plain)
            .unwrap()
            .rotation_inverse
            .is_none()
    );
}

#[test]
fn trial_dss_matches_reference() {
    let value = reference();
    let trials: Vec<PlanarBuf> = value["dss1"]["trials"]
        .as_array()
        .unwrap()
        .iter()
        .map(block)
        .collect();
    let views: Vec<Planar<'_>> = trials.iter().map(PlanarBuf::view).collect();
    for case in value["dss1"]["cases"].as_array().unwrap() {
        let settings = options(case);
        let fit = dss_from_trials(&views, settings.keep, settings.threshold).unwrap();
        let error = dss_error(&fit, case);
        eprintln!("dss_from_trials {settings:?}: {error:e}");
        // Measured: at most 8.5e-14.
        assert!(error < 1e-11, "dss_from_trials {settings:?}: {error:e}");
    }
}

/// The largest difference over the largest reference value.
fn worst(got: &[f64], want: &[Vec<f64>]) -> f64 {
    let scale = want
        .iter()
        .flatten()
        .fold(0.0_f64, |most, v| most.max(v.abs()));
    assert_eq!(got.len(), want.iter().map(Vec::len).sum::<usize>());
    got.iter()
        .zip(want.iter().flatten())
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
        / scale
}

fn detrend_options(case: &Value, custom: &PlanarBuf) -> DetrendOptions {
    DetrendOptions {
        threshold: case["threshold"].as_f64().unwrap(),
        iterations: case["iterations"].as_u64().unwrap() as usize,
        basis: match case["basis"].as_str() {
            None => DetrendBasis::Polynomials,
            Some("sinusoids") => DetrendBasis::Sinusoids,
            Some(_) => DetrendBasis::Custom(custom.clone()),
        },
        ..DetrendOptions::new(case["order"].as_u64().unwrap() as usize)
    }
}

#[test]
fn detrend_options_match_reference() {
    let value = reference();
    let group = &value["detrend"];
    let input = block(&group["input"]);
    let given = block(&group["given_weights"]);
    let custom = block(&group["custom_basis"]);
    let limits = SignalBlockLimits {
        max_channels: 8,
        max_frames: 4096,
        max_block_bytes: 1 << 24,
    };
    let cancel = AtomicBool::new(false);
    for name in [
        "pooled",
        "pooled_one_fit",
        "weights",
        "sinusoids",
        "custom",
        "custom_weights",
    ] {
        let case = &group["cases"][name];
        let weights = case["weighted"].as_bool().unwrap().then(|| given.view());
        let settings = detrend_options(case, &custom);
        let fit = detrend(input.view(), weights, &settings, &limits, 8, &cancel).unwrap();
        let samples = worst(fit.samples.samples(), &rows(&case["samples"]));
        let regressors = worst(&fit.basis.concat(), &rows(&case["regressors"]));
        eprintln!("detrend {name}: samples {samples:e}, basis {regressors:e}");
        // Measured: samples at most 3.2e-16, basis at most 2.0e-15.
        assert!(samples < 1e-13, "detrend {name}: {samples:e}");
        assert!(regressors < 1e-13, "detrend {name} basis: {regressors:e}");
        let want: Vec<f64> = rows(&case["weights"]).concat();
        assert_eq!(fit.weights.samples(), want.as_slice(), "detrend {name}");
    }
    let case = &group["cases"]["trials"];
    let trials: Vec<PlanarBuf> = case["trials"]
        .as_array()
        .unwrap()
        .iter()
        .map(block)
        .collect();
    let views: Vec<Planar<'_>> = trials.iter().map(PlanarBuf::view).collect();
    let settings = detrend_options(case, &custom);
    let fit = detrend_trials(&views, None, &settings, &limits, 8, &cancel).unwrap();
    for (trial, (got, kept)) in fit.samples.iter().zip(&fit.weights).enumerate() {
        let error = worst(got.samples(), &rows(&case["samples"][trial]));
        eprintln!("detrend trial {trial}: {error:e}");
        // Measured 1.4e-16.
        assert!(error < 1e-13, "detrend trial {trial}: {error:e}");
        let want: Vec<f64> = rows(&case["weights"][trial]).concat();
        assert_eq!(kept.samples(), want.as_slice(), "trial {trial}");
    }
    let error = worst(&fit.basis.concat(), &rows(&case["regressors"]));
    assert!(error < 1e-13, "detrend trials basis: {error:e}");
}
