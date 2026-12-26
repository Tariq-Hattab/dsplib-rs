// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! PCA against scikit-learn and regression against MNE and NumPy.

#![cfg(feature = "decomposition")]

use std::sync::atomic::AtomicBool;

use dsplib::{
    FittedPca, IncrementalPca, PcaOptions, Planar, RegressionCentering, RegressionSolver,
    SignalBlockLimits, cca_separation, cca_separation_with_lag, fit_regression_denoise,
    fit_regression_denoise_with,
};
use serde_json::Value;

fn floats(value: &Value) -> Vec<f64> {
    match value.as_array() {
        Some(values) => values.iter().map(|x| x.as_f64().unwrap()).collect(),
        None => vec![value.as_f64().unwrap()],
    }
}

/// The largest difference over the largest reference magnitude.
fn worst(ours: &[f64], theirs: &[f64]) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    let scale = theirs.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let error = ours
        .iter()
        .zip(theirs)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    if scale == 0.0 { error } else { error / scale }
}

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/pca_regression_reference.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the reference")).unwrap();
    assert_eq!(reference["sklearn_version"], "1.9.1");
    assert_eq!(reference["mne_version"], "1.11.0");
    reference
}

#[test]
fn pca_matches_reference() {
    let reference = reference();
    let mut largest = 0.0_f64;
    let mut model_largest = 0.0_f64;
    for case in reference["pca"].as_array().unwrap() {
        let data = &reference["datasets"][case["data"].as_str().unwrap()];
        let x = floats(&data["values"]);
        let n_samples = data["shape"][0].as_u64().unwrap() as usize;
        let n_features = data["shape"][1].as_u64().unwrap() as usize;
        let options: PcaOptions = serde_json::from_value(case["options"].clone()).unwrap();
        let what = format!("{} {options:?}", case["data"]);
        let model = FittedPca::fit(&x, n_samples, n_features, &options).unwrap();
        assert_eq!(
            model.n_components as u64,
            case["n_components"].as_u64().unwrap(),
            "{what}"
        );
        let mut check = |ours: &[f64], key: &str| {
            let error = worst(ours, &floats(&case[key]));
            // Measured 1.7e-11.
            assert!(error < 1e-9, "{what}: {key} differs by {error}");
            largest = largest.max(error);
        };
        check(&model.mean, "mean");
        check(&model.components, "components");
        check(&model.explained_variance, "explained_variance");
        check(&model.explained_variance_ratio, "explained_variance_ratio");
        check(&model.singular_values, "singular_values");
        check(&[model.noise_variance], "noise_variance");
        let head = &x[..5 * n_features];
        let scores = model.transform(head).unwrap();
        check(&scores, "transform");
        check(
            &model.inverse_transform(&scores).unwrap(),
            "inverse_transform",
        );
        check(&model.get_covariance(), "covariance");
        // Without noise variance a rank-deficient covariance has no inverse.
        if case["data"] != "wide" || model.noise_variance > 0.0 {
            let mut check = |ours: &[f64], key: &str| {
                let error = worst(ours, &floats(&case[key]));
                // A whitened model squares the covariance's condition number.
                // Measured 2.9e-6.
                assert!(error < 1e-4, "{what}: {key} differs by {error}");
                model_largest = model_largest.max(error);
            };
            check(&model.get_precision().unwrap(), "precision");
            check(&model.score_samples(head).unwrap(), "score_samples");
            check(&[model.score(&x).unwrap()], "score");
        }
    }
    println!("PCA worst={largest:.3e} probabilistic worst={model_largest:.3e}");
    let x = floats(&reference["datasets"]["wide"]["values"]);
    let many = PcaOptions {
        n_components: dsplib::PcaComponents::Count(7),
        ..PcaOptions::default()
    };
    assert!(FittedPca::fit(&x, 6, 8, &many).is_err());
    let mle = PcaOptions {
        n_components: dsplib::PcaComponents::Mle,
        ..PcaOptions::default()
    };
    assert!(FittedPca::fit(&x, 6, 8, &mle).is_err());
}

#[test]
fn incremental_pca_matches_reference() {
    let reference = reference();
    let data = &reference["datasets"]["tall"];
    let x = floats(&data["values"]);
    let (n_samples, n_features) = (80, 6);
    let mut largest = 0.0_f64;
    for case in reference["incremental"].as_array().unwrap() {
        let mut fitter = IncrementalPca::new(
            case["n_components"].as_u64().map(|v| v as usize),
            case["whiten"].as_bool().unwrap(),
            case["batch_size"].as_u64().map(|v| v as usize),
        );
        fitter.fit(&x, n_samples, n_features).unwrap();
        let model = fitter.model().unwrap();
        assert_eq!(
            model.n_samples as u64,
            case["n_samples_seen"].as_u64().unwrap()
        );
        let mut check = |ours: &[f64], key: &str| {
            let error = worst(ours, &floats(&case[key]));
            // Measured 7.4e-14.
            assert!(error < 1e-11, "{key} differs by {error}");
            largest = largest.max(error);
        };
        check(&model.mean, "mean");
        check(fitter.var(), "var");
        check(&model.components, "components");
        check(&model.explained_variance, "explained_variance");
        check(&model.explained_variance_ratio, "explained_variance_ratio");
        check(&model.singular_values, "singular_values");
        check(&[model.noise_variance], "noise_variance");
        let scores = model.transform(&x[..5 * n_features]).unwrap();
        check(&scores, "transform");
        check(
            &model.inverse_transform(&scores).unwrap(),
            "inverse_transform",
        );
    }
    println!("INCREMENTAL_PCA worst={largest:.3e}");
}

#[test]
fn regression_solvers_match_reference() {
    let reference = reference();
    let case = &reference["regression"];
    let eeg = floats(&case["eeg"]);
    let eog = floats(&case["eog"]);
    let frames = case["frames"].as_u64().unwrap() as usize;
    let input = Planar::new(&eeg, 4).unwrap();
    let references = Planar::new(&eog, 2).unwrap();
    let limits = SignalBlockLimits {
        max_channels: 8,
        max_frames: frames,
        max_block_bytes: 1 << 20,
    };
    let cancel = AtomicBool::new(false);
    let whole = vec![std::ops::Range {
        start: 0,
        end: frames,
    }];
    let solved = fit_regression_denoise_with(
        input,
        references,
        &limits,
        4,
        &whole,
        RegressionSolver::Solve,
        &cancel,
    )
    .unwrap();
    let raw = worst(&solved.coefficients, &floats(&case["raw_coef"]));
    let cleaned = solved
        .apply(
            input,
            references,
            &limits,
            RegressionCentering::Fit,
            &cancel,
        )
        .unwrap();
    let applied = worst(cleaned.samples(), &floats(&case["raw_cleaned"]));
    // The default solver gives the same model on a full-rank Gram matrix.
    let default =
        fit_regression_denoise(input, references, &limits, 4, 0..frames, &cancel).unwrap();
    let same = worst(&default.coefficients, &solved.coefficients);

    let epoch = case["epoch_frames"].as_u64().unwrap() as usize;
    let epochs: Vec<_> = (0..frames / epoch)
        .map(|index| index * epoch..(index + 1) * epoch)
        .collect();
    let by_epoch = fit_regression_denoise_with(
        input,
        references,
        &limits,
        4,
        &epochs,
        RegressionSolver::Solve,
        &cancel,
    )
    .unwrap();
    let epoched = worst(&by_epoch.coefficients, &floats(&case["epoch_coef"]));
    println!(
        "REGRESSION raw={raw:.3e} applied={applied:.3e} default={same:.3e} epochs={epoched:.3e}"
    );
    // Measured 1.3e-15 at most.
    assert!(raw < 1e-12 && applied < 1e-12 && same < 1e-12 && epoched < 1e-12);

    // With a duplicated regressor, the cutoff decides the rank.
    let mut three = eog.clone();
    three.extend_from_slice(&eog[..frames]);
    let duplicated = Planar::new(&three, 3).unwrap();
    let mut largest = 0.0_f64;
    for cutoff in case["cutoff"].as_array().unwrap() {
        let model = fit_regression_denoise_with(
            input,
            duplicated,
            &limits,
            4,
            &whole,
            RegressionSolver::PseudoinverseCutoff(cutoff["rcond"].as_f64().unwrap()),
            &cancel,
        )
        .unwrap();
        largest = largest.max(worst(&model.coefficients, &floats(&cutoff["coef"])));
    }
    println!("REGRESSION_CUTOFF worst={largest:.3e}");
    // Measured 1.4e-15.
    assert!(largest < 1e-12, "{largest}");
    assert!(
        fit_regression_denoise_with(
            input,
            duplicated,
            &limits,
            4,
            &whole,
            RegressionSolver::PseudoinverseCutoff(-1.0),
            &cancel,
        )
        .is_err()
    );
}

#[test]
fn a_cca_lag_of_one_is_the_default_and_other_lags_differ() {
    let reference = reference();
    let eeg = floats(&reference["regression"]["eeg"]);
    let input = Planar::new(&eeg, 4).unwrap();
    let limits = SignalBlockLimits {
        max_channels: 8,
        max_frames: 600,
        max_block_bytes: 1 << 20,
    };
    let cancel = AtomicBool::new(false);
    let default = cca_separation(input, &limits, &cancel).unwrap();
    let one = cca_separation_with_lag(input, 1, &limits, &cancel).unwrap();
    assert_eq!(default.correlations(), one.correlations());
    assert_eq!(default.unmixing(), one.unmixing());
    let five = cca_separation_with_lag(input, 5, &limits, &cancel).unwrap();
    assert_ne!(five.correlations(), one.correlations());
    assert!(five.correlations().iter().all(|r| (0.0..=1.0).contains(r)));
    assert!(cca_separation_with_lag(input, 0, &limits, &cancel).is_err());
}
