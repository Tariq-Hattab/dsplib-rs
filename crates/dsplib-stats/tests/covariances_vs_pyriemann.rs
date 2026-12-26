// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `covariances` against `covariances` of pyriemann 0.12, with scikit-learn 1.9.1.

use dsplib_core::{DspError, Planar, PlanarBuf};
use dsplib_stats::covariance::{
    CovarianceEstimator, CovarianceEstimatorOptions, TylerNorm, covariances,
};
use serde_json::{Value, from_value, json, to_value};

fn numbers(value: &Value) -> Vec<f64> {
    let values = value.as_array().expect("a list");
    values
        .iter()
        .map(|v| v.as_f64().expect("a number"))
        .collect()
}

const NAMES: [&str; 10] = [
    "corr", "cov", "hub", "lwf", "mcd", "oas", "sch", "scm", "stu", "tyl",
];

fn estimator(name: &str) -> CovarianceEstimator {
    from_value(json!(name)).expect("a name of pyriemann")
}

/// The keywords of pyriemann as options.
fn options(keywords: &Value) -> CovarianceEstimatorOptions {
    let mut options = CovarianceEstimatorOptions::default();
    for (key, value) in keywords.as_object().expect("the keywords") {
        let number = || value.as_f64().expect("a number");
        match key.as_str() {
            "q" => options.huber_fraction = number(),
            "nu" => options.student_freedom = number(),
            "tol" => options.tolerance = number(),
            "n_iter_max" => options.max_iterations = number() as usize,
            "assume_centered" => options.assume_centered = value == true,
            "norm" => options.tyler_norm = from_value(value.clone()).expect("a norm"),
            "random_state" => options.seed = number() as u32,
            "support_fraction" => options.support_fraction = Some(number()),
            other => panic!("unknown keyword {other}"),
        }
    }
    options
}

#[test]
fn huber_with_all_samples_clean_matches_population_covariance() {
    let data = Planar::new(&[1., 2., 3., 4., 1., 4., 2., 1.], 2).unwrap();
    let settings = options(&json!({"q": 1.0}));
    let got = covariances(data, CovarianceEstimator::Hub, &settings).unwrap();
    // NumPy cov with bias=True divides by the number of samples.
    assert_eq!(got, [1.25, -0.25, -0.25, 1.5]);
}

#[test]
fn every_estimator_matches_pyriemann() {
    let reference: Value =
        serde_json::from_str(include_str!("data/covariances_reference_pyriemann.json"))
            .expect("read the reference");
    let mut seen = [0_usize; 10];
    let mut worst = [0.0_f64; 10];
    for case in reference["cases"].as_array().expect("the cases") {
        let name = case["estimator"].as_str().expect("a name");
        let label = case["input"].as_str().expect("an input");
        let rows = reference["inputs"][label].as_array().expect("the rows");
        let data = PlanarBuf::from_rows(rows.iter().map(numbers)).expect("equal rows");
        let got = covariances(data.view(), estimator(name), &options(&case["keywords"]))
            .expect("valid data");
        let rows = case["matrix"].as_array().expect("a matrix");
        let want: Vec<f64> = rows.iter().flat_map(numbers).collect();
        assert_eq!(got.len(), want.len());
        assert!(got.iter().all(|v| v.is_finite()));
        let scale = want.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        let index = NAMES.iter().position(|n| *n == name).expect("a known name");
        seen[index] += 1;
        for (a, b) in got.iter().zip(&want) {
            worst[index] = worst[index].max((a - b).abs() / scale);
        }
    }
    for ((name, count), error) in NAMES.iter().zip(seen).zip(worst) {
        let bound = if *name == "hub" { 1e-12 } else { 1e-14 };
        assert!(count >= 4, "{name}: {count} cases");
        assert!(error < bound, "{name}: {error:e}");
    }
}

#[test]
fn defaults_and_names_are_those_of_pyriemann() {
    assert_eq!(CovarianceEstimator::default(), estimator("cov"));
    for name in NAMES {
        assert_eq!(to_value(estimator(name)).expect("a name"), name);
    }
    let defaults = CovarianceEstimatorOptions::default();
    assert_eq!(
        options(&json!({"nu": 5, "q": 0.9, "n_iter_max": 50, "norm": "trace"})),
        defaults
    );
    let text = serde_json::to_string(&defaults).expect("options as text");
    let back: CovarianceEstimatorOptions = serde_json::from_str(&text).expect("the same options");
    assert_eq!(back, defaults);
}

#[test]
fn invalid_input_is_an_error() {
    let defaults = CovarianceEstimatorOptions::default();
    let samples = [1.0, 2.0, 4.0, 0.0, 3.0, 1.0, 1.5, 0.5];
    let data = Planar::new(&samples, 2).expect("two channels");
    for name in NAMES {
        let broken = [1.0, f64::NAN, 2.0, 3.0];
        let broken = Planar::new(&broken, 2).expect("two channels");
        let result = covariances(broken, estimator(name), &defaults);
        assert!(matches!(result, Err(DspError::NonFinite(_))), "{name}");
    }
    let rejected = |data: Planar<'_>, name: &str, options: &CovarianceEstimatorOptions| {
        matches!(
            covariances(data, estimator(name), options),
            Err(DspError::Invalid(_))
        )
    };
    for (name, keywords) in [
        ("hub", json!({"q": 0.0})),
        ("hub", json!({"q": 1.5})),
        ("stu", json!({"nu": 0.0})),
        ("mcd", json!({"support_fraction": 0.0})),
        ("mcd", json!({"support_fraction": 1.5})),
    ] {
        assert!(
            rejected(data, name, &options(&keywords)),
            "{name} {keywords}"
        );
        // Another estimator ignores the setting.
        assert!(!rejected(data, "cov", &options(&keywords)));
    }
    let one = Planar::new(&samples[..2], 2).expect("one sample");
    for name in ["cov", "mcd"] {
        assert!(rejected(one, name, &defaults), "{name}");
    }
    let constant = [1.0, 1.0, 1.0, 1.0, 2.0, 3.0];
    let constant = Planar::new(&constant, 2).expect("two channels");
    assert!(rejected(constant, "corr", &defaults));
}

#[test]
fn a_determinant_norm_gives_a_determinant_of_one() {
    let samples = [1.0, -2.0, 4.0, 0.5, 3.0, 1.0, 1.5, -0.5, 2.0, -3.0];
    let data = Planar::new(&samples, 2).expect("two channels");
    let options = CovarianceEstimatorOptions {
        tyler_norm: TylerNorm::Determinant,
        ..Default::default()
    };
    let m = covariances(data, CovarianceEstimator::Tyl, &options).expect("valid data");
    assert!((m[0] * m[3] - m[1] * m[2] - 1.0).abs() < 1e-13);
}
