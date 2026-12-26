// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Randomized PCA, ARPACK and automatic solver selection against scikit-learn.

use serde_json::Value;

use dsplib_decomposition::{
    FittedPca, PcaComponents, PcaOptions, PcaSolver, PowerIterationNormalizer,
};

fn floats(value: &Value) -> Vec<f64> {
    match value.as_array() {
        Some(values) => values.iter().map(|x| x.as_f64().unwrap()).collect(),
        None => vec![value.as_f64().unwrap()],
    }
}

/// The input of the reference script: small integers over 64, scaled by powers of two.
fn data(n_samples: usize, n_features: usize, offset: usize) -> Vec<f64> {
    let mut values = Vec::with_capacity(n_samples * n_features);
    for i in 0..n_samples {
        for j in 0..n_features {
            let mixed = (i * 131 + j * 71 + ((i * j) % 97) * 17 + (i * i) % 89 * 5 + offset) % 257;
            let scale = 0.5_f64.powi((j / 8) as i32);
            values.push((mixed as f64 - 128.0) / 64.0 * scale);
        }
    }
    values
}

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
        "/tests/data/pca_solvers_reference.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the reference")).unwrap();
    assert_eq!(reference["versions"]["scikit-learn"], "1.9.1");
    reference
}

fn options(arguments: &Value) -> PcaOptions {
    let count = |key: &str| arguments[key].as_u64().map(|value| value as usize);
    PcaOptions {
        n_components: count("n_components").map_or(PcaComponents::All, PcaComponents::Count),
        whiten: arguments["whiten"].as_bool().unwrap_or(false),
        svd_solver: match arguments["svd_solver"].as_str() {
            None => PcaSolver::Auto,
            Some("randomized") => PcaSolver::Randomized,
            Some("arpack") => PcaSolver::Arpack,
            Some(other) => panic!("unexpected solver {other}"),
        },
        iterated_power: count("iterated_power"),
        n_oversamples: count("n_oversamples").unwrap_or(10),
        power_iteration_normalizer: match arguments["power_iteration_normalizer"].as_str() {
            None | Some("auto") => PowerIterationNormalizer::Auto,
            Some("QR") => PowerIterationNormalizer::Qr,
            Some("LU") => PowerIterationNormalizer::Lu,
            Some("none") => PowerIterationNormalizer::None,
            Some(other) => panic!("unexpected normalizer {other}"),
        },
        random_state: arguments["random_state"].as_u64().unwrap() as u32,
    }
}

#[test]
fn generated_input_matches_reference() {
    let reference = reference();
    let rows = data(5, 20, 3);
    assert_eq!(&rows[4 * 20..], floats(&reference["probe"]).as_slice());
}

#[test]
fn truncated_solvers_match_reference() {
    let reference = reference();
    let mut largest = [0.0_f64; 3];
    let mut seen = [0_usize; 3];
    for case in reference["cases"].as_array().unwrap() {
        let shape = case["shape"].as_str().unwrap();
        let sizes = &reference["shapes"][shape];
        let size = |index: usize| sizes[index].as_u64().unwrap() as usize;
        let (n_samples, n_features) = (size(0), size(1));
        let x = data(n_samples, n_features, size(2));
        let options = options(&case["arguments"]);
        let what = format!("{shape} {}", case["arguments"]);
        let solver = case["fit_svd_solver"].as_str().unwrap();
        let slot = match solver {
            "randomized" => 0,
            "arpack" => 1,
            _ => 2,
        };
        seen[slot] += 1;
        let fit = FittedPca::fit(&x, n_samples, n_features, &options);
        #[cfg(not(feature = "arpack"))]
        if solver == "arpack" {
            let error = fit.unwrap_err();
            assert!(
                matches!(error, dsplib_decomposition::DspError::Invalid(ref message)
                if message.contains("`arpack` Cargo feature")),
                "{what}: {error}"
            );
            continue;
        }
        let model = fit.unwrap();
        assert_eq!(model.n_components, case["n_components"], "{what}");
        let mut check = |ours: &[f64], key: &str| {
            let error = worst(ours, &floats(&case[key]));
            largest[slot] = largest[slot].max(error);
            assert!(error < 1e-10, "{what} {key}: {error:e}");
        };
        assert!(worst(&model.mean, &floats(&reference["means"][shape])) < 1e-13);
        check(&model.components, "components");
        check(&model.explained_variance, "explained_variance");
        check(&model.explained_variance_ratio, "explained_variance_ratio");
        check(&model.singular_values, "singular_values");
        // The bound is absolute. A full-rank fit leaves only rounding as noise.
        let noise = case["noise_variance"].as_f64().unwrap();
        assert!((model.noise_variance - noise).abs() < 1e-12, "{what}");
        check(&model.transform(&x[..4 * n_features]).unwrap(), "transform");
    }
    println!(
        "randomized worst={:.3e} dense worst={:.3e}",
        largest[0], largest[2]
    );
    #[cfg(feature = "arpack")]
    println!("ARPACK worst={:.3e}", largest[1]);
    assert_eq!(seen, [52, 9, 2]);
}

#[test]
fn a_seed_reproduces_the_randomized_fit_and_another_changes_it() {
    let x = data(120, 40, 3);
    let fit = |random_state| {
        let options = PcaOptions {
            n_components: PcaComponents::Count(3),
            svd_solver: PcaSolver::Randomized,
            iterated_power: Some(0),
            n_oversamples: 0,
            random_state,
            ..PcaOptions::default()
        };
        FittedPca::fit(&x, 120, 40, &options).unwrap()
    };
    assert_eq!(fit(4), fit(4));
    assert_ne!(fit(4).components, fit(5).components);
}

#[test]
fn truncated_solvers_reject_unsupported_component_settings() {
    let x = data(40, 90, 11);
    let fit = |n_components, svd_solver| {
        let options = PcaOptions {
            n_components,
            svd_solver,
            ..PcaOptions::default()
        };
        FittedPca::fit(&x, 40, 90, &options)
    };
    assert!(fit(PcaComponents::Count(40), PcaSolver::Arpack).is_err());
    assert!(fit(PcaComponents::Count(0), PcaSolver::Arpack).is_err());
    assert!(fit(PcaComponents::Count(0), PcaSolver::Randomized).is_err());
    assert!(fit(PcaComponents::Mle, PcaSolver::Randomized).is_err());
    assert!(fit(PcaComponents::VarianceFraction(0.5), PcaSolver::Randomized).is_err());
    assert!(fit(PcaComponents::Count(40), PcaSolver::Randomized).is_ok());
}
