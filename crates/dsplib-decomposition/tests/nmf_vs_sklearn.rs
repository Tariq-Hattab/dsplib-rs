// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! NMF initialization, penalties and beta losses against scikit-learn.

use serde_json::Value;

use dsplib_decomposition::{BetaLoss, MersenneTwister, Nmf, NmfInit, NmfOptions, NmfSolver};

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The input of the reference script: small integers over 64, some set to zero, plus a baseline.
fn data(n_samples: usize, n_features: usize, offset: usize, baseline: f64) -> Vec<f64> {
    let mut values = Vec::with_capacity(n_samples * n_features);
    for i in 0..n_samples {
        for j in 0..n_features {
            let mixed = (i * 131 + j * 71 + ((i * j) % 97) * 17 + (i * i) % 89 * 5 + offset) % 257;
            let kept = if mixed.is_multiple_of(5) { 0 } else { mixed };
            values.push(kept as f64 / 64.0 + baseline);
        }
    }
    values
}

/// The custom start of the reference script.
fn custom_start(n_samples: usize, n_features: usize, k: usize) -> NmfInit {
    let w = (0..n_samples * k)
        .map(|i| ((i * 37) % 11 + 1) as f64 / 8.0)
        .collect();
    let h = (0..k * n_features)
        .map(|i| ((i * 53) % 13 + 1) as f64 / 8.0)
        .collect();
    NmfInit::Custom { w, h }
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
        "/tests/data/nmf_reference_sklearn.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the reference")).unwrap();
    assert_eq!(reference["versions"]["scikit-learn"], "1.9.1");
    reference
}

struct Shape {
    n_samples: usize,
    n_features: usize,
    offset: usize,
    baseline: f64,
}

fn shape(reference: &Value, name: &str) -> Shape {
    let sizes = &reference["shapes"][name];
    let size = |index: usize| sizes[index].as_u64().unwrap() as usize;
    Shape {
        n_samples: size(0),
        n_features: size(1),
        offset: size(2),
        baseline: sizes[3].as_f64().unwrap(),
    }
}

fn options(arguments: &Value, shape: &Shape) -> NmfOptions {
    let number = |key: &str| arguments[key].as_f64();
    let n_components = arguments["n_components"]
        .as_u64()
        .map(|value| value as usize);
    let init = match arguments["init"].as_str() {
        None => NmfInit::Auto,
        Some("random") => NmfInit::Random,
        Some("nndsvd") => NmfInit::Nndsvd,
        Some("nndsvda") => NmfInit::Nndsvda,
        Some("nndsvdar") => NmfInit::Nndsvdar,
        Some("custom") => custom_start(shape.n_samples, shape.n_features, n_components.unwrap()),
        Some(other) => panic!("unexpected start {other}"),
    };
    let beta_loss = match &arguments["beta_loss"] {
        Value::Null => BetaLoss::Frobenius,
        Value::String(name) => match name.as_str() {
            "frobenius" => BetaLoss::Frobenius,
            "kullback-leibler" => BetaLoss::KullbackLeibler,
            "itakura-saito" => BetaLoss::ItakuraSaito,
            other => panic!("unexpected loss {other}"),
        },
        value => BetaLoss::Beta(value.as_f64().unwrap()),
    };
    NmfOptions {
        n_components,
        init,
        solver: match arguments["solver"].as_str() {
            None | Some("cd") => NmfSolver::CoordinateDescent,
            Some("mu") => NmfSolver::MultiplicativeUpdate,
            Some(other) => panic!("unexpected solver {other}"),
        },
        beta_loss,
        tol: number("tol").unwrap_or(1e-4),
        max_iter: arguments["max_iter"]
            .as_u64()
            .map_or(200, |value| value as usize),
        random_state: arguments["random_state"].as_u64().unwrap() as u32,
        alpha_w: number("alpha_W").unwrap_or(0.0),
        alpha_h: number("alpha_H"),
        l1_ratio: number("l1_ratio").unwrap_or(0.0),
        shuffle: arguments["shuffle"].as_bool().unwrap_or(false),
    }
}

#[test]
fn generated_input_and_normal_draws_match_reference() {
    let reference = reference();
    let rows = data(5, 12, 3, 0.0);
    assert_eq!(&rows[4 * 12..], floats(&reference["probe"]).as_slice());
    let mut state = MersenneTwister::new(7);
    let draws: Vec<f64> = (0..7).map(|_| state.standard_normal()).collect();
    assert_eq!(draws, floats(&reference["standard_normal_seed_7"]));
}

#[test]
fn fits_and_transforms_match_reference() {
    let reference = reference();
    let mut largest = 0.0_f64;
    let cases = reference["cases"].as_array().unwrap();
    for case in cases {
        let name = case["shape"].as_str().unwrap();
        let shape = shape(&reference, name);
        let x = data(
            shape.n_samples,
            shape.n_features,
            shape.offset,
            shape.baseline,
        );
        let options = options(&case["arguments"], &shape);
        let what = format!("{name} {}", case["arguments"]);
        let (model, w) =
            Nmf::fit_transform(&x, shape.n_samples, shape.n_features, &options).unwrap();
        assert_eq!(model.n_components, case["n_components"], "{what}");
        assert_eq!(model.n_iter, case["n_iter"], "{what}");
        let fresh = data(5, shape.n_features, shape.offset + 1, shape.baseline);
        let transformed = model.transform(&fresh).unwrap();
        let mut check = |ours: &[f64], key: &str| {
            let error = worst(ours, &floats(&case[key]));
            largest = largest.max(error);
            assert!(error < 1e-9, "{what} {key}: {error:e}");
        };
        check(&w, "w");
        check(&model.components, "h");
        check(&transformed.w, "transform");
        let error_theirs = case["reconstruction_err"].as_f64().unwrap();
        let error = (model.reconstruction_err - error_theirs).abs() / error_theirs;
        largest = largest.max(error);
        assert!(error < 1e-9, "{what} reconstruction_err: {error:e}");
    }
    println!("cases={} worst={largest:.3e}", cases.len());
}

#[test]
fn a_fit_reports_whether_it_converged() {
    let x = data(20, 12, 3, 0.5);
    for solver in [
        NmfSolver::CoordinateDescent,
        NmfSolver::MultiplicativeUpdate,
    ] {
        for (max_iter, converged) in [(2, false), (2_000, true)] {
            let options = NmfOptions {
                n_components: Some(3),
                solver,
                max_iter,
                ..NmfOptions::default()
            };
            let (model, _) = Nmf::fit_transform(&x, 20, 12, &options).unwrap();
            assert_eq!(model.converged, converged, "{solver:?} {max_iter}");
            let transformed = model.transform(&x).unwrap();
            assert_eq!(transformed.converged, converged, "{solver:?} {max_iter}");
            assert_eq!(transformed.n_iter < max_iter, converged);
        }
    }
}
