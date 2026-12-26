// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! ICA solver options against Picard, FastICA and MNE Infomax after component alignment.

use serde_json::Value;

use dsplib_core::WorkerPool;
use dsplib_decomposition::{
    FastIcaApproach, FastIcaContrast, FastIcaWhitening, IcaMethod, IcaOptions, IcaStart,
    InfomaxConvention, PicardDensity, PlanarBuf, WhitenSolver, ica, ica_decomposition,
};

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/ica_options_reference.json"
    );
    let value: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the ICA options reference"))
            .unwrap();
    assert_eq!(value["picard_version"], "0.8.2");
    assert_eq!(value["sklearn_version"], "1.9.1");
    assert_eq!(value["mne_version"], "1.11.0");
    value
}

fn matrix(value: &Value) -> Vec<Vec<f64>> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
        .collect()
}

fn flat(value: &Value) -> Vec<f64> {
    matrix(value).into_iter().flatten().collect()
}

/// Largest entry difference after matching each reference row to the closest
/// unused computed row, up to sign, relative to the reference's largest entry.
fn matched_error(ours: &[f64], reference: &[Vec<f64>]) -> f64 {
    let k = reference.len();
    let rows: Vec<&[f64]> = ours.chunks_exact(reference[0].len()).collect();
    assert_eq!(rows.len(), k, "component count");
    let scale = reference
        .iter()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    let mut used = vec![false; k];
    let mut worst = 0.0_f64;
    for want in reference {
        let difference = |j: usize, sign: f64| {
            rows[j]
                .iter()
                .zip(want)
                .map(|(a, b)| (sign * a - b).abs())
                .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
                .fold(0.0, f64::max)
        };
        let (best, sign) = (0..k)
            .filter(|&j| !used[j])
            .flat_map(|j| [(j, 1.0), (j, -1.0)])
            .min_by(|a, b| difference(a.0, a.1).total_cmp(&difference(b.0, b.1)))
            .unwrap();
        used[best] = true;
        worst = worst.max(difference(best, sign));
    }
    worst / scale
}

fn case<'a>(value: &'a Value, method: &str, name: &str) -> &'a Value {
    value[method]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap_or_else(|| panic!("no {method} case {name}"))
}

#[test]
fn picard_options_match_reference() {
    let value = reference();
    let input = matrix(&value["input"]);
    let offsets = value["offsets"].as_array().unwrap();
    let shifted: Vec<Vec<f64>> = input
        .iter()
        .zip(offsets)
        .map(|(row, offset)| row.iter().map(|v| v + offset.as_f64().unwrap()).collect())
        .collect();
    let picard = |density, ortho, extended| IcaMethod::Picard {
        density,
        ortho,
        extended,
    };
    let base = |method| IcaOptions {
        start: IcaStart::Identity,
        ..IcaOptions::new(method)
    };
    let tanh = PicardDensity::Tanh;
    let mut cases: Vec<(&str, IcaOptions, &Vec<Vec<f64>>)> = Vec::new();
    cases.push((
        "exp_extended_from_ortho",
        base(IcaMethod::picard(PicardDensity::Exp, true)),
        &input,
    ));
    let mut options = base(picard(tanh, true, true));
    options.picard.alpha = Some(1.5);
    cases.push(("tanh_alpha", options, &input));
    let mut options = base(picard(PicardDensity::Exp, true, false));
    options.picard.alpha = Some(0.5);
    cases.push(("exp_alpha_not_extended", options, &input));
    let mut options = base(picard(tanh, false, true));
    options.picard.whiten = false;
    cases.push(("no_whiten", options, &input));
    let mut options = base(picard(tanh, true, true));
    options.picard.centering = false;
    cases.push(("no_centering", options, &shifted));
    let mut options = base(picard(tanh, false, true));
    options.picard.memory = 3;
    options.picard.line_search_tries = 4;
    options.picard.lambda_min = 0.05;
    cases.push(("lbfgs_settings", options, &input));
    let mut options = base(picard(tanh, true, true));
    options.start = IcaStart::Unmixing(flat(&value["start_matrices"]["7"]));
    cases.push(("start_matrix", options, &input));
    let mut options = base(picard(tanh, true, true));
    options.picard.fastica_iterations = Some(1);
    cases.push(("fastica_steps", options, &input));
    let mut options = base(picard(tanh, true, true));
    options.components = Some(3);
    cases.push(("three_components", options, &input));
    for (name, options, rows) in cases {
        let want = case(&value, "picard", name);
        let block = PlanarBuf::from_rows(rows).unwrap();
        let decomposition = ica_decomposition(block.view(), &options).unwrap();
        let error = matched_error(&decomposition.fit.unmixing, &matrix(&want["unmixing"]));
        let iterations = want["iterations"].as_u64().unwrap() as usize;
        let whitening_error = match (&decomposition.whitening, want["whitening"].is_null()) {
            (None, true) => 0.0,
            (Some(ours), false) => {
                let reference = flat(&want["whitening"]);
                let scale = reference.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                ours.iter()
                    .zip(&reference)
                    .map(|(a, b)| (a - b).abs())
                    .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
                    .fold(0.0, f64::max)
                    / scale
            }
            _ => panic!("{name}: whitening present on one side only"),
        };
        eprintln!(
            "{name}: unmixing {error:e}, whitening {whitening_error:e}, {} iterations (picard {iterations})",
            decomposition.fit.iterations
        );
        assert!(error < 5e-12, "{name}: unmixing {error}");
        assert!(
            whitening_error < 1e-13,
            "{name}: whitening {whitening_error}"
        );
        assert_eq!(decomposition.fit.iterations, iterations, "{name}");
    }
}

#[test]
fn fastica_options_match_reference() {
    let value = reference();
    let input = matrix(&value["input"]);
    let white = matrix(&value["white_input"]);
    let method = |approach, whitening| IcaMethod::FastIca {
        contrast: FastIcaContrast::LogCosh,
        approach,
        whitening,
    };
    let base = |approach, whitening| IcaOptions {
        components: Some(4),
        start: IcaStart::Identity,
        ..IcaOptions::new(method(approach, whitening))
    };
    let parallel = FastIcaApproach::Parallel;
    let deflation = FastIcaApproach::Deflation;
    let unit = FastIcaWhitening::Pca;
    let mut cases: Vec<(&str, IcaOptions, &Vec<Vec<f64>>)> = vec![
        (
            "arbitrary_variance",
            base(parallel, FastIcaWhitening::ArbitraryVariance),
            &input,
        ),
        (
            "prewhitened",
            IcaOptions {
                components: None,
                ..base(parallel, FastIcaWhitening::Prewhitened)
            },
            &white,
        ),
    ];
    for (name, approach) in [("alpha_parallel", parallel), ("alpha_deflation", deflation)] {
        let mut options = base(approach, unit);
        options.fastica.alpha = 1.5;
        cases.push((name, options, &input));
    }
    for (name, approach, seed) in [
        ("start_parallel", parallel, "11"),
        ("start_deflation", deflation, "13"),
    ] {
        let mut options = base(approach, unit);
        options.start = IcaStart::Unmixing(flat(&value["start_matrices"][seed]));
        cases.push((name, options, &input));
    }
    for (name, solver) in [
        ("svd_solver", WhitenSolver::Svd),
        ("eigh_solver", WhitenSolver::Eigh),
    ] {
        let mut options = base(parallel, unit);
        options.fastica.whiten_solver = solver;
        cases.push((name, options, &input));
    }
    for (name, options, rows) in cases {
        let want = case(&value, "fastica", name);
        let block = PlanarBuf::from_rows(rows).unwrap();
        let fit = ica(block.view(), &options).unwrap();
        let error = matched_error(&fit.unmixing, &matrix(&want["unmixing"]));
        let iterations = want["iterations"].as_u64().unwrap() as usize;
        eprintln!(
            "{name}: {error:e}, {} iterations (scikit-learn {iterations})",
            fit.iterations
        );
        assert_eq!(fit.iterations, iterations, "{name}");
        assert!(error < 2e-12, "{name}: {error}");
    }
}

#[test]
fn infomax_options_match_reference() {
    let value = reference();
    let block = PlanarBuf::from_rows(matrix(&value["white_input"])).unwrap();
    for want in value["infomax"].as_array().unwrap() {
        let name = want["name"].as_str().unwrap();
        let settings = &want["settings"];
        let extended = settings["extended"].as_bool().unwrap_or(true);
        let mut options = IcaOptions::new(IcaMethod::Infomax { extended });
        options.infomax.convention = InfomaxConvention::Unsphered;
        let number = |key: &str| settings[key].as_f64();
        let count = |key: &str| settings[key].as_u64().map(|v| v as usize);
        options.infomax.learning_rate = number("l_rate");
        options.infomax.block = count("block");
        options.infomax.anneal_step = number("anneal_step");
        options.infomax.blowup = number("blowup");
        options.infomax.blowup_factor = number("blowup_fac");
        options.infomax.small_angle_limit = count("n_small_angle");
        options.tolerance = number("w_change");
        options.max_iterations = count("max_iter");
        if let Some(degrees) = number("anneal_deg") {
            options.infomax.anneal_degrees = degrees;
        }
        if let Some(subgaussian) = count("n_subgauss") {
            options.infomax.subgaussian = subgaussian;
        }
        if let Some(size) = count("kurt_size") {
            options.infomax.kurtosis_size = size;
        }
        if let Some(blocks) = settings["ext_blocks"].as_i64() {
            options.infomax.ext_blocks = blocks;
        }
        if let Some(bias) = settings["use_bias"].as_bool() {
            options.infomax.bias = bias;
        }
        if !settings["weights"].is_null() {
            options.start = IcaStart::Unmixing(flat(&settings["weights"]));
        }
        let fit = ica(block.view(), &options).unwrap();
        let error = matched_error(&fit.unmixing, &matrix(&want["unmixing"]));
        let iterations = want["iterations"].as_u64().unwrap() as usize;
        eprintln!(
            "{name}: {error:e}, {} passes, converged {} (MNE {iterations})",
            fit.iterations, fit.converged
        );
        assert!(error < 1e-14, "{name}: {error}");
        // MNE reports `max_iter` when the weight change stops it.
        let limit = options.max_iterations.unwrap_or(200);
        let expected = if fit.converged { limit } else { fit.iterations };
        assert_eq!(iterations, expected, "{name}");
    }
}

#[test]
fn ica_options_give_the_same_bits_on_any_worker_count() {
    let value = reference();
    let block = PlanarBuf::from_rows(matrix(&value["input"])).unwrap();
    let mut infomax = IcaOptions::new(IcaMethod::Infomax { extended: true });
    infomax.infomax.convention = InfomaxConvention::Unsphered;
    infomax.infomax.kurtosis_size = 3000;
    infomax.max_iterations = Some(20);
    let mut fastica = IcaOptions::new(IcaMethod::FastIca {
        contrast: FastIcaContrast::LogCosh,
        approach: FastIcaApproach::Parallel,
        whitening: FastIcaWhitening::Pca,
    });
    fastica.fastica.whiten_solver = WhitenSolver::Svd;
    fastica.fastica.alpha = 1.5;
    let mut picard = IcaOptions::new(IcaMethod::picard(PicardDensity::Tanh, false));
    picard.picard.fastica_iterations = Some(3);
    picard.picard.centering = false;
    for options in [infomax, fastica, picard] {
        let fits: Vec<_> = [1, 8]
            .into_iter()
            .map(|workers| {
                WorkerPool::new(Some(workers))
                    .unwrap()
                    .install(|| ica(block.view(), &options).unwrap())
            })
            .collect();
        assert_eq!(fits[0], fits[1], "{:?}", options.method);
    }
}

#[test]
fn missing_keys_take_the_defaults_and_options_round_trip() {
    let partial = serde_json::json!({
        "method": {"picard": {"density": "tanh", "ortho": false}},
        "components": null,
        "max_iterations": null,
        "tolerance": null,
        "start": "identity",
        "seed": 3,
    });
    let options: IcaOptions = serde_json::from_value(partial).unwrap();
    assert_eq!(
        options,
        IcaOptions {
            start: IcaStart::Identity,
            seed: 3,
            ..IcaOptions::new(IcaMethod::Picard {
                density: PicardDensity::Tanh,
                ortho: false,
                extended: false,
            })
        }
    );
    let mut options = IcaOptions::new(IcaMethod::Infomax { extended: true });
    options.start = IcaStart::Unmixing(vec![1.0, 0.0, 0.0, 1.0]);
    options.infomax.convention = InfomaxConvention::Unsphered;
    options.picard.alpha = Some(0.5);
    options.fastica.whiten_solver = WhitenSolver::Svd;
    let json = serde_json::to_value(&options).unwrap();
    assert_eq!(
        serde_json::from_value::<IcaOptions>(json.clone()).unwrap(),
        options
    );
    let mut unknown = json;
    unknown["infomax"]["not_a_field"] = Value::Bool(true);
    assert!(serde_json::from_value::<IcaOptions>(unknown).is_err());
}

#[test]
fn infomax_stops_when_restart_cannot_reduce_the_rate() {
    let block = PlanarBuf::zeros(2, 4).unwrap();
    let mut options = IcaOptions::new(IcaMethod::Infomax { extended: false });
    options.infomax.convention = InfomaxConvention::Unsphered;
    options.infomax.block = Some(2);
    options.max_iterations = Some(2);

    // The learning rate overflows after the first pass.
    options.infomax.learning_rate = Some(2.0);
    options.infomax.blowup = Some(1.0);
    options.infomax.blowup_factor = Some(f64::MAX);
    let error = ica(block.view(), &options).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot reduce the learning rate")
    );

    // Multiplication by the restart factor rounds back to the same subnormal rate.
    options.infomax.learning_rate = Some(f64::from_bits(2));
    options.infomax.min_learning_rate = Some(f64::from_bits(1));
    options.infomax.max_weight = 0.5;
    let error = ica(block.view(), &options).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot reduce the learning rate")
    );
}

#[test]
fn ica_rejects_overflow_in_the_channel_gram_before_pca() {
    let block = PlanarBuf::from_rows(vec![
        vec![1e200, -1e200, 1e200, -1e200],
        vec![1., 1., -1., -1.],
    ])
    .unwrap();
    let mut options = IcaOptions::new(IcaMethod::picard(PicardDensity::Tanh, true));
    options.components = Some(1);
    assert!(matches!(
        ica(block.view(), &options),
        Err(dsplib_decomposition::DspError::NonFinite(
            "ICA channel Gram matrix"
        ))
    ));
}

#[test]
fn out_of_range_settings_are_rejected() {
    let value = reference();
    let block = PlanarBuf::from_rows(matrix(&value["input"])).unwrap();
    let mut wrong_start = IcaOptions::new(IcaMethod::picard(PicardDensity::Tanh, true));
    wrong_start.start = IcaStart::Unmixing(vec![1.0; 9]);
    let mut cube_alpha = IcaOptions::new(IcaMethod::picard(PicardDensity::Cube, true));
    cube_alpha.picard.alpha = Some(1.0);
    let mut unwhitened_components = IcaOptions::new(IcaMethod::picard(PicardDensity::Tanh, true));
    unwhitened_components.picard.whiten = false;
    unwhitened_components.components = Some(3);
    let mut fastica_alpha = IcaOptions::new(IcaMethod::FastIca {
        contrast: FastIcaContrast::LogCosh,
        approach: FastIcaApproach::Parallel,
        whitening: FastIcaWhitening::Pca,
    });
    fastica_alpha.fastica.alpha = 2.5;
    let mut subgaussian = IcaOptions::new(IcaMethod::Infomax { extended: true });
    subgaussian.infomax.subgaussian = 5;
    for options in [
        wrong_start,
        cube_alpha,
        unwhitened_components,
        fastica_alpha,
        subgaussian,
    ] {
        assert!(
            ica(block.view(), &options).is_err(),
            "{:?} was accepted",
            options.method
        );
    }
}
