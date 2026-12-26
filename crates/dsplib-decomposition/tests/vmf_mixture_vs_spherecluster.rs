// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The von Mises-Fisher mixture matches the `spherecluster` package. The Bessel
//! functions and the exact concentrations match mpmath.

use serde::Deserialize;

use dsplib_decomposition::{
    VmfConcentration, VmfMixtureOptions, VmfPosterior, bessel_i_ratio, fit_vmf_mixture,
    log_bessel_i, vmf_concentration, vmf_log_normalizer,
};

#[derive(Deserialize)]
struct Reference {
    fits: Vec<Fit>,
    bessel: Vec<Bessel>,
    concentrations: Vec<Concentration>,
}

#[derive(Deserialize)]
struct Fit {
    name: String,
    posterior: String,
    dimension: usize,
    samples: Vec<Vec<f64>>,
    initial_means: Vec<Vec<f64>>,
    means: Vec<Vec<f64>>,
    weights: Vec<f64>,
    concentrations: Vec<f64>,
    posterior_rows: Vec<Vec<f64>>,
    labels: Vec<usize>,
}

#[derive(Deserialize)]
struct Bessel {
    order: f64,
    x: f64,
    log_i: f64,
    ratio: f64,
}

#[derive(Deserialize)]
struct Concentration {
    dimension: usize,
    resultant: f64,
    concentration: f64,
    log_normalizer: f64,
}

fn reference() -> Reference {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/vmf_mixture_reference_spherecluster.json"
    );
    serde_json::from_slice(&std::fs::read(path).expect("read the reference")).expect("parse it")
}

fn close(got: f64, want: f64, tolerance: f64, what: &str) {
    let scale = want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tolerance * scale,
        "{what}: got {got}, want {want}"
    );
}

#[test]
fn bessel_logarithms_and_ratios_match_reference() {
    for row in reference().bessel {
        let what = format!("order {} at {}", row.order, row.x);
        close(log_bessel_i(row.order, row.x), row.log_i, 1e-12, &what);
        close(bessel_i_ratio(row.order, row.x), row.ratio, 1e-12, &what);
    }
}

#[test]
fn exact_concentrations_match_reference() {
    for row in reference().concentrations {
        let what = format!("dimension {} length {}", row.dimension, row.resultant);
        let kappa = vmf_concentration(row.dimension, row.resultant, VmfConcentration::Exact);
        close(kappa, row.concentration, 1e-11, &what);
        close(
            vmf_log_normalizer(row.dimension, row.concentration),
            row.log_normalizer,
            1e-12,
            &what,
        );
    }
}

#[test]
fn mixtures_match_reference() {
    for fit in reference().fits {
        let d = fit.dimension;
        let samples: Vec<f64> = fit.samples.concat();
        let initial: Vec<f64> = fit.initial_means.concat();
        let options = VmfMixtureOptions {
            posterior: if fit.posterior == "hard" {
                VmfPosterior::Hard
            } else {
                VmfPosterior::Soft
            },
            ..VmfMixtureOptions::default()
        };
        let mixture = fit_vmf_mixture(&samples, d, &initial, &options).expect("fit");
        assert!(mixture.converged(), "{} did not converge", fit.name);
        assert_eq!(mixture.labels(), fit.labels, "{} labels", fit.name);
        for (got, want) in mixture.means().iter().zip(fit.means.concat()) {
            close(*got, want, 1e-9, &format!("{} mean", fit.name));
        }
        for (got, want) in mixture.weights().iter().zip(&fit.weights) {
            close(*got, *want, 1e-9, &format!("{} weight", fit.name));
        }
        for (got, want) in mixture.concentrations().iter().zip(&fit.concentrations) {
            close(*got, *want, 1e-9, &format!("{} concentration", fit.name));
        }
        for (got, want) in mixture.posterior().iter().zip(fit.posterior_rows.concat()) {
            close(*got, want, 1e-9, &format!("{} posterior", fit.name));
        }
    }
}

#[test]
fn planted_clusters_are_recovered() {
    // Three tight clusters around the coordinate axes of a 4-dimensional space.
    let d = 4;
    let mut samples = Vec::new();
    for c in 0..3 {
        for i in 0..50 {
            let mut row = vec![0.05 * ((i * 7 + c) % 11) as f64 / 11.0; d];
            row[c] = 1.0;
            samples.extend(row);
        }
    }
    let initial = [0.9, 0.3, 0.1, 0.1, 0.2, 0.9, 0.2, 0.1, 0.1, 0.3, 0.9, 0.1];
    let mixture = fit_vmf_mixture(&samples, d, &initial, &VmfMixtureOptions::default()).unwrap();
    let labels = mixture.labels();
    for (i, label) in labels.iter().enumerate() {
        assert_eq!(*label, i / 50);
    }
    for c in 0..3 {
        assert!(mixture.means()[c * d + c] > 0.99);
        close(mixture.weights()[c], 1.0 / 3.0, 1e-9, "weight");
    }
}

#[test]
fn invalid_inputs_are_rejected() {
    let options = VmfMixtureOptions::default();
    assert!(fit_vmf_mixture(&[1.0, 0.0, 0.0], 2, &[1.0, 0.0], &options).is_err());
    assert!(fit_vmf_mixture(&[0.0, 0.0], 2, &[1.0, 0.0], &options).is_err());
    assert!(fit_vmf_mixture(&[f64::NAN, 1.0], 2, &[1.0, 0.0], &options).is_err());
    assert!(log_bessel_i(-1.0, 1.0).is_nan());
    assert_eq!(log_bessel_i(0.0, 0.0), 0.0);
    assert_eq!(vmf_concentration(3, 0.0, VmfConcentration::Exact), 0.0);
    assert!(vmf_concentration(3, 1.0, VmfConcentration::Exact).is_infinite());
}
