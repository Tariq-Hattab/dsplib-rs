// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Unmixing matrices against Picard and FastICA up to row order and sign.

use dsplib_decomposition::{
    FastIcaApproach, FastIcaContrast, FastIcaWhitening, IcaMethod, IcaOptions, IcaStart,
    PicardDensity, PlanarBuf, ica,
};

fn matrix(value: &serde_json::Value) -> Vec<Vec<f64>> {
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

/// Largest entry difference after matching each reference row to the closest
/// unused computed row, up to sign, relative to the reference's largest entry.
fn matched_error(ours: &[f64], reference: &[Vec<f64>]) -> f64 {
    let k = reference.len();
    // One row per component, one entry per channel.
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

#[test]
fn unmixing_matches_reference() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/ica_reference.json");
    let value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the ICA reference")).unwrap();
    assert_eq!(
        value["picard_version"], "0.8.2",
        "references were made with another python-picard"
    );
    assert_eq!(
        value["sklearn_version"], "1.9.1",
        "references were made with another scikit-learn"
    );
    let input = matrix(&value["input"]);
    let block = PlanarBuf::from_rows(&input).unwrap();
    let cases = [
        (
            "picard_ortho_extended",
            IcaMethod::Picard {
                density: PicardDensity::Tanh,
                ortho: true,
                extended: true,
            },
            1e-6,
        ),
        (
            "picard_extended",
            IcaMethod::Picard {
                density: PicardDensity::Tanh,
                ortho: false,
                extended: true,
            },
            1e-6,
        ),
        (
            "fastica_parallel_logcosh",
            IcaMethod::FastIca {
                contrast: FastIcaContrast::LogCosh,
                approach: FastIcaApproach::Parallel,
                whitening: FastIcaWhitening::Pca,
            },
            1e-9,
        ),
    ];
    for (name, method, bound) in cases {
        let fit = ica(
            block.view(),
            &IcaOptions {
                start: IcaStart::Identity,
                ..IcaOptions::new(method)
            },
        )
        .unwrap();
        let error = matched_error(&fit.unmixing, &matrix(&value["cases"][name]));
        eprintln!("{name}: {error:e} after {} iterations", fit.iterations);
        assert!(error < bound, "{name}: {error}");
    }
}

#[test]
fn fastica_matches_reference_step_for_step() {
    // `crates/dsplib-decomposition/scripts/make_reference_fastica.py` writes the reference. The
    // whitening and the start are the same, so the iterations and the unmixing agree up to
    // rounding.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/fastica_reference_sklearn.json"
    );
    let value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the FastICA reference")).unwrap();
    assert_eq!(value["sklearn_version"], "1.9.1");
    let block = PlanarBuf::from_rows(matrix(&value["input"])).unwrap();
    for case in value["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let contrast = match case["fun"].as_str().unwrap() {
            "logcosh" => FastIcaContrast::LogCosh,
            "exp" => FastIcaContrast::Gaussian,
            _ => FastIcaContrast::Cube,
        };
        let approach = match case["algorithm"].as_str().unwrap() {
            "parallel" => FastIcaApproach::Parallel,
            _ => FastIcaApproach::Deflation,
        };
        let fit = ica(
            block.view(),
            &IcaOptions {
                components: Some(case["components"].as_u64().unwrap() as usize),
                start: IcaStart::Identity,
                ..IcaOptions::new(IcaMethod::FastIca {
                    contrast,
                    approach,
                    whitening: FastIcaWhitening::Pca,
                })
            },
        )
        .unwrap();
        let error = matched_error(&fit.unmixing, &matrix(&case["unmixing"]));
        eprintln!("{name}: {error:e} after {} iterations", fit.iterations);
        assert_eq!(
            fit.iterations,
            case["iterations"].as_u64().unwrap() as usize,
            "{name}"
        );
        assert!(error < 1e-9, "{name}: {error}");
    }
}
