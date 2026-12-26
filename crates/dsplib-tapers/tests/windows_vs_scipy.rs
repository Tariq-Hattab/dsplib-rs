// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Every window against SciPy's `scipy.signal.windows`, in both samplings.
//! `crates/dsplib-tapers/scripts/make_reference_window.py` writes the reference,
//! `tests/data/window_reference_scipy.json`, with the SciPy version inside.

use dsplib_tapers::{Sampling, Window};

#[test]
fn every_window_matches_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/window_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(
        reference["scipy_version"], "1.17.1",
        "references were made with another SciPy"
    );
    let cases = reference["cases"].as_array().unwrap();
    let mut worst = (0.0_f64, String::new());
    for case in cases {
        let window: Window = serde_json::from_value(case["shape"].clone()).unwrap();
        let sampling: Sampling = serde_json::from_value(case["sampling"].clone()).unwrap();
        let length = case["length"].as_u64().unwrap() as usize;
        let want: Vec<f64> = case["values"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let got = window
            .values(length, sampling)
            .unwrap_or_else(|error| panic!("{window:?} {sampling:?} {length}: {error}"));
        assert_eq!(got.len(), want.len(), "{window:?} {sampling:?} {length}");
        let error = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
            .fold(0.0_f64, f64::max);
        if error > worst.0 {
            worst = (error, format!("{window:?} {sampling:?} {length}"));
        }
    }
    println!("WINDOW_ERRORS {} cases, worst {worst:?}", cases.len());
    println!("MEASURED windows_vs_scipy::window {:e}", worst.0);
    assert!(worst.0 < 1e-12, "{worst:?}");
}

#[test]
fn invalid_window_lengths_and_samplings_are_rejected() {
    let rejected = [
        (
            Window::KaiserBesselDerived { beta: 4.0 },
            7,
            Sampling::Symmetric,
        ),
        (
            Window::KaiserBesselDerived { beta: 4.0 },
            8,
            Sampling::Periodic,
        ),
        (
            Window::Exponential {
                tau: 3.0,
                center: Some(2.0),
            },
            8,
            Sampling::Symmetric,
        ),
        (
            Window::Dpss {
                time_bandwidth: 4.0,
                norm: Default::default(),
            },
            8,
            Sampling::Symmetric,
        ),
    ];
    for (window, length, sampling) in rejected {
        assert!(
            window.values(length, sampling).is_err(),
            "{window:?} {length} {sampling:?}"
        );
    }
}
