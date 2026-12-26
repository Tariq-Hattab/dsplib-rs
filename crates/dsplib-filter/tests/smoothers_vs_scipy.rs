// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Ehlers' super smoother and ultimate smoother against SciPy's `sosfilt` with the same
//! coefficients. `crates/dsplib-filter/scripts/make_reference_smoother.py` writes the
//! reference, `tests/data/smoother_reference_scipy.json`.

use dsplib_filter::{super_smoother, ultimate_smoother};

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn both_smoothers_match_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/smoother_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let signal = numbers(&reference["signal"]);
    let cases = reference["cases"].as_array().unwrap();
    let mut worst = 0.0_f64;
    for case in cases {
        let period = case["period"].as_f64().unwrap();
        let kind = case["kind"].as_str().unwrap();
        let got = match kind {
            "ultimate" => ultimate_smoother(&signal, period),
            "super" => super_smoother(&signal, period),
            other => panic!("no smoother {other}"),
        }
        .unwrap();
        let want = numbers(&case["output"]);
        assert_eq!(got.len(), want.len(), "{kind} {period}");
        let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let error = got
            .iter()
            .zip(&want)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        assert!(error < 1e-12, "{kind} {period}: {error:e}");
        worst = worst.max(error);
    }
    println!("MEASURED smoothers_vs_scipy::ultimate_and_super {worst:e}");
    assert_eq!(cases.len(), 12);
}
