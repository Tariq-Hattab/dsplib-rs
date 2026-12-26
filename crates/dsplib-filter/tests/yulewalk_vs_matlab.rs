// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `yulewalk` against MATLAB R2026a.

use dsplib_filter::{DspError, yulewalk};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    order: usize,
    frequencies: Vec<f64>,
    gains: Vec<f64>,
    numerator: Vec<f64>,
    denominator: Vec<f64>,
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    got.iter()
        .zip(want)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
        / scale
}

#[test]
fn coefficients_match_matlab() {
    let reference: Reference =
        serde_json::from_str(include_str!("data/yulewalk_reference_matlab.json"))
            .expect("read the reference");
    assert_eq!(reference.cases.len(), 8);
    for case in &reference.cases {
        if case.name == "flat" {
            // MATLAB returns the gain itself. The system here has no single solution.
            let result = yulewalk(case.order, &case.frequencies, &case.gains);
            assert!(matches!(result, Err(DspError::NonFinite(_))), "{result:?}");
            continue;
        }
        let fit = yulewalk(case.order, &case.frequencies, &case.gains).expect("a valid design");
        let numerator = worst(&fit.numerator, &case.numerator);
        let denominator = worst(&fit.denominator, &case.denominator);
        eprintln!("{}: {numerator:e} {denominator:e}", case.name);
        assert!(numerator < 1e-9 && denominator < 1e-9, "{}", case.name);
    }
}

#[test]
fn settings_out_of_range_are_errors() {
    let (f, g) = ([0.0, 0.5, 1.0], [1.0, 0.5, 0.0]);
    for (order, frequencies, gains) in [
        (0, &f[..], &g[..]),
        (257, &f, &g),
        (4, &f[..1], &g[..1]),
        (4, &f, &g[..2]),
        (4, &[0.0, 0.7, 0.5, 1.0], &[1.0; 4]),
        (4, &[0.1, 1.0], &[1.0; 2]),
        (4, &[0.0, 0.9], &[1.0; 2]),
        (4, &[0.0, f64::NAN, 1.0], &g),
        (4, &f, &[1.0, f64::INFINITY, 0.0]),
    ] {
        let result = yulewalk(order, frequencies, gains);
        assert!(
            matches!(result, Err(DspError::Invalid(_) | DspError::NonFinite(_))),
            "{order} {frequencies:?} {gains:?}: {result:?}"
        );
    }
}
