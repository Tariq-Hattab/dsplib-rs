// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of interpolation against SciPy 1.17.1 (`PchipInterpolator`) and NumPy 1.26.4 (`sinc`).

use dsplib_interpolate::{DspError, Interp1dKind, interp1d, pchip, sinc};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    pchip: Vec<Case>,
    sinc: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    #[serde(default)]
    x: Vec<f64>,
    y: Vec<f64>,
    at: Vec<f64>,
    values: Vec<f64>,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("data/interpolation_reference.json"))
        .expect("read the reference")
}

/// The largest error over the largest sample.
fn worst(got: &[f64], case: &Case) -> f64 {
    assert_eq!(got.len(), case.values.len(), "{}", case.name);
    let scale = case.y.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    got.iter()
        .zip(&case.values)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
        / scale
}

#[test]
fn interp1d_preserves_samples_and_distinguishes_midpoint_ties() {
    // SciPy 1.17.1 interp1d([0., 1.], y) at both knots.
    for y in [[1e16, 1.0], [-f64::MAX, f64::MAX]] {
        assert_eq!(interp1d(&y, &[0.0, 1.0], Interp1dKind::Linear).unwrap(), y);
    }
    // SciPy 1.17.1 interp1d([0., 1.], [0., 1.], kind="nearest-up") around 0.5.
    let points = [0.5_f64.next_down(), 0.5, 0.5_f64.next_up()];
    let nearest = |kind| interp1d(&[0.0, 1.0], &points, kind).unwrap();
    assert_eq!(nearest(Interp1dKind::NearestUp), [0.0, 1.0, 1.0]);
    assert_eq!(nearest(Interp1dKind::Nearest), [0.0, 0.0, 1.0]);
}

#[test]
fn linear_midpoint_is_finite_even_if_the_difference_overflows() {
    let values = interp1d(&[-f64::MAX, f64::MAX], &[0.5], Interp1dKind::Linear).unwrap();
    assert_eq!(values, [0.0]);
}

#[test]
fn pchip_matches_scipy() {
    let cases = reference().pchip;
    assert_eq!(cases.len(), 8);
    for case in &cases {
        let got = pchip(&case.x, &case.y, &case.at).expect("valid samples");
        let error = worst(&got, case);
        assert!(error < 1e-14, "{}: {error:e}", case.name);
    }
}

#[test]
fn pchip_keeps_samples_and_rising_order() {
    let cases = reference().pchip;
    let case = cases.iter().find(|c| c.name == "rising").expect("the case");
    let at_samples = pchip(&case.x, &case.y, &case.x).expect("valid samples");
    for (got, want) in at_samples.iter().zip(&case.y) {
        assert!((got - want).abs() <= 1e-14 * want.abs());
    }
    let (first, last) = (case.x[0], case.x[case.x.len() - 1]);
    let fine: Vec<f64> = (0..5000)
        .map(|i| first + (last - first) * f64::from(i) / 5000.0)
        .collect();
    let values = pchip(&case.x, &case.y, &fine).expect("valid samples");
    assert!(values.windows(2).all(|pair| pair[1] >= pair[0]));
}

#[test]
fn pchip_rejects_invalid_input() {
    let invalid = |result| matches!(result, Err(DspError::Invalid(_)));
    assert!(invalid(pchip(&[0.0], &[1.0], &[0.0])));
    assert!(invalid(pchip(&[0.0, 1.0], &[1.0], &[0.0])));
    assert!(invalid(pchip(&[0.0, 0.0], &[1.0, 2.0], &[0.0])));
    assert!(invalid(pchip(&[1.0, 0.0], &[1.0, 2.0], &[0.5])));
    for at in [-1e-9, 1.1, f64::NAN] {
        assert!(invalid(pchip(&[0.0, 1.0], &[1.0, 2.0], &[at])));
    }
    let not_finite = pchip(&[0.0, 1.0], &[1.0, f64::NAN], &[0.5]);
    assert!(matches!(not_finite, Err(DspError::NonFinite(_))));
    assert!(
        pchip(&[0.0, 1.0], &[1.0, 2.0], &[])
            .expect("no point")
            .is_empty()
    );
}

#[test]
fn sinc_matches_numpy() {
    let cases = reference().sinc;
    assert_eq!(cases.len(), 4);
    for case in &cases {
        let got = sinc(&case.y, &case.at).expect("valid samples");
        // The first points are the samples themselves.
        assert_eq!(got[..case.y.len()], case.y[..], "{}", case.name);
        let error = worst(&got, case);
        assert!(error < 1e-13, "{}: {error:e}", case.name);
    }
}

#[test]
fn sinc_rejects_invalid_input() {
    assert!(matches!(sinc(&[], &[]), Err(DspError::Invalid(_))));
    for at in [-0.1, 2.1, f64::NAN] {
        assert!(matches!(sinc(&[1.0; 3], &[at]), Err(DspError::Invalid(_))));
    }
    let not_finite = sinc(&[1.0, f64::INFINITY], &[0.5]);
    assert!(matches!(not_finite, Err(DspError::NonFinite(_))));
}
