// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `thomson_sinusoid_fit` against `detect_lines` of nitime 0.12.1 at Fourier frequencies, and
//! against SciPy 1.17.1 tapers with NumPy least squares between them.

use dsplib_spectrum::{SinusoidFit, thomson_sinusoid_fit};
use serde_json::Value;
use std::f64::consts::TAU;

fn numbers(value: &Value) -> Vec<f64> {
    let values = value.as_array().expect("a list");
    values
        .iter()
        .map(|v| v.as_f64().expect("a number"))
        .collect()
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("a number")
}

/// The errors of amplitude (relative), phase (radians) and F statistic (relative).
fn errors(fit: &SinusoidFit, amplitude: f64, phase: f64, statistic: f64) -> [f64; 3] {
    let turn = (fit.phase - phase).rem_euclid(TAU);
    let errors = [
        (fit.amplitude / amplitude - 1.0).abs(),
        turn.min(TAU - turn),
        (fit.f_statistic / statistic - 1.0).abs(),
    ];
    assert!(errors.iter().all(|e| e.is_finite()), "{errors:?}");
    errors
}

#[test]
fn fits_of_a_recording_match_nitime() {
    let reference: Value = serde_json::from_str(include_str!(
        "data/harmonic_regression_reference_nitime.json"
    ))
    .expect("read the reference");
    let recording: Value = serde_json::from_str(include_str!("data/eegmmidb_signals.json"))
        .expect("read the recording");
    let rate = number(&recording["rate"]);
    let lines = reference["lines"].as_array().expect("the lines");
    assert_eq!(lines.len(), 53);
    let mut worst = [0.0_f64; 3];
    for line in lines {
        let channel = line["channel"].as_u64().expect("a channel") as usize;
        let signal: Vec<f64> = numbers(&recording["microvolts"][channel])
            .iter()
            .map(|v| v * 1e-6)
            .collect();
        let frequency = number(&line["frequency_hz"]);
        let fits = thomson_sinusoid_fit(
            &signal,
            rate,
            number(&reference["time_bandwidth"]),
            &[frequency],
        )
        .expect("a valid fit");
        let beta = numbers(&line["beta"]);
        let bracket = numbers(&line["f_statistic_bracket"]);
        let error = errors(
            &fits[0],
            2.0 * beta[0].hypot(beta[1]),
            beta[1].atan2(beta[0]),
            (bracket[0] + bracket[1]) / 2.0,
        );
        worst = [0, 1, 2].map(|i| worst[i].max(error[i]));
    }
    eprintln!("{worst:?}");
    // nitime keeps the sums of its odd-order tapers, which are not exactly zero.
    assert!(
        worst[0] < 5e-10 && worst[1] < 5e-10 && worst[2] < 3e-9,
        "{worst:?}"
    );
}

#[test]
fn fits_between_fourier_frequencies_match_least_squares() {
    let reference: Value =
        serde_json::from_str(include_str!("data/thomson_sinusoid_fit_reference.json"))
            .expect("read the reference");
    let signal = numbers(&reference["signal"]);
    let mut worst = [0.0_f64; 3];
    for case in reference["cases"].as_array().expect("the cases") {
        let expected = case["fits"].as_array().expect("the fits");
        let frequencies: Vec<f64> = expected
            .iter()
            .map(|f| number(&f["frequency_hz"]))
            .collect();
        let fits = thomson_sinusoid_fit(
            &signal,
            number(&reference["rate"]),
            number(&case["time_bandwidth"]),
            &frequencies,
        )
        .expect("a valid fit");
        assert_eq!(fits.len(), expected.len());
        for (fit, want) in fits.iter().zip(expected) {
            assert_eq!(fit.frequency_hz, number(&want["frequency_hz"]));
            let error = errors(
                fit,
                number(&want["amplitude"]),
                number(&want["phase"]),
                number(&want["f_statistic"]),
            );
            worst = [0, 1, 2].map(|i| worst[i].max(error[i]));
        }
    }
    eprintln!("{worst:?}");
    assert!(worst.iter().all(|error| *error < 1e-9), "{worst:?}");
}

#[test]
fn invalid_input_is_an_error() {
    let signal: Vec<f64> = (0..200).map(|n| (0.3 * f64::from(n)).sin()).collect();
    assert!(
        thomson_sinusoid_fit(&signal, 100.0, 4.0, &[])
            .expect("no frequency")
            .is_empty()
    );
    assert!(thomson_sinusoid_fit(&[], 100.0, 4.0, &[10.0]).is_err());
    assert!(thomson_sinusoid_fit(&[f64::NAN; 200], 100.0, 4.0, &[10.0]).is_err());
    for rate in [0.0, -1.0, f64::NAN] {
        assert!(thomson_sinusoid_fit(&signal, rate, 4.0, &[10.0]).is_err());
    }
    for frequency in [-1.0, 51.0, f64::NAN] {
        assert!(
            thomson_sinusoid_fit(&signal, 100.0, 4.0, &[frequency]).is_err(),
            "{frequency}"
        );
    }
    for time_bandwidth in [0.0, 1.0, f64::NAN, 1000.0] {
        assert!(thomson_sinusoid_fit(&signal, 100.0, time_bandwidth, &[10.0]).is_err());
    }
}
