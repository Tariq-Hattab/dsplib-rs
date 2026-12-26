// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Filtering with a transfer function, forward and forward-backward, and the
//! initial state from past samples, against SciPy.

use serde_json::Value;

use dsplib_filter::{FiltfiltMethod, FiltfiltPadding, filtfilt, lfilter, lfiltic};

fn list(value: &Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap()
}

fn reference() -> Value {
    // `tests/data/transfer_filter_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_transfer_filter.py`.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/transfer_filter_reference_scipy.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    reference
}

/// The largest difference, relative to the largest reference value.
fn relative_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
        / scale
}

#[test]
fn lfilter_and_lfiltic_match_reference_bit_for_bit() {
    let reference = reference();
    let signal = list(&reference["signal"]);
    let mut checked = 0;
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (b, a) = (list(&case["b"]), list(&case["a"]));
        let rest = lfilter(&b, &a, &signal, None).unwrap();
        let state = list(&case["initial_state"]);
        let started = lfilter(&b, &a, &signal, Some(&state)).unwrap();
        if a.len() == 1 {
            // NumPy's `convolve` sums in its own order.
            assert!(
                relative_error(&rest.output, &list(&case["lfilter_rest"])) < 1e-15,
                "{name}"
            );
            assert!(
                relative_error(&started.output, &list(&case["lfilter_state"])) < 1e-15,
                "{name}"
            );
            assert!(
                relative_error(&started.final_state, &list(&case["final_state"])) < 1e-15,
                "{name}"
            );
        } else {
            assert_eq!(rest.output, list(&case["lfilter_rest"]), "{name} from rest");
            assert_eq!(
                started.output,
                list(&case["lfilter_state"]),
                "{name} from a state"
            );
            assert_eq!(
                started.final_state,
                list(&case["final_state"]),
                "{name} final state"
            );
        }
        for history in case["lfiltic"].as_array().unwrap() {
            let got = lfiltic(&b, &a, &list(&history["y"]), &list(&history["x"])).unwrap();
            assert_eq!(got, list(&history["state"]), "{name} lfiltic");
        }
        checked += 1;
    }
    assert_eq!(checked, 8);
}

#[test]
fn a_filter_without_feedback_matches_the_compiled_reference_bit_for_bit() {
    let reference = reference();
    let signal = list(&reference["feedforward_signal"]);
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
    let mut lengths = Vec::new();
    for case in reference["feedforward"].as_array().unwrap() {
        let b = list(&case["b"]);
        let taps = b.len();
        let rest = lfilter(&b, &[1.0], &signal, None).unwrap();
        let state = list(&case["initial_state"]);
        let started = lfilter(&b, &[1.0], &signal, Some(&state)).unwrap();
        // SciPy's `lfilter(b, [1, 0], x)`, its compiled transposed direct form.
        assert_eq!(
            bits(&rest.output),
            bits(&list(&case["compiled_rest"])),
            "{taps} taps from rest"
        );
        assert_eq!(
            bits(&started.output),
            bits(&list(&case["compiled_state"])),
            "{taps} taps from a state"
        );
        assert_eq!(
            bits(&started.final_state),
            bits(&list(&case["compiled_final_state"])),
            "{taps} taps final state"
        );
        // SciPy's `lfilter(b, [1], x)` is NumPy's `convolve`. Its long sums take
        // the order of the linear algebra library.
        let convolved = list(&case["convolve_rest"]);
        if taps < 16 {
            assert_eq!(bits(&rest.output), bits(&convolved), "{taps} taps");
        } else {
            let error = relative_error(&rest.output, &convolved);
            assert!(error < 1e-15, "{taps} taps: off by {error:e}");
        }
        lengths.push(taps);
    }
    assert_eq!(lengths, [5, 9, 101]);
}

#[test]
fn filtfilt_matches_reference_for_every_padding_and_method() {
    let reference = reference();
    let signal = list(&reference["signal"]);
    let mut checked = 0;
    let mut worst = 0.0_f64;
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (b, a) = (list(&case["b"]), list(&case["a"]));
        for run in case["filtfilt"].as_array().unwrap() {
            let method = match run["method"].as_str().unwrap() {
                "pad" => FiltfiltMethod::Pad {
                    padding: match run["padtype"].as_str() {
                        Some("odd") => FiltfiltPadding::Odd,
                        Some("even") => FiltfiltPadding::Even,
                        Some("constant") => FiltfiltPadding::Constant,
                        None => FiltfiltPadding::None,
                        Some(other) => panic!("unknown padtype {other}"),
                    },
                    pad_samples: run["padlen"].as_u64().map(|v| v as usize),
                },
                _ => FiltfiltMethod::Gustafsson {
                    impulse_samples: run["irlen"].as_u64().map(|v| v as usize),
                },
            };
            let got = filtfilt(&b, &a, &signal, &method).unwrap();
            // SciPy solves for the steady state and the Gustafsson states
            // with LAPACK. Here a recurrence and a singular value
            // decomposition give the same values to rounding.
            let error = relative_error(&got, &list(&run["output"]));
            assert!(error < 1e-12, "{name} {method:?}: off by {error:e}");
            worst = worst.max(error);
            checked += 1;
        }
    }
    println!("MEASURED transfer_filter_vs_scipy::filtfilt {worst:e}");
    assert_eq!(checked, 64);
}

#[test]
fn filtfilt_rejects_a_signal_no_longer_than_its_pad() {
    // The default pad here is 6 samples, and the signal must be longer.
    let method = FiltfiltMethod::default();
    assert!(filtfilt(&[0.5, 0.5], &[1.0], &[1.0; 6], &method).is_err());
    assert!(filtfilt(&[0.5, 0.5], &[1.0], &[1.0; 7], &method).is_ok());
}
