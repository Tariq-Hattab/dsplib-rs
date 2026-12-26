// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! FFT lengths and polyphase resampling against SciPy.

use std::sync::atomic::AtomicBool;

use serde_json::Value;

use dsplib_filter::next_fast_len;
use dsplib_multirate::{
    Planar, PolyphaseFilter, PolyphasePadding, Window, polyphase_as_filter,
    polyphase_as_filter_with, resample_poly,
};

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/option_defaults_reference_scipy.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    reference
}

fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |most, (x, y)| most.max((x - y).abs()))
}

#[test]
fn next_fast_len_matches_reference() {
    for pair in reference()["next_fast_len"].as_array().unwrap() {
        let target = pair[0].as_u64().unwrap() as usize;
        assert_eq!(
            next_fast_len(target) as u64,
            pair[1].as_u64().unwrap(),
            "{target}"
        );
    }
}

#[test]
fn a_stated_filter_half_length_matches_reference() {
    let reference = reference();
    let x = numbers(&reference["x"]);
    let cancel = AtomicBool::new(false);
    let mut worst = 0.0_f64;
    for case in reference["resample_poly"].as_array().unwrap() {
        let (up, down) = (
            case["up"].as_u64().unwrap() as usize,
            case["down"].as_u64().unwrap() as usize,
        );
        let half_length = case["half_length"].as_u64().unwrap() as usize;
        let padding = match case["padtype"].as_str().unwrap() {
            "constant" => PolyphasePadding::Constant(0.0),
            _ => PolyphasePadding::Reflect,
        };
        let window = Window::Kaiser { beta: 5.0 };
        let run = |filter| {
            resample_poly(
                Planar::new(&x, 1).unwrap(),
                up,
                down,
                filter,
                padding,
                &cancel,
            )
            .unwrap()
            .into_samples()
        };
        let got = run(PolyphaseFilter::WindowOfHalfLength {
            window,
            half_length,
            max_taps: dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
        });
        worst = worst.max(largest_difference(&got, &numbers(&case["y"])));
        if half_length == 10 {
            assert_eq!(got, run(PolyphaseFilter::Window(window)));
        }
    }
    println!("resample_poly half length {worst:e}");
    assert!(worst <= 1e-14, "{worst:e}");
    let zero = PolyphaseFilter::WindowOfHalfLength {
        window: Window::Kaiser { beta: 5.0 },
        half_length: 0,
        max_taps: dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
    };
    let input = Planar::new(&x, 1).unwrap();
    assert!(resample_poly(input, 1, 4, zero, PolyphasePadding::Reflect, &cancel).is_err());
    let window = Window::Kaiser { beta: 5.0 };
    assert_eq!(
        polyphase_as_filter(1000.0, 250.0, window).unwrap(),
        polyphase_as_filter_with(
            1000.0,
            250.0,
            window,
            10,
            dsplib_filter::DEFAULT_FIR_TAP_LIMIT
        )
        .unwrap()
    );
    let (short, factor) = polyphase_as_filter_with(
        1000.0,
        250.0,
        window,
        3,
        dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
    )
    .unwrap()
    .unwrap();
    assert_eq!((short.len(), factor), (2 * 3 * 4 + 1, 4));

    // A factor of four designs 81 taps, which a `max_taps` of 80 rejects.
    let as_filter = |max_taps| polyphase_as_filter_with(1000.0, 250.0, window, 10, max_taps);
    assert!(as_filter(81).is_ok());
    let error = as_filter(80).unwrap_err().to_string();
    assert!(error.contains("max_taps"), "{error}");
    let resampled = |max_taps| {
        let filter = PolyphaseFilter::WindowOfHalfLength {
            window,
            half_length: 10,
            max_taps,
        };
        resample_poly(input, 1, 4, filter, PolyphasePadding::Reflect, &cancel)
    };
    assert!(resampled(81).is_ok());
    let error = resampled(80).unwrap_err().to_string();
    assert!(error.contains("max_taps"), "{error}");
}
