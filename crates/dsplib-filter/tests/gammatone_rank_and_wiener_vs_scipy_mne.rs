// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Gammatone and cosine-squared designs, order, Wiener and median filters, and piecewise
//! detrending against SciPy and MNE.

use std::sync::atomic::AtomicBool;

use serde_json::Value;

use dsplib_filter::{
    MedianBoundary, MedianMiddle, Planar, SignalBlockLimits, cosine_squared_fir, detrend_pieces,
    gammatone_fir, gammatone_iir, median_filter_at, order_filter, wiener,
};

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/gammatone_rank_and_wiener_filters_reference.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    assert_eq!(reference["mne_version"], "1.11.0");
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

/// The largest difference over the largest reference magnitude.
fn relative_error(got: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let scale = expected.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let worst = got
        .iter()
        .zip(expected)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    if scale == 0.0 { worst } else { worst / scale }
}

#[test]
fn gammatone_matches_reference() {
    let reference = reference();
    let rate = |case: &Value| case["fs"].as_f64().unwrap_or(2.0);
    let mut worst = 0.0_f64;
    for case in reference["gammatone"]["fir"].as_array().unwrap() {
        let order = case["order"].as_u64().unwrap_or(4) as usize;
        let taps = case["numtaps"].as_u64().map(|n| n as usize);
        let got = gammatone_fir(case["freq"].as_f64().unwrap(), rate(case), order, taps).unwrap();
        worst = worst.max(relative_error(&got, &numbers(&case["b"])));
    }
    for case in reference["gammatone"]["iir"].as_array().unwrap() {
        let (b, a) = gammatone_iir(case["freq"].as_f64().unwrap(), rate(case)).unwrap();
        worst = worst.max(relative_error(&b, &numbers(&case["b"])));
        worst = worst.max(relative_error(&a, &numbers(&case["a"])));
    }
    println!("gammatone {worst:e}");
    assert!(worst <= GAMMATONE_BOUND, "{worst:e}");
    assert!(gammatone_fir(600.0, 1000.0, 4, None).is_err());
    assert!(gammatone_fir(40.0, 1000.0, 25, None).is_err());
    assert!(gammatone_fir(40.0, 1000.0, 0, None).is_err());
    assert!(gammatone_iir(0.0, 1000.0).is_err());
}

#[test]
fn order_filter_matches_reference() {
    let reference = reference();
    let signal = numbers(&reference["signal"]);
    for case in reference["order_filter"].as_array().unwrap() {
        let domain: Vec<bool> = numbers(&case["domain"]).iter().map(|x| *x != 0.0).collect();
        let rank = case["rank"].as_u64().unwrap() as usize;
        let marked = domain.iter().filter(|mark| **mark).count();
        // SciPy 1.17.1 ignores the gaps for interior ranks. Check those ranks
        // against the sorted, marked samples in each zero-padded window.
        if marked < domain.len() && rank > 0 && rank + 1 < marked {
            let got = order_filter(&signal, &domain, rank).unwrap();
            let radius = domain.len() / 2;
            let mut padded = vec![0.0; radius];
            padded.extend_from_slice(&signal);
            padded.resize(signal.len() + 2 * radius, 0.0);
            let expected: Vec<_> = padded
                .windows(domain.len())
                .map(|window| {
                    let mut selected: Vec<_> = window
                        .iter()
                        .zip(&domain)
                        .filter_map(|(&value, &keep)| keep.then_some(value))
                        .collect();
                    selected.sort_by(f64::total_cmp);
                    selected[rank]
                })
                .collect();
            assert_eq!(got, expected, "{domain:?} rank {rank}");
            continue;
        }
        let got = order_filter(&signal, &domain, rank).unwrap();
        assert_eq!(got, numbers(&case["output"]), "{domain:?} rank {rank}");
    }
    assert_eq!(
        order_filter(&signal, &[false, true, true, true, false], 1).unwrap(),
        order_filter(&signal, &[true, true, true], 1).unwrap()
    );
    assert!(order_filter(&signal, &[true, true], 0).is_err());
    assert!(order_filter(&signal, &[true, false, true], 2).is_err());
}

#[test]
fn wiener_matches_reference() {
    let reference = reference();
    let signal = numbers(&reference["signal"]);
    let mut worst = 0.0_f64;
    for case in reference["wiener"].as_array().unwrap() {
        let size = case["size"].as_u64().unwrap() as usize;
        let got = wiener(&signal, size, case["noise"].as_f64()).unwrap();
        worst = worst.max(relative_error(&got, &numbers(&case["output"])));
    }
    println!("wiener {worst:e}");
    assert!(worst <= WIENER_BOUND, "{worst:e}");
    assert!(wiener(&signal, 0, None).is_err());
    assert!(wiener(&[], 3, None).is_err());
}

#[test]
fn the_median_origin_matches_reference() {
    let reference = reference();
    let signal = numbers(&reference["signal"]);
    let input = Planar::new(&signal, 1).unwrap();
    let limits = SignalBlockLimits {
        max_channels: 1,
        max_frames: 64,
        max_block_bytes: 1 << 16,
    };
    let cancel = AtomicBool::new(false);
    let run = |width, origin, boundary| {
        median_filter_at(
            input,
            &limits,
            width,
            origin,
            boundary,
            MedianMiddle::Upper,
            &cancel,
        )
    };
    for case in reference["median_origin"].as_array().unwrap() {
        let boundary: MedianBoundary = serde_json::from_value(case["boundary"].clone()).unwrap();
        let width = case["width"].as_u64().unwrap() as usize;
        let origin = case["origin"].as_i64().unwrap() as isize;
        let got = run(width, origin, boundary).unwrap();
        assert_eq!(
            got.samples(),
            numbers(&case["output"]).as_slice(),
            "{boundary:?} over {width} at {origin}"
        );
    }
    assert!(run(4, -3, MedianBoundary::Edge).is_err());
    assert!(run(4, 2, MedianBoundary::Edge).is_err());
}

#[test]
fn piecewise_detrend_matches_reference() {
    let reference = reference();
    let detrend = &reference["detrend"];
    let mut worst = 0.0_f64;
    for case in detrend["cases"].as_array().unwrap() {
        let name = case["signal"].as_str().unwrap();
        let mut data = numbers(&detrend["signals"][name]);
        let scale = data.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let breakpoints: Vec<usize> = numbers(&case["breakpoints"])
            .iter()
            .map(|x| *x as usize)
            .collect();
        detrend_pieces(&mut data, &breakpoints).unwrap();
        let expected = numbers(&case["output"]);
        let error = data
            .iter()
            .zip(&expected)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        worst = worst.max(error / scale);
    }
    println!("detrend {worst:e}");
    assert!(worst <= DETREND_BOUND, "{worst:e}");
    assert!(detrend_pieces(&mut [1.0, 2.0], &[3]).is_err());
}

#[test]
fn cosine_squared_fir_matches_reference() {
    let reference = reference();
    let mut worst = 0.0_f64;
    for case in reference["design_mne_c_filter"].as_array().unwrap() {
        let got = cosine_squared_fir(
            case["sfreq"].as_f64().unwrap(),
            case["l_freq"].as_f64(),
            case["h_freq"].as_f64(),
            case["l_trans_bandwidth"].as_f64(),
            case["h_trans_bandwidth"].as_f64().unwrap(),
        )
        .unwrap();
        worst = worst.max(relative_error(&got, &numbers(&case["h"])));
    }
    println!("mne c {worst:e}");
    assert!(worst <= COSINE_SQUARED_FIR_BOUND, "{worst:e}");
    assert!(cosine_squared_fir(1000.0, Some(0.01), Some(40.0), Some(5.0), 5.0).is_err());
    assert!(cosine_squared_fir(1000.0, None, Some(499.0), None, 50.0).is_err());
}

// The largest accepted differences from SciPy and MNE, relative to the largest reference
// value.
const GAMMATONE_BOUND: f64 = 1e-14;
const WIENER_BOUND: f64 = 1e-14;
const DETREND_BOUND: f64 = 1e-14;
const COSINE_SQUARED_FIR_BOUND: f64 = 2e-15;
