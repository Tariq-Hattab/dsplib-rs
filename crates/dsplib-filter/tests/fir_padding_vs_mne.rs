// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Padding modes of finite impulse response (FIR) filtering against MNE.

use std::sync::atomic::AtomicBool;

use dsplib_filter::{BandRequest, FirPadding, PhaseMode, Planar, fir_segment};

#[test]
fn every_padding_matches_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/fir_padding_reference_mne.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the MNE reference")).unwrap();
    assert_eq!(reference["mne_version"], "1.11.0");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let rate = reference["rate"].as_f64().unwrap();
    let taps = BandRequest::lowpass(40.0)
        .resolve(rate)
        .unwrap()
        .coefficients_for(PhaseMode::Zero)
        .unwrap();
    let cancel = AtomicBool::new(false);
    let cases = reference["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 22);
    let mut largest = 0.0_f64;
    for case in cases {
        let frames = case["frames"].as_u64().unwrap();
        let input = numbers(&reference["inputs"][frames.to_string()]);
        let padding = match case["pad"].as_str().unwrap() {
            "reflect_limited" => FirPadding::ReflectLimited,
            "edge" => FirPadding::Edge,
            "constant" => FirPadding::Zeros,
            // MNE's `reflect` is an odd reflection over at most `frames - 1` samples, the
            // same as `reflect_limited`.
            "reflect" => FirPadding::ReflectLimited,
            "symmetric" => FirPadding::Symmetric,
            "linear_ramp" => FirPadding::LinearRamp,
            "wrap" => FirPadding::Wrap,
            "mean" => FirPadding::Mean,
            "median" => FirPadding::Median,
            "minimum" => FirPadding::Minimum,
            "maximum" => FirPadding::Maximum,
            other => panic!("no padding {other}"),
        };
        let block = Planar::new(&input, 1).unwrap();
        let got = fir_segment(block, &taps, PhaseMode::Zero, padding, &cancel).unwrap();
        let want = numbers(&case["output"]);
        let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let worst = got
            .samples()
            .iter()
            .zip(&want)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst <= 1e-12 * scale,
            "{padding:?} on {frames} frames: {worst:e} against {scale:e}"
        );
        largest = largest.max(worst / scale);
    }
    println!("MEASURED fir_padding_vs_mne::fir_padding_modes {largest:e}");
}
