// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wavelet filters, boundary modes and reconstruction against PyWavelets.

use dsplib_time_frequency::DwtWavelet;
use dsplib_time_frequency::dwt::{DwtMode, Shrinkage, dwt, idwt, threshold, wavedec, waverec};

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Returns the largest difference over the larger of one and the reference.
fn assert_close(got: &[f64], want: &[f64], what: &str) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let mut worst = 0.0_f64;
    for (a, b) in got.iter().zip(want) {
        assert!(
            (a - b).abs() <= 1e-12 * b.abs().max(1.0),
            "{what}: {a} vs {b}"
        );
        worst = worst.max((a - b).abs() / b.abs().max(1.0));
    }
    worst
}

#[test]
fn garrote_shrinkage_preserves_the_ratio_at_extreme_scales() {
    for scale in [1e-200, 1e200] {
        let mut coefficients = [scale, -scale, 0.5 * scale];
        threshold(&mut coefficients, 0.5 * scale, Shrinkage::Garrote, 0.0);
        assert_eq!(coefficients, [0.75 * scale, -0.75 * scale, 0.0]);
    }
    let mut zeros = [0.0, -0.0];
    threshold(&mut zeros, 0.0, Shrinkage::Garrote, 1.0);
    assert_eq!(zeros, [0.0, -0.0]);
}

#[test]
fn every_mode_matches_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/dwt_mode_reference_pywt.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the PyWavelets reference"))
            .unwrap();
    assert_eq!(reference["pywt_version"], "1.8.0");
    let (mut checked, mut refused) = (0, 0);
    let mut worst = 0.0_f64;
    for case in reference["cases"].as_array().unwrap() {
        let wavelet: DwtWavelet = serde_json::from_value(case["wavelet"].clone()).unwrap();
        let mode: DwtMode = serde_json::from_value(case["mode"].clone()).unwrap();
        let length = case["length"].as_u64().unwrap() as usize;
        let level = case["level"].as_u64().unwrap() as usize;
        let what = format!("{wavelet:?} {mode:?} length {length} level {level}");
        let signal: Vec<f64> = (0..length)
            .map(|i| {
                let i = i as f64;
                (i * 0.37).sin() + 0.01 * i + 0.3 * (i * 1.9).cos()
            })
            .collect();
        let got = wavedec(&signal, wavelet, Some(level), mode);
        if case["refused"].as_bool() == Some(true) {
            assert!(got.is_err(), "{what}: PyWavelets rejects this case");
            refused += 1;
            continue;
        }
        let got = got.unwrap_or_else(|error| panic!("{what}: {error}"));
        let want = case["coefficients"].as_array().unwrap();
        assert_eq!(want.len(), got.details.len() + 1, "{what}: levels");
        worst = worst.max(assert_close(&got.approximation, &numbers(&want[0]), &what));
        for (detail, expected) in got.details.iter().zip(&want[1..]) {
            worst = worst.max(assert_close(detail, &numbers(expected), &what));
        }
        let restored = waverec(&got, wavelet, mode).unwrap();
        worst = worst.max(assert_close(
            &restored,
            &numbers(&case["restored"]),
            &format!("{what} restored"),
        ));
        checked += 1;
    }
    println!("MEASURED dwt_modes_vs_pywt::every_mode {worst:e}");
    assert_eq!((checked, refused), (412, 20));
}

#[test]
fn every_wavelet_matches_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/dwt_wavelet_reference_pywt.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the PyWavelets reference"))
            .unwrap();
    assert_eq!(reference["pywt_version"], "1.8.0");
    let banks = reference["banks"].as_array().unwrap();
    for case in banks {
        let wavelet: DwtWavelet = serde_json::from_value(case["wavelet"].clone()).unwrap();
        let want: Vec<Vec<f64>> = case["filters"]
            .as_array()
            .unwrap()
            .iter()
            .map(numbers)
            .collect();
        assert_eq!(wavelet.filter_bank().unwrap().to_vec(), want, "{wavelet:?}");
        assert_eq!(wavelet.decomposition_low().unwrap(), want[0].as_slice());
    }
    assert_eq!(banks.len(), 106);
    let level = reference["level"].as_u64().unwrap() as usize;
    let signal = numbers(&reference["signal"]);
    let transforms = reference["transforms"].as_array().unwrap();
    let mut worst = 0.0_f64;
    for case in transforms {
        let wavelet: DwtWavelet = serde_json::from_value(case["wavelet"].clone()).unwrap();
        let mode: DwtMode = serde_json::from_value(case["mode"].clone()).unwrap();
        let what = format!("{wavelet:?} {mode:?}");
        let got = wavedec(&signal, wavelet, Some(level), mode).unwrap();
        let want = case["coefficients"].as_array().unwrap();
        worst = worst.max(assert_close(&got.approximation, &numbers(&want[0]), &what));
        for (detail, expected) in got.details.iter().zip(&want[1..]) {
            worst = worst.max(assert_close(detail, &numbers(expected), &what));
        }
        let restored = waverec(&got, wavelet, mode).unwrap();
        worst = worst.max(assert_close(
            &restored,
            &numbers(&case["restored"]),
            &format!("{what} restored"),
        ));
    }
    println!("MEASURED dwt_modes_vs_pywt::every_wavelet {worst:e}");
    assert_eq!(transforms.len(), 31 * 9);
    for wavelet in [
        DwtWavelet::Biorthogonal(1, 2),
        DwtWavelet::Biorthogonal(7, 7),
        DwtWavelet::ReverseBiorthogonal(4, 2),
    ] {
        assert!(wavelet.filter_bank().is_err(), "{wavelet:?}");
    }
}

#[test]
fn single_steps_levels_and_thresholds_match_reference() {
    // PyWavelets 1.8.0: `idwt([1, 2, 3, 4], None, "db2", "symmetric")`.
    let got = idwt(
        Some(&[1.0, 2.0, 3.0, 4.0]),
        None,
        DwtWavelet::Daubechies(2),
        DwtMode::Symmetric,
    )
    .unwrap();
    let want = [
        1.1900696943310818,
        1.5436230849243555,
        1.8971764755176292,
        2.250729866110903,
        2.6042832567041767,
        2.9578366472974507,
    ];
    assert_close(&got, &want, "idwt db2");
    // `idwt(None, [1, -2, 0.5, 4], "bior2.2", "periodization")`.
    let got = idwt(
        None,
        Some(&[1.0, -2.0, 0.5, 4.0]),
        DwtWavelet::Biorthogonal(2, 2),
        DwtMode::Periodization,
    )
    .unwrap();
    let want = [
        1.7677669529663689,
        -0.7071067811865474,
        -0.3535533905932738,
        2.3864853865045976,
        -0.5303300858899107,
        -0.1767766952966368,
        1.5909902576697321,
        -3.97747564417433,
    ];
    assert_close(&got, &want, "idwt bior2.2");
    assert!(idwt(None, None, DwtWavelet::Daubechies(2), DwtMode::Symmetric).is_err());
    // `dwt([3, 1, 4, 1, 5, 9, 2], "sym2", "antireflect")`.
    let (a, d) = dwt(
        &[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0],
        DwtWavelet::Symlet(2),
        DwtMode::Antireflect,
    )
    .unwrap();
    let want_a = [
        5.691529426551376,
        3.0525709927880476,
        2.7244015935672237,
        11.038796648198995,
        -3.8290281280925864,
    ];
    let want_d = [
        0.6470476127565872,
        2.2507298661105644,
        -0.9058666578604113,
        1.4235047480670655,
        -1.4235047480640959,
    ];
    assert_close(&a, &want_a, "dwt approximation");
    assert_close(&d, &want_d, "dwt detail");
    // `wavedec(range(100), "db3", level=None)` has four levels.
    let ramp: Vec<f64> = (0..100).map(f64::from).collect();
    let levels = wavedec(&ramp, DwtWavelet::Daubechies(3), None, DwtMode::Symmetric).unwrap();
    assert_eq!(levels.details.len(), 4);
    // `threshold(x, 1.0, mode, substitute)` for each mode.
    let x = [-3.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 3.0];
    let garrote = 2.6666666666666665;
    let shrunk = 0.8333333333333334;
    let cases: [(Shrinkage, f64, [f64; 9]); 10] = [
        (
            Shrinkage::Soft,
            0.0,
            [-2.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 2.0],
        ),
        (
            Shrinkage::Soft,
            0.25,
            [-2.0, -0.5, 0.0, 0.25, 0.25, 0.25, 0.0, 0.5, 2.0],
        ),
        (
            Shrinkage::Hard,
            0.0,
            [-3.0, -1.5, -1.0, 0.0, 0.0, 0.0, 1.0, 1.5, 3.0],
        ),
        (
            Shrinkage::Hard,
            0.25,
            [-3.0, -1.5, -1.0, 0.25, 0.25, 0.25, 1.0, 1.5, 3.0],
        ),
        (
            Shrinkage::Garrote,
            0.0,
            [-garrote, -shrunk, 0.0, 0.0, 0.0, 0.0, 0.0, shrunk, garrote],
        ),
        (
            Shrinkage::Garrote,
            0.25,
            [
                -garrote, -shrunk, 0.0, 0.25, 0.25, 0.25, 0.0, shrunk, garrote,
            ],
        ),
        (
            Shrinkage::Greater,
            0.0,
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.5, 3.0],
        ),
        (
            Shrinkage::Greater,
            0.25,
            [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 1.0, 1.5, 3.0],
        ),
        (
            Shrinkage::Less,
            0.0,
            [-3.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 0.0, 0.0],
        ),
        (
            Shrinkage::Less,
            0.25,
            [-3.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 0.25, 0.25],
        ),
    ];
    for (shrinkage, substitute, want) in cases {
        let mut got = x;
        threshold(&mut got, 1.0, shrinkage, substitute);
        assert_eq!(got, want, "{shrinkage:?} with {substitute}");
    }
}
