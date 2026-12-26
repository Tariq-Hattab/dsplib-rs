// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Stationary transforms, multiresolution analysis and wavelet packets against PyWavelets.
//! References: `tests/data/swt_packet_reference_pywt.json`, written by
//! `crates/dsplib-time-frequency/scripts/make_reference_swt_packet.py`.

use serde_json::Value;

use dsplib_time_frequency::DwtWavelet;
use dsplib_time_frequency::dwt::{
    DwtMode, MraTransform, PacketOrder, SwtLevel, SwtOptions, WaveletPacketNode, imra, iswt, mra,
    swt, swt_max_level, wavelet_packet_level, wavelet_packet_paths, wavelet_packet_reconstruct,
};

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn parse<T: serde::de::DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap()
}

fn worst(ours: &[f64], theirs: &[f64]) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    ours.iter()
        .zip(theirs)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
}

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/swt_packet_reference_pywt.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the PyWavelets reference"))
            .unwrap();
    assert_eq!(reference["pywt_version"], "1.8.0");
    reference
}

#[test]
fn swt_and_iswt_match_reference() {
    let reference = reference();
    let x = floats(&reference["even"]);
    let mut largest = 0.0_f64;
    for case in reference["swt"].as_array().unwrap() {
        let wavelet: DwtWavelet = parse(&case["wavelet"]);
        let options: SwtOptions = parse(&case["options"]);
        let what = format!("{wavelet:?} {options:?}");
        let ours = swt(&x, wavelet, &options).unwrap();
        let theirs: Vec<SwtLevel> = parse(&case["levels"]);
        assert_eq!(ours.len(), theirs.len(), "{what}");
        for (a, b) in ours.iter().zip(&theirs) {
            assert_eq!(
                a.approximation.is_some(),
                b.approximation.is_some(),
                "{what}"
            );
            if let (Some(a), Some(b)) = (&a.approximation, &b.approximation) {
                largest = largest.max(worst(a, b));
            }
            largest = largest.max(worst(&a.detail, &b.detail));
        }
        if case.get("iswt").is_some() {
            let back = iswt(&theirs, wavelet, options.norm).unwrap();
            largest = largest.max(worst(&back, &floats(&case["iswt"])));
            largest = largest.max(worst(&back, &x));
        }
    }
    println!("SWT worst={largest:.3e}");
    // The round trip of a reverse biorthogonal wavelet has the largest error.
    assert!(largest < 1e-11, "{largest}");
    assert_eq!(swt_max_level(96), 5);
    let haar = DwtWavelet::Daubechies(1);
    assert!(swt(&x[..95], haar, &SwtOptions::default()).is_err());
    let deep = SwtOptions {
        level: Some(6),
        ..SwtOptions::default()
    };
    assert!(swt(&x, haar, &deep).is_err());
    let normed = SwtOptions {
        norm: true,
        ..SwtOptions::default()
    };
    assert!(swt(&x, DwtWavelet::Biorthogonal(2, 4), &normed).is_err());
}

#[test]
fn mra_matches_reference_and_sums_to_the_signal() {
    let reference = reference();
    let mut largest = 0.0_f64;
    for case in reference["mra"].as_array().unwrap() {
        let wavelet: DwtWavelet = parse(&case["wavelet"]);
        let transform: MraTransform = parse(&case["transform"]);
        let x = floats(&reference[case["signal"].as_str().unwrap()]);
        let level = case["level"].as_u64().map(|v| v as usize);
        let ours = mra(&x, wavelet, level, transform).unwrap();
        let theirs = case["parts"].as_array().unwrap();
        assert_eq!(ours.len(), theirs.len(), "{wavelet:?} {transform:?}");
        for (a, b) in ours.iter().zip(theirs) {
            largest = largest.max(worst(a, &floats(b)));
        }
        largest = largest.max(worst(&imra(&ours).unwrap(), &x));
    }
    println!("MRA worst={largest:.3e}");
    assert!(largest < 1e-11, "{largest}");
}

#[test]
fn wavelet_packets_match_reference() {
    let reference = reference();
    let mut largest = 0.0_f64;
    for case in reference["packets"].as_array().unwrap() {
        let wavelet: DwtWavelet = parse(&case["wavelet"]);
        let mode: DwtMode = parse(&case["mode"]);
        let x = floats(&reference[case["signal"].as_str().unwrap()]);
        let level = case["level"].as_u64().map(|v| v as usize);
        let what = format!("{wavelet:?} {mode:?} {} level {level:?}", case["signal"]);
        let natural = wavelet_packet_level(&x, wavelet, mode, level, PacketOrder::Natural).unwrap();
        let theirs: Vec<WaveletPacketNode> = parse(&case["natural"]);
        assert_eq!(natural.len(), theirs.len(), "{what}");
        for (a, b) in natural.iter().zip(&theirs) {
            assert_eq!(a.path, b.path, "{what}");
            largest = largest.max(worst(&a.data, &b.data));
        }
        let freq = wavelet_packet_level(&x, wavelet, mode, level, PacketOrder::Frequency).unwrap();
        let paths: Vec<String> = parse(&case["freq_paths"]);
        assert_eq!(
            freq.iter().map(|n| n.path.clone()).collect::<Vec<_>>(),
            paths,
            "{what}"
        );
        let depth = case["depth"].as_u64().unwrap() as usize;
        assert_eq!(wavelet_packet_paths(depth, PacketOrder::Frequency), paths);
        let back = wavelet_packet_reconstruct(&freq, wavelet, mode, x.len()).unwrap();
        largest = largest.max(worst(&back, &floats(&case["reconstructed"])));
    }
    println!("PACKETS worst={largest:.3e}");
    assert!(largest < 1e-13, "{largest}");
    let x = floats(&reference["even"]);
    let haar = DwtWavelet::Daubechies(1);
    let nodes =
        wavelet_packet_level(&x, haar, DwtMode::Symmetric, Some(1), PacketOrder::Natural).unwrap();
    for samples in [0, x.len() - 2, x.len() + 2, usize::MAX] {
        assert!(wavelet_packet_reconstruct(&nodes, haar, DwtMode::Symmetric, samples).is_err());
    }
    assert!(
        wavelet_packet_level(&x, haar, DwtMode::Symmetric, Some(9), PacketOrder::Natural).is_err()
    );
}
