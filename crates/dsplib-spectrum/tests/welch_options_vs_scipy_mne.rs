// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Welch taper, sidedness and frequency range options against SciPy and MNE.

use dsplib_spectrum::{Detrend, SpectrumOptions, Window, welch};

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn sides_sampling_and_ranges_match_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/welch_options_reference.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    assert_eq!(reference["mne_version"], "1.11.0");
    let signal = numbers(&reference["signal"]);
    let cases = reference["cases"].as_array().unwrap();
    for case in cases {
        fn from<T: serde::de::DeserializeOwned>(case: &serde_json::Value, key: &str) -> T {
            serde_json::from_value(case[key].clone()).unwrap()
        }
        let options = SpectrumOptions {
            rate: reference["rate"].as_f64().unwrap(),
            segment: reference["segment"].as_u64().unwrap() as usize,
            overlap: reference["overlap"].as_u64().unwrap() as usize,
            window: match case["window"].as_str().unwrap() {
                "hann" => Window::Hann,
                "hamming" => Window::Hamming,
                other => panic!("no window {other}"),
            },
            window_sampling: from(case, "window_sampling"),
            detrend: Detrend::Constant,
            scaling: from(case, "scaling"),
            average: from(case, "average"),
            padded_length: Some(case["padded_length"].as_u64().unwrap() as usize),
            sides: from(case, "sides"),
            frequency_range: from(case, "frequency_range"),
        };
        let got = welch(&signal, &options).unwrap();
        let frequencies = numbers(&case["frequencies"]);
        let power = numbers(&case["power"]);
        assert_eq!(got.frequencies.len(), frequencies.len(), "{options:?}");
        for (a, b) in got.frequencies.iter().zip(&frequencies) {
            assert!((a - b).abs() < 1e-12, "{options:?}: frequency {a} vs {b}");
        }
        let scale = power.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (a, b) in got.power.iter().zip(&power) {
            assert!(
                (a - b).abs() <= 1e-12 * scale,
                "{options:?}: power {a} vs {b}"
            );
        }
    }
    assert_eq!(cases.len(), 12);
    let empty = SpectrumOptions {
        frequency_range: Some([12.6, 12.9]),
        ..SpectrumOptions::new(100.0, 32)
    };
    assert!(welch(&signal, &empty).is_err());
    let reversed = SpectrumOptions {
        frequency_range: Some([20.0, 5.0]),
        ..SpectrumOptions::new(100.0, 32)
    };
    assert!(welch(&signal, &reversed).is_err());
}
