// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `thomson_f_test` against `detect_lines` of nitime 0.12.1.

use dsplib_spectrum::{
    Planar, PlanarBuf, ThomsonFTestFreedom, ThomsonFTestOptions, ThomsonFTestTapers,
    harmonic_f_threshold, thomson_f_test,
};
use serde_json::Value;

fn numbers(value: &Value) -> Vec<f64> {
    let values = value.as_array().expect("a list");
    values
        .iter()
        .map(|v| v.as_f64().expect("a number"))
        .collect()
}

fn reference() -> Value {
    serde_json::from_str(include_str!("data/thomson_f_test_reference_nitime.json"))
        .expect("read the reference")
}

#[test]
fn sinusoids_match_nitime() {
    let reference = reference();
    let signal = numbers(&reference["input"]);
    let given = reference["given_tapers"].as_array().expect("the tapers");
    let given = PlanarBuf::from_rows(given.iter().map(numbers)).expect("equal tapers");
    let cases = reference["cases"].as_array().expect("the cases");
    assert_eq!(cases.len(), 8);
    let size = |value: &Value| value.as_u64().map(|v| v as usize);
    for case in cases {
        let name = &case["name"];
        let tapers = match case["time_bandwidth"].as_f64() {
            Some(time_bandwidth) => ThomsonFTestTapers::Slepian {
                time_bandwidth,
                count: size(&case["count"]).expect("a count"),
                low_bias: case["low_bias"] == true,
            },
            None => ThomsonFTestTapers::Given(given.view()),
        };
        let options = ThomsonFTestOptions {
            tapers,
            nfft: size(&case["nfft"]),
            p_value: case["p"].as_f64(),
            freedom: ThomsonFTestFreedom::OnePerTaper,
        };
        let found = thomson_f_test(&signal, &options).expect("a valid test");
        assert_eq!(Some(found.tapers), size(&case["tapers_used"]), "{name}");
        let threshold = case["threshold"].as_f64().expect("a threshold");
        assert!((found.threshold / threshold - 1.0).abs() < 1e-12, "{name}");
        let frequencies: Vec<f64> = found.sinusoids.iter().map(|s| s.frequency).collect();
        assert_eq!(frequencies, numbers(&case["frequencies"]), "{name}");
        let beta = numbers(&case["beta_re"])
            .into_iter()
            .zip(numbers(&case["beta_im"]));
        for (sinusoid, (re, im)) in found.sinusoids.iter().zip(beta) {
            let error = (sinusoid.beta.re - re).hypot(sinusoid.beta.im - im) / re.hypot(im);
            assert!(error < 1e-12, "{name}: {error:e}");
        }
    }
}

#[test]
fn two_degrees_of_freedom_per_taper_give_the_threshold_of_harmonic_f() {
    let signal = numbers(&reference()["input"]);
    let options = ThomsonFTestOptions {
        p_value: Some(0.01),
        freedom: ThomsonFTestFreedom::TwoPerTaper,
        ..ThomsonFTestOptions::new(4.0, 7)
    };
    let found = thomson_f_test(&signal, &options).expect("a valid test");
    let expected = harmonic_f_threshold(7, 0.01).expect("seven tapers");
    assert!((found.threshold / expected - 1.0).abs() < 1e-9);
    assert!(found.sinusoids.iter().all(|s| s.f_statistic > expected));
}

#[test]
fn invalid_input_is_an_error() {
    let options = ThomsonFTestOptions::new(4.0, 7);
    assert!(thomson_f_test(&[], &options).is_err());
    assert!(thomson_f_test(&[f64::NAN; 64], &options).is_err());
    let signal = [1.0; 64];
    assert!(thomson_f_test(&signal, &ThomsonFTestOptions::new(4.0, 1)).is_err());
    for p in [0.0, 1.0, -0.1, f64::NAN] {
        let options = ThomsonFTestOptions {
            p_value: Some(p),
            ..options
        };
        assert!(thomson_f_test(&signal, &options).is_err(), "{p}");
    }
    let (short, zero) = (vec![1.0; 64], vec![0.0; 128]);
    for tapers in [&short, &zero] {
        let tapers = Planar::new(tapers, 2).expect("two tapers");
        let options = ThomsonFTestOptions {
            tapers: ThomsonFTestTapers::Given(tapers),
            ..options
        };
        assert!(thomson_f_test(&signal, &options).is_err());
    }
}
