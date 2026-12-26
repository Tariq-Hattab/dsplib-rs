// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `lfilter_zi` and `sosfilt_zi` against SciPy's functions of the same names. Reference:
//! `tests/data/filter_zi_reference_scipy.json`, written by
//! `crates/dsplib-filter/scripts/make_reference_filter_zi.py` with the version inside.

use dsplib_filter::{DspError, lfilter_zi, sosfilt_zi};

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Returns the largest absolute error divided by the larger of one and the largest reference
/// magnitude.
fn close(got: &[f64], want: &[f64], what: &str) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    let mut worst = 0.0_f64;
    for (a, b) in got.iter().zip(want) {
        assert!((a - b).abs() <= 1e-10 * scale, "{what}: {a} vs {b}");
        worst = worst.max((a - b).abs() / scale);
    }
    worst
}

#[test]
fn steady_states_match_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/filter_zi_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let transfer = reference["lfilter"].as_array().unwrap();
    let mut worst = 0.0_f64;
    for case in transfer {
        let what = case["name"].as_str().unwrap();
        let zi = lfilter_zi(&numbers(&case["b"]), &numbers(&case["a"])).unwrap();
        worst = worst.max(close(&zi, &numbers(&case["zi"]), what));
    }
    assert_eq!(transfer.len(), 8);
    let cascades = reference["sosfilt"].as_array().unwrap();
    for case in cascades {
        let what = case["name"].as_str().unwrap();
        let sections: Vec<[f64; 6]> = serde_json::from_value(case["sections"].clone()).unwrap();
        let zi: Vec<f64> = sosfilt_zi(&sections).unwrap().concat();
        let want: Vec<f64> = case["zi"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(numbers)
            .collect();
        worst = worst.max(close(&zi, &want, what));
    }
    println!("MEASURED filter_zi_vs_scipy::steady_states {worst:e}");
    assert_eq!(cascades.len(), 4);
}

#[test]
fn filters_without_a_steady_state_are_rejected() {
    for (b, a) in [
        (&[][..], &[1.0][..]),
        (&[1.0][..], &[0.0, 0.0][..]),
        (&[1.0][..], &[1.0, -1.0][..]),
        (&[f64::NAN][..], &[1.0][..]),
    ] {
        assert!(
            matches!(lfilter_zi(b, a), Err(DspError::Invalid(_))),
            "{b:?} {a:?}"
        );
    }
    assert!(matches!(sosfilt_zi(&[]), Err(DspError::Invalid(_))));
}
