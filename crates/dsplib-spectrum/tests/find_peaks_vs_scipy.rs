// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `find_peaks_with`, `peak_prominences` and `peak_widths` against SciPy, bit for bit. References:
//! `tests/data/find_peaks_reference_scipy.json`, written by
//! `crates/dsplib-spectrum/scripts/make_reference_find_peaks.py`.

use serde_json::Value;

use dsplib_spectrum::{FindPeaksOptions, find_peaks_with, peak_prominences, peak_widths};

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/find_peaks_reference_scipy.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    reference
}

#[test]
fn every_condition_matches_reference_bit_for_bit() {
    let reference = reference();
    let x = floats(&reference["signal"]);
    for (number, case) in reference["cases"].as_array().unwrap().iter().enumerate() {
        let options: FindPeaksOptions = serde_json::from_value(case["options"].clone()).unwrap();
        let found = find_peaks_with(&x, &options).unwrap();
        let what = format!("case {number}");
        assert_eq!(found.peaks, indices(&case["peaks"]), "{what}: peaks");
        let properties = case["properties"].as_object().unwrap();
        let mut checked = 0;
        let mut same_f = |key: &str, ours: Option<&Vec<f64>>| {
            assert_eq!(
                ours.is_some(),
                properties.contains_key(key),
                "{what}: {key}"
            );
            if let Some(ours) = ours {
                assert_eq!(ours, &floats(&properties[key]), "{what}: {key}");
                checked += 1;
            }
        };
        same_f("peak_heights", found.peak_heights.as_ref());
        same_f("left_thresholds", found.left_thresholds.as_ref());
        same_f("right_thresholds", found.right_thresholds.as_ref());
        same_f(
            "prominences",
            found.prominences.as_ref().map(|p| &p.prominences),
        );
        same_f("widths", found.widths.as_ref().map(|w| &w.widths));
        same_f(
            "width_heights",
            found.widths.as_ref().map(|w| &w.width_heights),
        );
        same_f("left_ips", found.widths.as_ref().map(|w| &w.left_ips));
        same_f("right_ips", found.widths.as_ref().map(|w| &w.right_ips));
        let mut same_i = |key: &str, ours: Option<&Vec<usize>>| {
            assert_eq!(
                ours.is_some(),
                properties.contains_key(key),
                "{what}: {key}"
            );
            if let Some(ours) = ours {
                assert_eq!(ours, &indices(&properties[key]), "{what}: {key}");
                checked += 1;
            }
        };
        same_i("plateau_sizes", found.plateau_sizes.as_ref());
        same_i("left_edges", found.left_edges.as_ref());
        same_i("right_edges", found.right_edges.as_ref());
        same_i(
            "left_bases",
            found.prominences.as_ref().map(|p| &p.left_bases),
        );
        same_i(
            "right_bases",
            found.prominences.as_ref().map(|p| &p.right_bases),
        );
        assert_eq!(checked, properties.len(), "{what}: every property compared");
    }
}

#[test]
fn prominences_and_widths_match_reference_bit_for_bit() {
    let reference = reference();
    let x = floats(&reference["signal"]);
    let peaks = indices(&reference["peaks"]);
    assert!(peaks.len() > 20);
    for case in reference["standalone"].as_array().unwrap() {
        let wlen = case["wlen"].as_f64();
        let rel_height = case["rel_height"].as_f64().unwrap();
        let prominences = peak_prominences(&x, &peaks, wlen).unwrap();
        assert_eq!(prominences.prominences, floats(&case["prominences"][0]));
        assert_eq!(prominences.left_bases, indices(&case["prominences"][1]));
        assert_eq!(prominences.right_bases, indices(&case["prominences"][2]));
        let widths = peak_widths(&x, &peaks, rel_height, None, wlen).unwrap();
        assert_eq!(widths.widths, floats(&case["widths"][0]));
        assert_eq!(widths.width_heights, floats(&case["widths"][1]));
        assert_eq!(widths.left_ips, floats(&case["widths"][2]));
        assert_eq!(widths.right_ips, floats(&case["widths"][3]));
        let given = peak_widths(&x, &peaks, rel_height, Some(&prominences), None).unwrap();
        assert_eq!(given, widths);
    }
}

#[test]
fn invalid_arguments_are_rejected() {
    let x = [0.0, 1.0, 0.0, 2.0, 0.0];
    let distance = FindPeaksOptions {
        distance: Some(0.5),
        ..FindPeaksOptions::default()
    };
    assert!(find_peaks_with(&x, &distance).is_err());
    assert!(peak_prominences(&x, &[1], Some(1.0)).is_err());
    assert!(peak_prominences(&x, &[9], None).is_err());
    assert!(peak_widths(&x, &[1], -0.1, None, None).is_err());
    for value in [f64::NAN, f64::INFINITY] {
        let options = FindPeaksOptions {
            distance: Some(value),
            ..FindPeaksOptions::default()
        };
        assert!(find_peaks_with(&x, &options).is_err());
        assert!(peak_widths(&x, &[1], value, None, None).is_err());
    }
    let mut given = peak_prominences(&x, &[0], None).unwrap();
    given.prominences[0] = -1.0;
    assert!(peak_widths(&x, &[0], 0.5, Some(&given), None).is_err());
}
