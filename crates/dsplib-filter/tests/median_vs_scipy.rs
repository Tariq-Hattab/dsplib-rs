// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The running median against SciPy's `ndimage.median_filter` and `signal.medfilt`.
//! `crates/dsplib-filter/scripts/make_reference_median.py` writes the reference,
//! `tests/data/median_reference_scipy.json`.

use std::sync::atomic::AtomicBool;

use dsplib_filter::{MedianBoundary, MedianMiddle, Planar, SignalBlockLimits, median_filter};

#[test]
fn every_edge_mode_matches_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/median_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let signal = numbers(&reference["signal"]);
    let input = Planar::new(&signal, 1).unwrap();
    let limits = SignalBlockLimits {
        max_channels: 1,
        max_frames: 64,
        max_block_bytes: 1 << 16,
    };
    let cancel = AtomicBool::new(false);
    for case in reference["cases"].as_array().unwrap() {
        let boundary: MedianBoundary = serde_json::from_value(case["boundary"].clone()).unwrap();
        let width = case["width"].as_u64().unwrap() as usize;
        let got = median_filter(
            input,
            &limits,
            width,
            boundary,
            MedianMiddle::Upper,
            &cancel,
        )
        .unwrap();
        assert_eq!(
            got.samples(),
            numbers(&case["output"]).as_slice(),
            "{boundary:?} over {width}"
        );
    }
}
