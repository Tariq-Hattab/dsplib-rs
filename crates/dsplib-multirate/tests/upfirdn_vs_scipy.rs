// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Polyphase resampling and FIR decimation against SciPy.

use std::sync::atomic::AtomicBool;

use dsplib_filter::DEFAULT_FIR_TAP_LIMIT;
use dsplib_multirate::{
    DecimationFilter, Planar, PolyphaseFilter, PolyphasePadding, UpfirdnPadding, Window, decimate,
    polyphase_as_filter_with, resample_poly, upfirdn,
};

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Returns the largest difference over the output scale.
fn close(got: &[f64], want: &[f64], what: &str) -> f64 {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    let mut worst = 0.0_f64;
    for (a, b) in got.iter().zip(want) {
        assert!((a - b).abs() <= 1e-12 * scale, "{what}: {a} vs {b}");
        worst = worst.max((a - b).abs() / scale);
    }
    worst
}

#[test]
fn short_filters_leave_empty_phases_at_zero() {
    let input = Planar::new(&[2.0, 3.0], 1).unwrap();
    let cancel = AtomicBool::new(false);
    // SciPy 1.17.1 upfirdn([1.], [2., 3.], up=3).
    let raw = upfirdn(&[1.0], input, 3, 1, UpfirdnPadding::default(), &cancel).unwrap();
    assert_eq!(raw.samples(), [2.0, 0.0, 0.0, 3.0]);

    // SciPy 1.17.1 resample_poly([2., 3.], 5, 1, window=[1.]).
    let scaled = resample_poly(
        input,
        5,
        1,
        PolyphaseFilter::Taps(&[1.0]),
        PolyphasePadding::default(),
        &cancel,
    )
    .unwrap();
    assert_eq!(
        scaled.samples(),
        [10.0, 0.0, 0.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0]
    );

    // SciPy 1.17.1 resample_poly([2., 3.], 5, 2, window=[1., 2., 3., 4.], padtype="wrap").
    let wrapped = resample_poly(
        input,
        5,
        2,
        PolyphaseFilter::Taps(&[1.0, 2.0, 3.0, 4.0]),
        PolyphasePadding::Wrap,
        &cancel,
    )
    .unwrap();
    assert_eq!(wrapped.samples(), [20.0, 40.0, 15.0, 45.0, 0.0]);
}

#[test]
fn oversized_positions_and_filter_lengths_return_errors() {
    let input = Planar::new(&[2.0, 3.0], 1).unwrap();
    let cancel = AtomicBool::new(false);
    let up = usize::MAX;
    assert!(upfirdn(&[1.0], input, up, 1, UpfirdnPadding::default(), &cancel).is_err());
    let filter = PolyphaseFilter::Taps(&[1.0]);
    let pad = PolyphasePadding::default();
    assert!(resample_poly(input, up, 1, filter, pad, &cancel).is_err());

    let half_length = usize::MAX / 4 + 1;
    let window = Window::Hamming;
    let design = PolyphaseFilter::WindowOfHalfLength {
        window,
        half_length,
        max_taps: usize::MAX,
    };
    assert!(resample_poly(input, 1, 2, design, pad, &cancel).is_err());
    assert!(polyphase_as_filter_with(2.0, 1.0, window, half_length, usize::MAX).is_err());
}

#[test]
fn upfirdn_resample_poly_and_fir_decimate_match_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/upfirdn_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let taps = numbers(&reference["taps"]);
    let signal = numbers(&reference["signal"]);
    let cancel = AtomicBool::new(false);
    let factor = |case: &serde_json::Value, key: &str| case[key].as_u64().unwrap() as usize;

    let mut refused = 0;
    let mut worst = 0.0_f64;
    let cases = reference["upfirdn"].as_array().unwrap();
    for case in cases {
        let padding: UpfirdnPadding = serde_json::from_value(case["padding"].clone()).unwrap();
        let x = numbers(&case["signal"]);
        let what = format!("{padding:?} {case}");
        let got = upfirdn(
            &taps,
            Planar::new(&x, 1).unwrap(),
            factor(case, "up"),
            factor(case, "down"),
            padding,
            &cancel,
        );
        if case["output"].is_null() {
            assert!(got.is_err(), "{what} should be rejected");
            refused += 1;
        } else {
            worst = worst.max(close(
                got.unwrap().samples(),
                &numbers(&case["output"]),
                &what,
            ));
        }
    }
    println!("MEASURED upfirdn_vs_scipy::upfirdn {worst:e}");
    assert_eq!((cases.len(), refused), (240, 24));

    let mut worst = 0.0_f64;
    let cases = reference["resample_poly"].as_array().unwrap();
    for case in cases {
        let padding: PolyphasePadding = serde_json::from_value(case["padding"].clone()).unwrap();
        let filter = match case["filter"].as_str().unwrap() {
            "taps" => PolyphaseFilter::Taps(&taps),
            "kaiser" => PolyphaseFilter::Window(Window::Kaiser { beta: 5.0 }),
            "hamming" => PolyphaseFilter::Window(Window::Hamming),
            other => panic!("no filter {other}"),
        };
        let got = resample_poly(
            Planar::new(&signal, 1).unwrap(),
            factor(case, "up"),
            factor(case, "down"),
            filter,
            padding,
            &cancel,
        )
        .unwrap();
        worst = worst.max(close(
            got.samples(),
            &numbers(&case["output"]),
            &format!("{padding:?} {filter:?} {}", case["up"]),
        ));
    }
    println!("MEASURED upfirdn_vs_scipy::resample_poly {worst:e}");
    assert_eq!(cases.len(), 168);

    let mut worst = 0.0_f64;
    let cases = reference["decimate_fir"].as_array().unwrap();
    for case in cases {
        let got = decimate(
            Planar::new(&signal, 1).unwrap(),
            factor(case, "factor"),
            case["order"].as_u64().map(|n| n as usize),
            DecimationFilter::Fir,
            case["zero_phase"].as_bool().unwrap(),
            DEFAULT_FIR_TAP_LIMIT,
            &cancel,
        )
        .unwrap();
        worst = worst.max(close(
            got.samples(),
            &numbers(&case["output"]),
            &case.to_string(),
        ));
    }
    println!("MEASURED upfirdn_vs_scipy::decimate_fir {worst:e}");
    assert_eq!(cases.len(), 4);

    // A factor of two designs 41 taps, which a `fir_max_taps` of 40 rejects.
    let fir = |limit| {
        let input = Planar::new(&signal, 1).unwrap();
        decimate(input, 2, None, DecimationFilter::Fir, true, limit, &cancel)
    };
    assert!(fir(41).is_ok());
    let error = fir(40).unwrap_err().to_string();
    assert!(error.contains("max_taps"), "{error}");
}

#[test]
fn rows_are_independent_and_bad_requests_are_rejected() {
    let cancel = AtomicBool::new(false);
    let taps = [0.5, 1.0, -0.25];
    let rows = [1.0, 2.0, -3.0, 4.0, 0.5, -1.0, 7.0, 2.0];
    let both = Planar::new(&rows, 2).unwrap();
    let joined = upfirdn(&taps, both, 3, 2, UpfirdnPadding::Reflect, &cancel).unwrap();
    for (channel, row) in rows.chunks(4).enumerate() {
        let alone = upfirdn(
            &taps,
            Planar::new(row, 1).unwrap(),
            3,
            2,
            UpfirdnPadding::Reflect,
            &cancel,
        )
        .unwrap();
        assert_eq!(joined.rows().nth(channel).unwrap(), alone.samples());
    }
    assert!(upfirdn(&[], both, 1, 1, UpfirdnPadding::default(), &cancel).is_err());
    assert!(upfirdn(&taps, both, 0, 1, UpfirdnPadding::default(), &cancel).is_err());
    assert!(upfirdn(&taps, both, 1, 0, UpfirdnPadding::default(), &cancel).is_err());
    let window = PolyphaseFilter::Window(Window::Kaiser { beta: 5.0 });
    let padding = PolyphasePadding::default();
    assert!(resample_poly(both, 2, 0, window, padding, &cancel).is_err());
    assert!(resample_poly(both, 2, 3, PolyphaseFilter::Taps(&[]), padding, &cancel).is_err());
    // Equal factors return the input, even for one sample.
    let one = [4.5];
    let same = resample_poly(
        Planar::new(&one, 1).unwrap(),
        3,
        3,
        window,
        PolyphasePadding::Reflect,
        &cancel,
    )
    .unwrap();
    assert_eq!(same.samples(), one);
    let cancelled = resample_poly(both, 3, 3, window, padding, &AtomicBool::new(true));
    assert!(matches!(
        cancelled,
        Err(dsplib_multirate::DspError::Cancelled)
    ));
}
