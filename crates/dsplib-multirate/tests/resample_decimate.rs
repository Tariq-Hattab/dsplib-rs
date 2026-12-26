// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of `resample::decimate` that use only the public API.

use std::sync::atomic::AtomicBool;

use dsplib_filter::DEFAULT_FIR_TAP_LIMIT;
use dsplib_filter::primitives::design::iir::{Band, Family, IirDesign};
use dsplib_filter::primitives::design::response::magnitude_db;
use dsplib_multirate::{
    DecimationFilter, DecimationRequest, DspError, Planar, decimate, verify_antialias,
};

const RATE: f64 = 1000.0;

fn antialias(cutoff_hz: f64, order: usize) -> Vec<[f64; 6]> {
    IirDesign {
        family: Family::Butterworth,
        band: Band::Lowpass { cutoff_hz },
        order,
    }
    .sections(RATE)
    .unwrap()
}

#[test]
fn a_cascade_that_passes_the_folding_band_is_rejected() {
    let request = DecimationRequest {
        factor: 4,
        sample_rate_hz: RATE,
        min_attenuation_db: 80.0,
    };
    // A first-order low-pass at the new Nyquist rejects far less than 80 dB.
    assert!(matches!(
        verify_antialias(&antialias(125.0, 1), &request),
        Err(DspError::Invalid(_))
    ));
    // An eighth-order Butterworth is 3 dB down at its cutoff in one pass. With
    // the cutoff at the new Nyquist, the folding band starts there.
    assert!(matches!(
        verify_antialias(&antialias(125.0, 8), &request),
        Err(DspError::Invalid(_))
    ));
    // The same order meets the requirement with a cutoff of 40 Hz.
    let worst = verify_antialias(&antialias(40.0, 8), &request).unwrap();
    assert!(worst <= -80.0, "worst rejection was {worst} dB");
}

#[test]
fn the_reported_rejection_is_the_two_pass_figure() {
    let request = DecimationRequest {
        factor: 2,
        sample_rate_hz: RATE,
        min_attenuation_db: 1.0,
    };
    let sections = antialias(200.0, 4);
    let two_pass = verify_antialias(&sections, &request).unwrap();
    let one_pass = magnitude_db(&sections, &[250.0, 375.0, 500.0], RATE)
        .unwrap()
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    // A monotonic low-pass rejects least at the lowest frequency of the grid. In
    // decibels, two passes reject twice as much as one.
    assert!(
        (two_pass - 2.0 * one_pass).abs() < 1e-9,
        "{two_pass} is not twice {one_pass}"
    );
}

#[test]
fn invalid_requests_are_rejected() {
    let sections = antialias(100.0, 8);
    for request in [
        DecimationRequest {
            factor: 1,
            sample_rate_hz: RATE,
            min_attenuation_db: 60.0,
        },
        DecimationRequest {
            factor: 4,
            sample_rate_hz: 0.0,
            min_attenuation_db: 60.0,
        },
        DecimationRequest {
            factor: 4,
            sample_rate_hz: RATE,
            min_attenuation_db: 0.0,
        },
        DecimationRequest {
            factor: 4,
            sample_rate_hz: RATE,
            min_attenuation_db: f64::NAN,
        },
    ] {
        assert!(
            verify_antialias(&sections, &request).is_err(),
            "{request:?} was accepted"
        );
    }
}

#[test]
fn the_retained_count_is_the_ceiling_of_the_division() {
    for (samples, factor, expected) in [
        (1000_usize, 4_usize, 250_usize),
        (1001, 4, 251),
        (1002, 4, 251),
        (1003, 4, 251),
        (1004, 4, 251),
        (7, 3, 3),
    ] {
        assert_eq!(samples.div_ceil(factor), expected);
    }
}

#[test]
fn decimate_matches_reference() {
    // `tests/data/decimate_reference_scipy.json`, from
    // `crates/dsplib-multirate/scripts/make_reference_decimate.py`.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/decimate_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let rows = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
            .collect()
    };
    let signal = rows(&reference["signal"]);
    let input = Planar::new(&signal, 2).unwrap();
    let cancel = AtomicBool::new(false);
    let cases = reference["cases"].as_array().unwrap();
    let mut worst = 0.0_f64;
    for case in cases {
        let factor = case["factor"].as_u64().unwrap() as usize;
        let order = case["order"].as_u64().map(|n| n as usize);
        let zero_phase = case["zero_phase"].as_bool().unwrap();
        let got = decimate(
            input,
            factor,
            order,
            DecimationFilter::Iir,
            zero_phase,
            DEFAULT_FIR_TAP_LIMIT,
            &cancel,
        )
        .unwrap();
        let want = rows(&case["output"]);
        assert_eq!(got.samples().len(), want.len(), "{case:?}");
        for (a, b) in got.samples().iter().zip(&want) {
            assert!(
                (a - b).abs() <= 1e-10,
                "factor {factor} order {order:?} zero phase {zero_phase}: {a} vs {b}"
            );
            worst = worst.max((a - b).abs());
        }
    }
    println!("MEASURED resample_decimate::decimate_iir {worst:e}");
    assert_eq!(cases.len(), 8);
    let limit = DEFAULT_FIR_TAP_LIMIT;
    assert!(decimate(input, 0, None, DecimationFilter::Iir, true, limit, &cancel).is_err());
    let short = [1.0; 20];
    assert!(
        decimate(
            Planar::new(&short, 1).unwrap(),
            2,
            None,
            DecimationFilter::Iir,
            true,
            DEFAULT_FIR_TAP_LIMIT,
            &cancel
        )
        .is_err()
    );
}
