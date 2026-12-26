// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests frequency-sampling filter design through the public API.

use dsplib_filter::{DEFAULT_FIR_TAP_LIMIT, FrequencySamplingDesign, Window, fir_magnitude_db};

const RATE: f64 = 1000.0;

fn design(taps: usize, frequencies: &[f64], gains: &[f64]) -> FrequencySamplingDesign {
    FrequencySamplingDesign {
        taps,
        frequencies_hz: frequencies.to_vec(),
        gains: gains.to_vec(),
        window: Window::Hamming,
        sample_rate_hz: RATE,
        antisymmetric: false,
        grid_size: None,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    }
}

fn linear(coefficients: &[f64], hz: &[f64]) -> Vec<f64> {
    fir_magnitude_db(coefficients, hz, RATE)
        .unwrap()
        .iter()
        .map(|db| 10.0_f64.powf(db / 20.0))
        .collect()
}

#[test]
fn a_flat_response_of_one_is_an_impulse() {
    // A unity response must give a unit impulse, which checks the transform
    // normalization.
    let taps = 101;
    let coefficients = design(taps, &[0.0, 500.0], &[1.0, 1.0])
        .coefficients()
        .unwrap();
    assert_eq!(coefficients.len(), taps);
    let center = taps / 2;
    assert!(
        (coefficients[center] - 1.0).abs() < 1e-9,
        "the center tap was {}",
        coefficients[center]
    );
    for (index, value) in coefficients.iter().enumerate() {
        if index != center {
            assert!(value.abs() < 1e-9, "tap {index} was {value}");
        }
    }
}

#[test]
fn a_flat_response_of_one_half_has_a_gain_of_one_half() {
    let coefficients = design(101, &[0.0, 500.0], &[0.5, 0.5])
        .coefficients()
        .unwrap();
    for gain in linear(&coefficients, &[0.0, 50.0, 200.0, 400.0, 500.0]) {
        assert!((gain - 0.5).abs() < 1e-9, "the gain was {gain}");
    }
}

#[test]
fn a_ramp_is_followed_across_the_band() {
    // The gain rises linearly from zero at DC to one at Nyquist.
    let coefficients = design(401, &[0.0, 500.0], &[0.0, 1.0])
        .coefficients()
        .unwrap();
    let probes = [50.0, 100.0, 200.0, 300.0, 400.0, 450.0];
    let measured = linear(&coefficients, &probes);
    let mut worst = 0.0_f64;
    for (frequency, gain) in probes.iter().zip(&measured) {
        let wanted = frequency / 500.0;
        assert!(gain.is_finite(), "gain at {frequency} Hz");
        worst = worst.max((gain - wanted).abs());
    }
    println!("FREQUENCY_SAMPLING_RAMP worst={worst:.5}");
    assert!(worst < 0.01, "the ramp was off by {worst}");
}

#[test]
fn a_shelf_holds_two_levels_with_a_stated_transition() {
    // A correction curve: unity below 40 Hz, a quarter above 60 Hz, and a stated slope in
    // between.
    let coefficients = design(401, &[0.0, 40.0, 60.0, 500.0], &[1.0, 1.0, 0.25, 0.25])
        .coefficients()
        .unwrap();
    let measured = linear(&coefficients, &[0.0, 20.0, 35.0, 65.0, 200.0, 500.0]);
    for gain in &measured[..3] {
        assert!((gain - 1.0).abs() < 0.02, "the low shelf was {gain}");
    }
    for gain in &measured[3..] {
        assert!((gain - 0.25).abs() < 0.02, "the high shelf was {gain}");
    }
    // The middle lies between the two shelves.
    let middle = linear(&coefficients, &[50.0])[0];
    assert!(
        (middle - 0.625).abs() < 0.05,
        "the transition read {middle} at its midpoint"
    );
}

#[test]
fn a_repeated_frequency_makes_a_step() {
    // A repeated frequency requests a step. The response rings there.
    let coefficients = design(201, &[0.0, 100.0, 100.0, 500.0], &[1.0, 1.0, 0.0, 0.0])
        .coefficients()
        .unwrap();
    let measured = linear(&coefficients, &[10.0, 80.0, 130.0, 300.0, 500.0]);
    assert!((measured[0] - 1.0).abs() < 0.05);
    assert!((measured[1] - 1.0).abs() < 0.05);
    for gain in &measured[2..] {
        assert!(*gain < 0.05, "the stopband reached {gain}");
    }
}

#[test]
fn the_coefficients_are_symmetric_so_the_phase_is_linear() {
    let coefficients = design(201, &[0.0, 100.0, 200.0, 500.0], &[0.2, 1.0, 0.4, 0.0])
        .coefficients()
        .unwrap();
    for (front, back) in coefficients.iter().zip(coefficients.iter().rev()) {
        assert!((front - back).abs() < 1e-12, "{front} against {back}");
    }
    assert_eq!(
        design(201, &[0.0, 500.0], &[1.0, 1.0]).group_delay_samples(),
        100.0
    );
}

#[test]
fn the_grid_is_the_next_power_of_two_above_the_tap_count() {
    // The grid has 1 + 2^ceil(log2(taps)) points. A tap count that just exceeds a power
    // of two takes the next one.
    assert_eq!(design(101, &[0.0, 500.0], &[1.0, 1.0]).grid_points(), 129);
    assert_eq!(design(127, &[0.0, 500.0], &[1.0, 1.0]).grid_points(), 129);
    assert_eq!(design(129, &[0.0, 500.0], &[1.0, 1.0]).grid_points(), 257);
    assert_eq!(design(131, &[0.0, 500.0], &[1.0, 1.0]).grid_points(), 257);
}

#[test]
fn malformed_responses_are_rejected() {
    // A symmetric filter with an even number of taps must have zero gain at Nyquist.
    assert!(
        design(100, &[0.0, 500.0], &[1.0, 1.0])
            .coefficients()
            .is_err()
    );
    assert!(
        design(0, &[0.0, 500.0], &[1.0, 1.0])
            .coefficients()
            .is_err()
    );
    // Starting above zero and ending below Nyquist.
    assert!(
        design(101, &[10.0, 500.0], &[1.0, 1.0])
            .coefficients()
            .is_err()
    );
    assert!(
        design(101, &[0.0, 400.0], &[1.0, 1.0])
            .coefficients()
            .is_err()
    );
    // Reject decreasing frequencies, mismatched list lengths, a single point and a NaN.
    assert!(
        design(101, &[0.0, 300.0, 200.0, 500.0], &[1.0, 1.0, 1.0, 1.0])
            .coefficients()
            .is_err()
    );
    assert!(design(101, &[0.0, 500.0], &[1.0]).coefficients().is_err());
    assert!(design(101, &[0.0], &[1.0]).coefficients().is_err());
    assert!(
        design(101, &[0.0, f64::NAN, 500.0], &[1.0, 1.0, 1.0])
            .coefficients()
            .is_err()
    );
    // Three points at one frequency.
    assert!(
        design(
            101,
            &[0.0, 100.0, 100.0, 100.0, 500.0],
            &[1.0, 1.0, 0.5, 0.0, 0.0]
        )
        .coefficients()
        .is_err()
    );
    // A step at zero or at Nyquist, which SciPy also rejects.
    for (frequencies, gains) in [
        ([0.0, 0.0, 500.0], [0.0, 1.0, 1.0]),
        ([0.0, 500.0, 500.0], [1.0, 1.0, 0.0]),
    ] {
        assert!(design(101, &frequencies, &gains).coefficients().is_err());
    }
    let mut bad = design(101, &[0.0, 500.0], &[1.0, 1.0]);
    bad.sample_rate_hz = 0.0;
    assert!(bad.coefficients().is_err());
}

#[test]
fn even_antisymmetric_and_grid_options_match_reference() {
    // `tests/data/firwin2_options_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_firwin2_options.py`: even tap counts, types
    // III and IV, `nfreqs` and a step, with a Hamming taper.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/firwin2_options_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let cases = reference["cases"].as_array().unwrap();
    let mut worst = 0.0_f64;
    for case in cases {
        let design = FrequencySamplingDesign {
            taps: case["taps"].as_u64().unwrap() as usize,
            frequencies_hz: serde_json::from_value(case["frequencies_hz"].clone()).unwrap(),
            gains: serde_json::from_value(case["gains"].clone()).unwrap(),
            window: Window::Hamming,
            sample_rate_hz: reference["rate"].as_f64().unwrap(),
            antisymmetric: case["antisymmetric"].as_bool().unwrap(),
            grid_size: case["grid_size"].as_u64().map(|points| points as usize),
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        };
        let got = design.coefficients().unwrap();
        let want: Vec<f64> = serde_json::from_value(case["coefficients"].clone()).unwrap();
        assert_eq!(got.len(), want.len(), "{design:?}");
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() <= 1e-14, "{design:?}: {a} vs {b}");
            worst = worst.max((a - b).abs());
        }
    }
    println!("MEASURED filter_fir_frequency_sampling::frequency_sampling_design {worst:e}");
    assert_eq!(cases.len(), 12);
    // Requests that SciPy also rejects: gain where a type is always zero, and a grid no
    // larger than the filter.
    for (taps, gains, antisymmetric, grid_size) in [
        (51, [1.0, 1.0], true, None),
        (51, [0.0, 1.0], true, None),
        (50, [1.0, 0.0], true, None),
        (50, [1.0, 1.0], false, None),
        (51, [1.0, 1.0], false, Some(51)),
    ] {
        let design = FrequencySamplingDesign {
            taps,
            frequencies_hz: vec![0.0, 500.0],
            gains: gains.to_vec(),
            window: Window::Hamming,
            sample_rate_hz: RATE,
            antisymmetric,
            grid_size,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        };
        assert!(design.coefficients().is_err(), "{design:?}");
    }
}
