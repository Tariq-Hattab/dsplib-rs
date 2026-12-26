// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests equiripple filter design through the public API.

use dsplib_filter::{
    DEFAULT_FIR_TAP_LIMIT, EquirippleDesign, FirBand, RippleBand, equiripple_length,
    fir_magnitude_db, weights_for,
};

const RATE: f64 = 1000.0;

fn response(coefficients: &[f64], hz: &[f64]) -> Vec<f64> {
    fir_magnitude_db(coefficients, hz, RATE).unwrap()
}

#[test]
fn a_low_pass_meets_its_stated_specification() {
    // The designed filter holds the stated bands and weights.
    let weights = weights_for(0.1, 60.0).unwrap();
    let length = equiripple_length(10.0, 0.1, 60.0, RATE, DEFAULT_FIR_TAP_LIMIT).unwrap();
    let design = EquirippleDesign::for_band(
        FirBand::Lowpass { cutoff_hz: 40.0 },
        length,
        10.0,
        RATE,
        weights,
        DEFAULT_FIR_TAP_LIMIT,
    )
    .unwrap();
    let (taps, error) = design.coefficients_and_error().unwrap();
    assert_eq!(taps.len(), length);

    // Passband weight is one, so the weighted error is the passband's own
    // linear deviation, and the stopband's is that divided by its weight.
    let passband_db = 20.0 * (1.0 + error).log10();
    let stopband_db = -20.0 * (error / weights.1).log10();
    println!(
        "EQUIRIPPLE_LOWPASS taps={length} passband={passband_db:.4}dB stopband={stopband_db:.2}dB"
    );
    assert!(passband_db < 0.11, "passband rippled by {passband_db} dB");
    assert!(stopband_db > 59.0, "stopband reached only {stopband_db} dB");

    let measured = response(&taps, &[0.0, 20.0, 34.0, 46.0, 100.0, 300.0, 499.0]);
    for value in &measured[..3] {
        assert!(value.abs() < 0.11, "passband was {value} dB");
    }
    for value in &measured[3..] {
        assert!(*value < -59.0, "stopband was {value} dB");
    }
}

#[test]
fn the_stopband_ripple_is_equal() {
    // The peaks of the stopband have the same height up to Nyquist.
    let design = EquirippleDesign::for_band(
        FirBand::Lowpass { cutoff_hz: 100.0 },
        101,
        20.0,
        RATE,
        (1.0, 1.0),
        DEFAULT_FIR_TAP_LIMIT,
    )
    .unwrap();
    let taps = design.coefficients().unwrap();
    let probes: Vec<f64> = (0..40).map(|index| 120.0 + index as f64 * 9.0).collect();
    let measured = response(&taps, &probes);
    let peaks: Vec<f64> = measured
        .windows(3)
        .filter(|window| window[1] > window[0] && window[1] > window[2])
        .map(|window| window[1])
        .collect();
    assert!(peaks.len() >= 4, "found only {} peaks", peaks.len());
    let highest = peaks.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b));
    let lowest = peaks.iter().fold(f64::INFINITY, |a, b| a.min(*b));
    println!("EQUIRIPPLE_SIDELOBES highest={highest:.2}dB lowest={lowest:.2}dB");
    assert!(
        highest - lowest < 3.0,
        "the sidelobes spanned {highest} to {lowest} dB, which is not equiripple"
    );
}

#[test]
fn it_meets_a_specification_in_fewer_taps_than_a_windowed_sinc() {
    // An equiripple design meets the same transition and rejection in fewer taps than the
    // Kaiser rule.
    let transition = 10.0;
    let rejection = 60.0;
    let (kaiser_taps, window) =
        dsplib_filter::kaiser_length(transition, rejection, RATE, DEFAULT_FIR_TAP_LIMIT).unwrap();
    let windowed = dsplib_filter::FirDesign {
        taps: kaiser_taps,
        band: FirBand::Lowpass { cutoff_hz: 40.0 },
        window,
        sample_rate_hz: RATE,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    };
    let windowed_stop = response(&windowed.coefficients().unwrap(), &[46.0, 200.0, 499.0])
        .iter()
        .fold(f64::NEG_INFINITY, |a, b| a.max(*b));
    assert!(windowed_stop < -rejection);

    // Each design takes the length its own rule gives, then both are checked.
    let weights = weights_for(0.1, rejection).unwrap();
    let remez_taps =
        equiripple_length(transition, 0.1, rejection, RATE, DEFAULT_FIR_TAP_LIMIT).unwrap();
    let equiripple = EquirippleDesign::for_band(
        FirBand::Lowpass { cutoff_hz: 40.0 },
        remez_taps,
        transition,
        RATE,
        weights,
        DEFAULT_FIR_TAP_LIMIT,
    )
    .unwrap();
    let equiripple_stop = response(
        &equiripple.coefficients().unwrap(),
        &[46.0, 100.0, 200.0, 300.0, 400.0, 499.0],
    )
    .iter()
    .fold(f64::NEG_INFINITY, |a, b| a.max(*b));
    println!(
        "EQUIRIPPLE_LENGTH equiripple={remez_taps} at {equiripple_stop:.1}dB kaiser={kaiser_taps} at {windowed_stop:.1}dB"
    );
    assert!(
        equiripple_stop < -rejection,
        "the estimated length reached only {equiripple_stop} dB"
    );
    assert!(
        remez_taps < kaiser_taps,
        "equiripple needed {remez_taps} taps against Kaiser's {kaiser_taps}"
    );
}

#[test]
fn every_band_shape_meets_its_specification() {
    let weights = weights_for(0.5, 50.0).unwrap();
    let cases: Vec<(FirBand, Vec<f64>, Vec<f64>)> = vec![
        (
            FirBand::Lowpass { cutoff_hz: 100.0 },
            vec![0.0, 50.0, 90.0],
            vec![110.0, 300.0, 499.0],
        ),
        (
            FirBand::Highpass { cutoff_hz: 100.0 },
            vec![110.0, 300.0, 499.0],
            vec![0.0, 50.0, 90.0],
        ),
        (
            FirBand::Bandpass {
                low_hz: 100.0,
                high_hz: 200.0,
            },
            vec![110.0, 150.0, 190.0],
            vec![0.0, 80.0, 220.0, 499.0],
        ),
        (
            FirBand::Bandstop {
                low_hz: 100.0,
                high_hz: 200.0,
            },
            vec![0.0, 80.0, 220.0, 499.0],
            vec![110.0, 150.0, 190.0],
        ),
    ];
    for (band, pass, stop) in cases {
        let design =
            EquirippleDesign::for_band(band, 201, 20.0, RATE, weights, DEFAULT_FIR_TAP_LIMIT)
                .unwrap();
        let taps = design.coefficients().unwrap();
        // A symmetric filter has linear phase.
        for (front, back) in taps.iter().zip(taps.iter().rev()) {
            assert!((front - back).abs() < 1e-12, "{band:?} is not symmetric");
        }
        for value in response(&taps, &pass) {
            assert!(value.abs() < 0.6, "{band:?} passband was {value} dB");
        }
        for value in response(&taps, &stop) {
            assert!(value < -49.0, "{band:?} stopband was {value} dB");
        }
    }
}

#[test]
fn the_weights_follow_from_ripple_and_attenuation() {
    let (pass, stop) = weights_for(0.1, 60.0).unwrap();
    assert_eq!(pass, 1.0);
    // 0.1 dB is a linear deviation of about 0.0116, and 60 dB is 0.001.
    assert!(
        (stop - 11.58).abs() < 0.05,
        "the weight ratio came out {stop}"
    );
    // At `20 log10(2)` dB the passband deviation is one and the stopband deviation is one half.
    // The stopband weight is therefore twice the passband weight.
    let (_, symmetric) = weights_for(20.0 * 2.0_f64.log10(), 20.0 * 2.0_f64.log10()).unwrap();
    assert!((symmetric - 2.0).abs() < 1e-9, "{symmetric}");
    assert!(weights_for(0.0, 60.0).is_err());
    assert!(weights_for(0.1, -1.0).is_err());
    assert!(weights_for(f64::NAN, 60.0).is_err());
}

#[test]
fn the_length_estimate_is_within_a_decibel_of_the_specification() {
    // A filter of the estimated length must meet its specification to within a decibel.
    for (transition, ripple, rejection) in
        [(10.0, 0.1, 60.0), (25.0, 0.01, 80.0), (50.0, 1.0, 40.0)]
    {
        let length =
            equiripple_length(transition, ripple, rejection, RATE, DEFAULT_FIR_TAP_LIMIT).unwrap();
        assert!(!length.is_multiple_of(2), "{length} taps is not odd");
        let weights = weights_for(ripple, rejection).unwrap();
        let design = EquirippleDesign::for_band(
            FirBand::Lowpass { cutoff_hz: 150.0 },
            length,
            transition,
            RATE,
            weights,
            DEFAULT_FIR_TAP_LIMIT,
        )
        .unwrap();
        let (_, error) = design.coefficients_and_error().unwrap();
        let achieved = -20.0 * (error / weights.1).log10();
        println!(
            "EQUIRIPPLE_ESTIMATE transition={transition} asked={rejection}dB taps={length} got={achieved:.2}dB"
        );
        assert!(
            achieved > rejection - 1.0,
            "{length} taps reached {achieved} dB against {rejection} asked"
        );
    }
    assert!(equiripple_length(0.0, 0.1, 60.0, RATE, DEFAULT_FIR_TAP_LIMIT).is_err());
    assert!(equiripple_length(10.0, 0.1, 60.0, 0.0, DEFAULT_FIR_TAP_LIMIT).is_err());
    assert!(equiripple_length(10.0, 0.0, 60.0, RATE, DEFAULT_FIR_TAP_LIMIT).is_err());
}

#[test]
fn the_group_delay_is_a_whole_number_of_samples() {
    let design = EquirippleDesign::for_band(
        FirBand::Lowpass { cutoff_hz: 40.0 },
        120,
        10.0,
        RATE,
        (1.0, 10.0),
        DEFAULT_FIR_TAP_LIMIT,
    )
    .unwrap();
    // An even count becomes the next odd one, so the delay is a whole number of samples.
    assert_eq!(design.taps, 121);
    assert_eq!(design.group_delay_samples(), 60.0);
}

#[test]
fn malformed_specifications_are_rejected() {
    let weights = (1.0, 10.0);
    let lowpass = FirBand::Lowpass { cutoff_hz: 40.0 };
    assert!(
        EquirippleDesign::for_band(lowpass, 121, 10.0, 0.0, weights, DEFAULT_FIR_TAP_LIMIT)
            .is_err()
    );
    assert!(
        EquirippleDesign::for_band(lowpass, 121, 0.0, RATE, weights, DEFAULT_FIR_TAP_LIMIT)
            .is_err()
    );
    assert!(
        EquirippleDesign::for_band(lowpass, 121, RATE, RATE, weights, DEFAULT_FIR_TAP_LIMIT)
            .is_err()
    );
    assert!(
        EquirippleDesign::for_band(lowpass, 121, 10.0, RATE, (1.0, 0.0), DEFAULT_FIR_TAP_LIMIT)
            .is_err()
    );
    // A transition so wide that the passband has no width.
    assert!(
        EquirippleDesign::for_band(lowpass, 121, 100.0, RATE, weights, DEFAULT_FIR_TAP_LIMIT)
            .is_err()
    );

    let mut design =
        EquirippleDesign::for_band(lowpass, 121, 10.0, RATE, weights, DEFAULT_FIR_TAP_LIMIT)
            .unwrap();
    // An even-length low-pass is zero at Nyquist, inside its stopband. SciPy also accepts
    // it.
    design.taps = 120;
    assert!(design.coefficients().is_ok());
    design.taps = 0;
    assert!(design.coefficients().is_err());
    design.taps = 121;
    design.max_iterations = Some(0);
    assert!(design.coefficients().is_err());
    design.max_iterations = None;
    let bands = std::mem::take(&mut design.bands);
    assert!(design.coefficients().is_err());
    design.bands = bands;

    // Overlapping bands, and a band past Nyquist.
    design.bands = vec![
        RippleBand {
            low_hz: 0.0,
            high_hz: 100.0,
            gain: 1.0,
            weight: 1.0,
        },
        RippleBand {
            low_hz: 50.0,
            high_hz: 400.0,
            gain: 0.0,
            weight: 1.0,
        },
    ];
    assert!(design.coefficients().is_err());
    design.bands[1] = RippleBand {
        low_hz: 200.0,
        high_hz: 600.0,
        gain: 0.0,
        weight: 1.0,
    };
    assert!(design.coefficients().is_err());
}

#[test]
fn even_differentiator_and_hilbert_designs_match_reference() {
    // `tests/data/remez_options_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_remez_options.py`. SciPy searches 16 grid
    // points per tap, and `pm-remez` has no grid. Taps agree to the grid's resolution.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/remez_options_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let cases = reference["cases"].as_array().unwrap();
    let mut largest = 0.0_f64;
    for case in cases {
        let edges: Vec<f64> = serde_json::from_value(case["bands_hz"].clone()).unwrap();
        let desired: Vec<f64> = serde_json::from_value(case["desired"].clone()).unwrap();
        let weight: Vec<f64> = serde_json::from_value(case["weight"].clone()).unwrap();
        let design = EquirippleDesign {
            taps: case["taps"].as_u64().unwrap() as usize,
            bands: edges
                .as_chunks::<2>()
                .0
                .iter()
                .zip(desired.iter().zip(&weight))
                .map(|(edge, (&gain, &weight))| RippleBand {
                    low_hz: edge[0],
                    high_hz: edge[1],
                    gain,
                    weight,
                })
                .collect(),
            sample_rate_hz: reference["rate"].as_f64().unwrap(),
            kind: serde_json::from_value(case["kind"].clone()).unwrap(),
            max_iterations: None,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        };
        let (got, error) = design.coefficients_and_error().unwrap();
        let want: Vec<f64> = serde_json::from_value(case["coefficients"].clone()).unwrap();
        assert_eq!(got.len(), want.len(), "{design:?}");
        let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let worst = got
            .iter()
            .zip(&want)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst <= 1e-3 * scale,
            "{design:?}: taps {worst:e} of {scale:e}"
        );
        largest = largest.max(worst / scale);
        let theirs = case["weighted_error"].as_f64().unwrap();
        assert!(
            error <= theirs * (1.0 + 1e-3),
            "{design:?}: weighted error {error:e} against SciPy's {theirs:e}"
        );
    }
    println!("MEASURED filter_fir_equiripple::equiripple_taps {largest:e}");
    assert_eq!(cases.len(), 8);
}
