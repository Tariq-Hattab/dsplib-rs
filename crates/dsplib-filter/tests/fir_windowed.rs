// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests windowed-sinc filter design through the public API.

use dsplib_filter::{
    DEFAULT_FIR_TAP_LIMIT, DspError, FirBand, FirDesign, MultiEdgeFirDesign, Window,
    fir_magnitude_db, kaiser_length,
};

const RATE: f64 = 1000.0;

fn at(coefficients: &[f64], frequency: f64) -> f64 {
    fir_magnitude_db(coefficients, &[frequency], RATE).unwrap()[0]
}

fn design(band: FirBand, taps: usize) -> Vec<f64> {
    FirDesign {
        taps,
        band,
        window: Window::Hamming,
        sample_rate_hz: RATE,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    }
    .coefficients()
    .unwrap()
}

/// A windowed-sinc filter's cutoff is its half-amplitude point.
const HALF_AMPLITUDE_DB: f64 = -6.020_599_913_279_624;

/// A Hamming-windowed sinc's transition is about `3.3 fs / N` wide. A cutoff
/// closer to a band edge than that cannot be resolved at that tap count.
fn hamming_transition_hz(taps: usize) -> f64 {
    3.3 * RATE / taps as f64
}

#[test]
fn a_windowed_sinc_is_half_amplitude_at_its_cutoff() {
    for taps in [101_usize, 201, 501, 1001] {
        // Both cutoffs stay at least one transition width away from the band edge. See
        // `a_short_filter_keeps_its_cutoff_and_widens_its_transition`.
        let margin = hamming_transition_hz(taps);
        let low = design(FirBand::Lowpass { cutoff_hz: 40.0 }, taps);
        assert!(40.0 > margin, "{taps} taps cannot resolve a 40 Hz low-pass");
        assert!(
            (at(&low, 40.0) - HALF_AMPLITUDE_DB).abs() < 0.35,
            "{taps} taps: low-pass cutoff was {} dB",
            at(&low, 40.0)
        );
        assert!(at(&low, 0.0).abs() < 1e-9, "{taps} taps: DC gain");
        let cutoff = 100.0_f64;
        assert!(
            cutoff > margin,
            "{taps} taps cannot resolve a {cutoff} Hz high-pass"
        );
        let high = design(FirBand::Highpass { cutoff_hz: cutoff }, taps | 1);
        assert!(
            (at(&high, cutoff) - HALF_AMPLITUDE_DB).abs() < 0.35,
            "{taps} taps: high-pass cutoff was {} dB",
            at(&high, cutoff)
        );
        assert!(
            at(&high, RATE / 2.0).abs() < 1e-9,
            "{taps} taps: Nyquist gain"
        );
    }
}

#[test]
fn a_short_filter_keeps_its_cutoff_and_widens_its_transition() {
    // The -6 dB cutoff is where requested at any usable length. The transition is about
    // 3.3 fs / N wide, 33 Hz for 101 taps at 1 kHz. A few hertz below a 10 Hz high-pass
    // the gain has therefore hardly dropped.
    let probe = 4.0_f64;
    let short = design(FirBand::Highpass { cutoff_hz: 10.0 }, 101);
    let (long_taps, window) = kaiser_length(4.0, 60.0, RATE, DEFAULT_FIR_TAP_LIMIT).unwrap();
    let long = FirDesign {
        taps: long_taps | 1,
        band: FirBand::Highpass { cutoff_hz: 10.0 },
        window,
        sample_rate_hz: RATE,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    }
    .coefficients()
    .unwrap();
    for coefficients in [&short, &long] {
        assert!(
            (at(coefficients, 10.0) - HALF_AMPLITUDE_DB).abs() < 0.35,
            "the cutoff moved: {} dB",
            at(coefficients, 10.0)
        );
    }
    assert!(
        at(&long, probe) < at(&short, probe) - 20.0,
        "{long_taps} taps gave {} dB at {probe} Hz, against {} dB for 101 taps",
        at(&long, probe),
        at(&short, probe)
    );
}

#[test]
fn every_band_is_normalized_to_unity_where_its_passband_is_defined() {
    let taps = 401;
    assert!(at(&design(FirBand::Lowpass { cutoff_hz: 40.0 }, taps), 0.0).abs() < 1e-9);
    assert!(
        at(
            &design(FirBand::Highpass { cutoff_hz: 40.0 }, taps | 1),
            RATE / 2.0
        )
        .abs()
            < 1e-9
    );
    assert!(
        at(
            &design(
                FirBand::Bandstop {
                    low_hz: 45.0,
                    high_hz: 55.0
                },
                taps | 1
            ),
            0.0
        )
        .abs()
            < 1e-9
    );
    let bandpass = design(
        FirBand::Bandpass {
            low_hz: 8.0,
            high_hz: 32.0,
        },
        taps,
    );
    assert!(at(&bandpass, 20.0).abs() < 1e-9);
}

#[test]
fn the_coefficients_are_symmetric_so_the_phase_is_linear() {
    for band in [
        FirBand::Lowpass { cutoff_hz: 40.0 },
        FirBand::Highpass { cutoff_hz: 10.0 },
        FirBand::Bandpass {
            low_hz: 8.0,
            high_hz: 32.0,
        },
        FirBand::Bandstop {
            low_hz: 45.0,
            high_hz: 55.0,
        },
    ] {
        let taps = 301;
        let coefficients = design(band, taps);
        for index in 0..taps / 2 {
            let left = coefficients[index];
            let right = coefficients[taps - 1 - index];
            assert!(
                (left - right).abs() < 1e-12,
                "{band:?} is not symmetric at {index}: {left} vs {right}"
            );
        }
    }
}

#[test]
fn a_hamming_stopband_reaches_the_attenuation_its_sidelobes_allow() {
    // The window sets the stopband level: about -53 dB for a Hamming-windowed sinc at
    // any tap count. More taps only narrow the transition.
    let coefficients = design(FirBand::Lowpass { cutoff_hz: 40.0 }, 501);
    let stop: Vec<f64> = (0..=2000)
        .map(|index| 80.0 + index as f64 * (RATE / 2.0 - 80.0) / 2000.0)
        .collect();
    let worst = fir_magnitude_db(&coefficients, &stop, RATE)
        .unwrap()
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(worst < -50.0, "Hamming stopband peaked at {worst} dB");
}

#[test]
fn a_longer_filter_narrows_the_transition_without_deepening_the_stopband() {
    // The length of a windowed design sets the transition width, and the window sets the
    // attenuation. The two are independent.
    let width = |taps: usize| {
        let coefficients = design(FirBand::Lowpass { cutoff_hz: 40.0 }, taps);
        let mut edge = 40.0_f64;
        while edge < RATE / 2.0 && at(&coefficients, edge) > -50.0 {
            edge += 0.05;
        }
        edge - 40.0
    };
    let short = width(101);
    let long = width(401);
    assert!(
        long < short / 2.0,
        "quadrupling the taps did not narrow the transition: {short} then {long}"
    );
}

#[test]
fn the_kaiser_rule_returns_a_length_that_meets_its_requirement() {
    for (transition, attenuation) in [(5.0_f64, 60.0_f64), (2.0, 80.0), (10.0, 40.0)] {
        let (taps, window) =
            kaiser_length(transition, attenuation, RATE, DEFAULT_FIR_TAP_LIMIT).unwrap();
        assert!(!taps.is_multiple_of(2), "the length must be odd");
        let coefficients = FirDesign {
            taps,
            band: FirBand::Lowpass { cutoff_hz: 40.0 },
            window,
            sample_rate_hz: RATE,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        }
        .coefficients()
        .unwrap();
        // Checked against the measured response.
        let stop: Vec<f64> = (0..=2000)
            .map(|index| {
                let start = 40.0 + transition;
                start + index as f64 * (RATE / 2.0 - start) / 2000.0
            })
            .collect();
        let worst = fir_magnitude_db(&coefficients, &stop, RATE)
            .unwrap()
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            worst <= -attenuation,
            "{transition} Hz at {attenuation} dB: {taps} taps reached only {worst} dB"
        );
    }
}

#[test]
fn group_delay_is_half_the_filter_and_is_whole_only_for_an_odd_length() {
    assert_eq!(
        FirDesign {
            taps: 101,
            band: FirBand::Lowpass { cutoff_hz: 40.0 },
            window: Window::Hamming,
            sample_rate_hz: RATE,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        }
        .group_delay_samples(),
        50.0
    );
    assert_eq!(
        FirDesign {
            taps: 100,
            band: FirBand::Lowpass { cutoff_hz: 40.0 },
            window: Window::Hamming,
            sample_rate_hz: RATE,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        }
        .group_delay_samples(),
        49.5
    );
}

#[test]
fn impossible_requests_are_rejected() {
    let base = FirDesign {
        taps: 101,
        band: FirBand::Lowpass { cutoff_hz: 40.0 },
        window: Window::Hamming,
        sample_rate_hz: RATE,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    };
    // An even-length high-pass or band-stop is forced to zero at Nyquist.
    assert!(
        FirDesign {
            taps: 100,
            band: FirBand::Highpass { cutoff_hz: 40.0 },
            ..base.clone()
        }
        .coefficients()
        .is_err()
    );
    assert!(
        FirDesign {
            taps: 100,
            band: FirBand::Bandstop {
                low_hz: 45.0,
                high_hz: 55.0
            },
            ..base.clone()
        }
        .coefficients()
        .is_err()
    );
    for bad in [
        FirDesign {
            taps: 0,
            ..base.clone()
        },
        FirDesign {
            sample_rate_hz: 0.0,
            ..base.clone()
        },
        FirDesign {
            band: FirBand::Lowpass { cutoff_hz: 600.0 },
            ..base.clone()
        },
        FirDesign {
            band: FirBand::Lowpass { cutoff_hz: 0.0 },
            ..base.clone()
        },
        FirDesign {
            band: FirBand::Bandpass {
                low_hz: 40.0,
                high_hz: 8.0,
            },
            ..base.clone()
        },
    ] {
        assert!(bad.coefficients().is_err(), "{bad:?} should not design");
    }
    assert!(kaiser_length(0.0, 60.0, RATE, DEFAULT_FIR_TAP_LIMIT).is_err());
    assert!(kaiser_length(5.0, 0.0, RATE, DEFAULT_FIR_TAP_LIMIT).is_err());
    assert!(kaiser_length(600.0, 60.0, RATE, DEFAULT_FIR_TAP_LIMIT).is_err());
    assert!(fir_magnitude_db(&[], &[10.0], RATE).is_err());
    assert!(fir_magnitude_db(&[1.0], &[600.0], RATE).is_err());
}

#[test]
fn a_design_round_trips_through_its_serialized_form() {
    let design = FirDesign {
        taps: 201,
        band: FirBand::Bandpass {
            low_hz: 1.0,
            high_hz: 40.0,
        },
        window: Window::Kaiser { beta: 8.6 },
        sample_rate_hz: RATE,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    };
    let text = serde_json::to_string(&design).unwrap();
    let parsed: FirDesign = serde_json::from_str(&text).unwrap();
    assert_eq!(design, parsed);
    assert_eq!(
        design.coefficients().unwrap(),
        parsed.coefficients().unwrap()
    );
}

#[test]
fn windowed_design_options_match_reference() {
    // `tests/data/firwin_options_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_firwin_options.py`: several edges,
    // `pass_zero` either way, `width` and `scale=False`, with a Hamming taper.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/firwin_options_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let cases = reference["cases"].as_array().unwrap();
    let mut worst = 0.0_f64;
    for case in cases {
        let design = MultiEdgeFirDesign {
            taps: case["taps"].as_u64().unwrap() as usize,
            cutoffs_hz: serde_json::from_value(case["cutoffs_hz"].clone()).unwrap(),
            pass_zero: case["pass_zero"].as_bool().unwrap(),
            window: Window::Hamming,
            width_hz: case["width_hz"].as_f64(),
            scale: case["scale"].as_bool().unwrap(),
            sample_rate_hz: reference["rate"].as_f64().unwrap(),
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
    println!("MEASURED filter_fir_windowed::windowed_design {worst:e}");
    assert_eq!(cases.len(), 16);
    // Requests that SciPy also rejects: Nyquist passing with an even tap count, edges out
    // of order, and an edge at Nyquist.
    for (taps, cutoffs_hz, pass_zero) in [
        (100, vec![50.0, 120.0, 250.0], false),
        (101, vec![120.0, 50.0], false),
        (101, vec![500.0], true),
    ] {
        let design = MultiEdgeFirDesign {
            taps,
            cutoffs_hz,
            pass_zero,
            window: Window::Hamming,
            width_hz: None,
            scale: true,
            sample_rate_hz: RATE,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        };
        assert!(
            matches!(design.coefficients(), Err(DspError::Invalid(_))),
            "{design:?}"
        );
    }
}
