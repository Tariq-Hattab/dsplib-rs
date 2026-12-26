// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Checks the response of each infinite impulse response (IIR) cascade and compares the designs
//! with SciPy.
//! SciPy.

use dsplib_filter::DspError;
use dsplib_filter::bessel::BesselNorm;
use dsplib_filter::comb::{CombKind, comb, iircomb};
use dsplib_filter::notch::notch;
use dsplib_filter::peak::peak;
use dsplib_filter::primitives::design::iir::{Band, Family, IirDesign};
use dsplib_filter::primitives::design::response::{
    group_delay_samples, magnitude_db, magnitude_response,
};

const RATE: f64 = 1000.0;

/// The exact half-power point, in decibels.
const HALF_POWER_DB: f64 = -3.010_299_956_639_812;

fn grid(count: usize, rate: f64) -> Vec<f64> {
    (0..=count)
        .map(|index| (index as f64) * (rate / 2.0) / (count as f64))
        .collect()
}

fn at(sections: &[[f64; 6]], frequency: f64) -> f64 {
    magnitude_db(sections, &[frequency], RATE).unwrap()[0]
}

/// Returns the frequency of the zeros of a band-stop: the geometric center of
/// the pre-warped edges, mapped back to hertz.
fn bandstop_null(low_hz: f64, high_hz: f64) -> f64 {
    let nyquist = RATE / 2.0;
    let warp = |f: f64| 4.0 * (std::f64::consts::PI * (f / nyquist) / 2.0).tan();
    let center = (warp(low_hz) * warp(high_hz)).sqrt();
    (2.0 / std::f64::consts::PI) * (center / 4.0).atan() * nyquist
}

fn butter(band: Band, order: usize) -> Vec<[f64; 6]> {
    IirDesign {
        family: Family::Butterworth,
        band,
        order,
    }
    .sections(RATE)
    .unwrap()
}

#[test]
fn a_butterworth_lowpass_is_exactly_half_power_at_its_cutoff() {
    for order in 1..=12 {
        let sections = butter(Band::Lowpass { cutoff_hz: 40.0 }, order);
        assert!(
            (at(&sections, 40.0) - HALF_POWER_DB).abs() < 1e-9,
            "order {order} cutoff gain was {} dB",
            at(&sections, 40.0)
        );
        assert!(
            (at(&sections, 0.0) - 0.0).abs() < 1e-9,
            "order {order} DC gain"
        );
    }
}

#[test]
fn a_butterworth_highpass_is_exactly_half_power_at_its_cutoff_and_null_at_dc() {
    for order in 1..=12 {
        let sections = butter(Band::Highpass { cutoff_hz: 1.0 }, order);
        assert!(
            (at(&sections, 1.0) - HALF_POWER_DB).abs() < 1e-9,
            "order {order}"
        );
        assert!(at(&sections, 0.0) < -250.0, "order {order} passed DC");
        assert!(
            (at(&sections, RATE / 2.0)).abs() < 1e-9,
            "order {order} Nyquist gain"
        );
    }
}

#[test]
fn a_butterworth_bandpass_is_half_power_at_both_edges() {
    for order in 1..=8 {
        let sections = butter(
            Band::Bandpass {
                low_hz: 0.5,
                high_hz: 80.0,
            },
            order,
        );
        assert!(
            (at(&sections, 0.5) - HALF_POWER_DB).abs() < 1e-8,
            "order {order} low edge"
        );
        assert!(
            (at(&sections, 80.0) - HALF_POWER_DB).abs() < 1e-8,
            "order {order} high edge"
        );
        assert!(at(&sections, 0.0) < -100.0, "order {order} passed DC");
        assert!(
            at(&sections, RATE / 2.0) < -100.0,
            "order {order} passed Nyquist"
        );
    }
}

#[test]
fn a_butterworth_bandstop_is_half_power_at_both_edges_and_passes_outside() {
    for order in 1..=8 {
        let sections = butter(
            Band::Bandstop {
                low_hz: 48.0,
                high_hz: 52.0,
            },
            order,
        );
        assert!(
            (at(&sections, 48.0) - HALF_POWER_DB).abs() < 1e-7,
            "order {order} low edge"
        );
        assert!(
            (at(&sections, 52.0) - HALF_POWER_DB).abs() < 1e-7,
            "order {order} high edge"
        );
        assert!(at(&sections, 0.0).abs() < 1e-9, "order {order} DC gain");
        assert!(
            at(&sections, RATE / 2.0).abs() < 1e-9,
            "order {order} Nyquist gain"
        );
        // The null lies at the geometric center of the two pre-warped edges. A
        // response below -250 dB means that the zeros are on the unit circle.
        let null = bandstop_null(48.0, 52.0);
        assert!(
            (null - 49.96).abs() < 0.05,
            "order {order}: the null was computed at {null} Hz"
        );
        assert!(
            at(&sections, null) < -250.0,
            "order {order}: the null at {null} Hz was only {} dB",
            at(&sections, null)
        );
    }
}

#[test]
fn a_butterworth_magnitude_is_monotonic_in_each_band() {
    let sections = butter(Band::Lowpass { cutoff_hz: 40.0 }, 6);
    let response = magnitude_response(&sections, &grid(2000, RATE), RATE).unwrap();
    for pair in response.windows(2) {
        assert!(
            pair[1] <= pair[0] + 1e-12,
            "Butterworth magnitude rose from {} to {}",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn a_chebyshev_one_passband_ripples_by_exactly_the_requested_amount() {
    for ripple_db in [0.1_f64, 0.5, 1.0, 3.0] {
        for order in 2..=10 {
            let sections = IirDesign {
                family: Family::ChebyshevI { ripple_db },
                band: Band::Lowpass { cutoff_hz: 100.0 },
                order,
            }
            .sections(RATE)
            .unwrap();
            let band: Vec<f64> = (0..=4000)
                .map(|index| index as f64 * 100.0 / 4000.0)
                .collect();
            let response = magnitude_db(&sections, &band, RATE).unwrap();
            let highest = response.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lowest = response.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(
                highest <= 1e-9,
                "order {order} ripple {ripple_db}: passband exceeded unity by {highest} dB"
            );
            assert!(
                (lowest + ripple_db).abs() < 1e-6,
                "order {order}: passband floor was {lowest} dB, expected {}",
                -ripple_db
            );
            // The edge is where the response last touches the ripple floor.
            assert!(
                (at(&sections, 100.0) + ripple_db).abs() < 1e-6,
                "order {order}: edge gain was {} dB",
                at(&sections, 100.0)
            );
        }
    }
}

#[test]
fn a_chebyshev_two_stopband_never_rises_above_the_requested_floor() {
    for stop_db in [30.0_f64, 60.0, 80.0] {
        for order in 2..=10 {
            let sections = IirDesign {
                family: Family::ChebyshevII { stop_db },
                band: Band::Lowpass { cutoff_hz: 100.0 },
                order,
            }
            .sections(RATE)
            .unwrap();
            let stop: Vec<f64> = (0..=4000)
                .map(|index| 100.0 + index as f64 * (RATE / 2.0 - 100.0) / 4000.0)
                .collect();
            let response = magnitude_db(&sections, &stop, RATE).unwrap();
            let highest = response.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!(
                highest <= -stop_db + 1e-6,
                "order {order} floor {stop_db}: stopband peaked at {highest} dB"
            );
            assert!(
                (highest + stop_db).abs() < 1e-6,
                "order {order}: stopband is not equiripple at the requested floor"
            );
            assert!(at(&sections, 0.0).abs() < 1e-9, "order {order} DC gain");
        }
    }
}

#[test]
fn every_designed_section_is_normalized_and_strictly_stable() {
    let bands = [
        Band::Lowpass { cutoff_hz: 40.0 },
        Band::Highpass { cutoff_hz: 1.0 },
        Band::Bandpass {
            low_hz: 0.5,
            high_hz: 80.0,
        },
        Band::Bandstop {
            low_hz: 48.0,
            high_hz: 52.0,
        },
    ];
    let families = [
        Family::Butterworth,
        Family::ChebyshevI { ripple_db: 0.5 },
        Family::ChebyshevII { stop_db: 60.0 },
    ];
    for family in families {
        for band in bands {
            for order in 1..=8 {
                let sections = IirDesign {
                    family,
                    band,
                    order,
                }
                .sections(RATE)
                .unwrap_or_else(|error| {
                    panic!("{family:?} {band:?} order {order} failed to design: {error}")
                });
                assert!(!sections.is_empty());
                for section in &sections {
                    assert_eq!(section[3], 1.0, "a0 must be exactly one");
                    assert!(section.iter().all(|value| value.is_finite()));
                    assert!(
                        section[5].abs() < 1.0,
                        "|a2| must be inside the unit circle"
                    );
                    assert!(1.0 + section[4] + section[5] > 0.0);
                    assert!(1.0 - section[4] + section[5] > 0.0);
                }
            }
        }
    }
}

#[test]
fn a_filter_spec_holds_the_designed_sections_and_the_padding() {
    let sections = butter(
        Band::Bandpass {
            low_hz: 1.0,
            high_hz: 40.0,
        },
        4,
    );
    let spec = IirDesign {
        family: Family::Butterworth,
        band: Band::Bandpass {
            low_hz: 1.0,
            high_hz: 40.0,
        },
        order: 4,
    }
    .spec(RATE, dsplib_filter::Padding::Odd, 27)
    .unwrap();
    assert_eq!(spec.sections, sections);
    assert_eq!(spec.pad_samples, 27);
    for row in &spec.sections {
        assert_eq!(row[3], 1.0);
    }
}

#[test]
fn section_count_follows_the_order_and_the_band() {
    assert_eq!(butter(Band::Lowpass { cutoff_hz: 40.0 }, 4).len(), 2);
    assert_eq!(butter(Band::Lowpass { cutoff_hz: 40.0 }, 5).len(), 3);
    assert_eq!(
        butter(
            Band::Bandpass {
                low_hz: 1.0,
                high_hz: 40.0
            },
            4
        )
        .len(),
        4
    );
    assert_eq!(
        butter(
            Band::Bandstop {
                low_hz: 48.0,
                high_hz: 52.0
            },
            4
        )
        .len(),
        4
    );
}

/// Finds the frequency in `[low, high]` where the response crosses
/// [`HALF_POWER_DB`], by bisection.
///
/// The response is monotonic on each side of a notch, so there is one crossing.
fn half_power_crossing(sections: &[[f64; 6]], low: f64, high: f64) -> f64 {
    let (mut low, mut high) = (low, high);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if at(sections, middle) < HALF_POWER_DB {
            high = middle;
        } else {
            low = middle;
        }
    }
    0.5 * (low + high)
}

#[test]
fn a_notch_nulls_its_center_and_holds_the_stated_quality_factor() {
    for (frequency, quality) in [(50.0, 30.0), (60.0, 30.0), (60.0, 5.0), (200.0, 12.0)] {
        let cascade = [notch(frequency, quality, RATE).unwrap()];
        // The zeros of the numerator lie on the unit circle at `frequency`.
        assert!(
            at(&cascade, frequency) < -250.0,
            "{frequency} Hz notch was only {} dB",
            at(&cascade, frequency)
        );
        assert!((at(&cascade, 0.0)).abs() < 1e-9, "notch changed DC");
        assert!(
            (at(&cascade, RATE / 2.0)).abs() < 1e-9,
            "notch changed Nyquist"
        );
        let width = frequency / quality;
        let lower = half_power_crossing(&cascade, frequency - width, frequency);
        let upper = frequency + (frequency - half_power_crossing(&cascade, frequency, 0.0));
        let upper = {
            // Bisect the rising side for the upper crossing.
            let (mut low, mut high) = (frequency, (frequency + width).min(RATE / 2.0));
            for _ in 0..200 {
                let middle = 0.5 * (low + high);
                if at(&cascade, middle) < HALF_POWER_DB {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            let _ = upper;
            0.5 * (low + high)
        };
        // The quality factor is exact on the pre-warped axis. In hertz the bilinear
        // warp of the two edges changes the width.
        let measured = upper - lower;
        assert!(
            (measured - width).abs() <= 0.02 * width,
            "{frequency} Hz notch at Q={quality}: -3 dB width was {measured} Hz, expected {width} Hz"
        );
        // On the warped axis, the null is the geometric mean of the two crossings.
        let warp = |f: f64| (std::f64::consts::PI * f / RATE).tan();
        assert!(
            (warp(lower) * warp(upper) - warp(frequency).powi(2)).abs()
                < 1e-12 * warp(frequency).powi(2).max(1e-12),
            "{frequency} Hz notch is not symmetric about its null on the warped axis"
        );
    }
}

#[test]
fn a_peak_is_the_complement_of_its_notch() {
    let frequency = 60.0;
    let quality = 20.0;
    let notch_section = [notch(frequency, quality, RATE).unwrap()];
    let peak_section = [peak(frequency, quality, RATE).unwrap()];
    let points = grid(500, RATE);
    let notched = magnitude_response(&notch_section, &points, RATE).unwrap();
    let peaked = magnitude_response(&peak_section, &points, RATE).unwrap();
    for ((notched, peaked), frequency) in notched.iter().zip(&peaked).zip(&points) {
        // The two are power complements: |Hnotch|^2 + |Hpeak|^2 = 1 everywhere.
        let total = notched * notched + peaked * peaked;
        assert!(
            (total - 1.0).abs() < 1e-9,
            "at {frequency} Hz the notch and peak powers summed to {total}"
        );
    }
    assert!((at(&peak_section, frequency)).abs() < 1e-9);
}

#[test]
fn a_comb_notches_the_fundamental_and_every_requested_harmonic() {
    let sections = comb(50.0, 35.0, RATE, 4).unwrap();
    assert_eq!(sections.len(), 4);
    for harmonic in 1..=4 {
        let frequency = 50.0 * harmonic as f64;
        assert!(
            at(&sections, frequency) < -250.0,
            "harmonic {harmonic} at {frequency} Hz was {} dB",
            at(&sections, frequency)
        );
    }
    // Between the notches the comb loses less than 1 dB.
    for frequency in [10.0, 75.0, 125.0, 175.0, 300.0] {
        assert!(
            at(&sections, frequency) > -1.0,
            "{frequency} Hz lost {} dB between notches",
            at(&sections, frequency)
        );
    }
}

#[test]
fn a_harmonic_at_or_above_nyquist_is_rejected() {
    assert!(comb(200.0, 30.0, RATE, 2).is_ok());
    assert!(matches!(
        comb(200.0, 30.0, RATE, 3),
        Err(DspError::Invalid(_))
    ));
    assert!(matches!(
        comb(50.0, 30.0, RATE, 0),
        Err(DspError::Invalid(_))
    ));
}

#[test]
fn invalid_designs_are_rejected() {
    let cases: Vec<(IirDesign, f64)> = vec![
        (
            IirDesign {
                family: Family::Butterworth,
                band: Band::Lowpass { cutoff_hz: 500.0 },
                order: 4,
            },
            RATE,
        ),
        (
            IirDesign {
                family: Family::Butterworth,
                band: Band::Lowpass { cutoff_hz: 0.0 },
                order: 4,
            },
            RATE,
        ),
        (
            IirDesign {
                family: Family::Butterworth,
                band: Band::Lowpass { cutoff_hz: 40.0 },
                order: 0,
            },
            RATE,
        ),
        (
            IirDesign {
                family: Family::Butterworth,
                band: Band::Bandpass {
                    low_hz: 80.0,
                    high_hz: 40.0,
                },
                order: 4,
            },
            RATE,
        ),
        (
            IirDesign {
                family: Family::Butterworth,
                band: Band::Lowpass { cutoff_hz: 40.0 },
                order: 4,
            },
            0.0,
        ),
        (
            IirDesign {
                family: Family::ChebyshevI { ripple_db: 0.0 },
                band: Band::Lowpass { cutoff_hz: 40.0 },
                order: 4,
            },
            RATE,
        ),
        (
            IirDesign {
                family: Family::ChebyshevII { stop_db: -10.0 },
                band: Band::Lowpass { cutoff_hz: 40.0 },
                order: 4,
            },
            RATE,
        ),
    ];
    for (design, rate) in cases {
        assert!(
            matches!(design.sections(rate), Err(DspError::Invalid(_))),
            "{design:?} at {rate} Hz returned a design"
        );
    }
    let bessel = IirDesign {
        family: Family::Bessel {
            norm: BesselNorm::Magnitude,
        },
        band: Band::Lowpass { cutoff_hz: 40.0 },
        order: 25,
    };
    assert_eq!(bessel.sections(RATE).unwrap().len(), 13);
    assert!(notch(50.0, 0.0, RATE).is_err());
    assert!(notch(50.0, 30.0, 0.0).is_err());
    assert!(notch(600.0, 30.0, RATE).is_err());
}

#[test]
fn a_design_round_trips_through_its_serialized_form() {
    let design = IirDesign {
        family: Family::ChebyshevI { ripple_db: 0.5 },
        band: Band::Bandpass {
            low_hz: 1.0,
            high_hz: 40.0,
        },
        order: 4,
    };
    let text = serde_json::to_string(&design).unwrap();
    let parsed: IirDesign = serde_json::from_str(&text).unwrap();
    assert_eq!(design, parsed);
    assert_eq!(
        design.sections(RATE).unwrap(),
        parsed.sections(RATE).unwrap()
    );
}

#[test]
fn the_response_helpers_reject_invalid_inputs() {
    let sections = butter(Band::Lowpass { cutoff_hz: 40.0 }, 2);
    assert!(magnitude_response(&[], &[10.0], RATE).is_err());
    assert!(magnitude_response(&sections, &[600.0], RATE).is_err());
    assert!(magnitude_response(&sections, &[-1.0], RATE).is_err());
    assert!(magnitude_response(&sections, &[10.0], 0.0).is_err());
    assert!(magnitude_response(&[[1.0, 0.0, 0.0, 2.0, 0.0, 0.0]], &[10.0], RATE).is_err());
    // One pass of a Butterworth filter delays a low frequency.
    let delay = group_delay_samples(&sections, &[1.0], RATE).unwrap()[0];
    assert!(delay > 0.0 && delay.is_finite(), "group delay was {delay}");
}

#[test]
fn the_default_pad_length_matches_reference() {
    // SciPy 1.17.1: `sosfiltfilt`'s pad length for `butter(3, 40, fs=500)`,
    // `butter(4, 40, fs=500)` and `butter(3, [8, 30], "band", fs=500)`.
    let design = |order, band| IirDesign {
        family: Family::Butterworth,
        band,
        order,
    };
    let lowpass = Band::Lowpass { cutoff_hz: 40.0 };
    let bandpass = Band::Bandpass {
        low_hz: 8.0,
        high_hz: 30.0,
    };
    for (order, band, expected) in [(3, lowpass, 12), (4, lowpass, 15), (3, bandpass, 21)] {
        let sections = design(order, band).sections(500.0).unwrap();
        assert_eq!(
            dsplib_filter::sosfiltfilt_pad_samples(&sections),
            expected,
            "order {order} {band:?}"
        );
    }
}

#[test]
fn closed_form_families_above_order_twenty_four_match_reference() {
    // `tests/data/iir_high_order_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_iir_high_order.py`: SciPy's `sosfilt` from
    // rest, and the exact output at 60 digits.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/iir_high_order_reference_scipy.json"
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
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let cases = reference["cases"].as_array().unwrap();
    for case in cases {
        let design = IirDesign {
            family: serde_json::from_value(case["family"].clone()).unwrap(),
            band: serde_json::from_value(case["band"].clone()).unwrap(),
            order: case["order"].as_u64().unwrap() as usize,
        };
        let sections = design
            .sections(reference["rate"].as_f64().unwrap())
            .unwrap();
        assert_eq!(
            sections.len() as u64,
            case["sections"].as_u64().unwrap(),
            "{design:?}"
        );
        let spec = dsplib_filter::FilterSpec {
            sections,
            padding: dsplib_filter::Padding::Odd,
            pad_samples: 0,
            detrend: dsplib_filter::Detrend::None,
            initial_conditions: dsplib_filter::InitialConditions::Rest,
            direction: dsplib_filter::Direction::Forward,
        };
        let input = dsplib_filter::Planar::new(&signal, 1).unwrap();
        let got = dsplib_filter::iir_segment(input, &spec, &cancel).unwrap();
        let scipy = numbers(&case["output"]);
        let error = |want: &[f64], got: &[f64]| {
            let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(want)
                .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            worst / scale
        };
        // At order 40, rounding the coefficients of a Chebyshev I or elliptic filter
        // moves the output by up to 1e-7. The error may be at most four times that
        // of SciPy.
        let exact = numbers(&case["exact"]);
        let ours = error(&exact, got.samples());
        let theirs = error(&exact, &scipy);
        assert!(
            ours <= 4.0 * theirs.max(1e-11),
            "{design:?}: {ours:e} from the exact output, SciPy {theirs:e}"
        );
    }
    assert_eq!(cases.len(), 24);
}

#[test]
fn iircomb_matches_reference() {
    // `tests/data/iircomb_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_iircomb.py`: SciPy's `lfilter` from rest.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/iircomb_reference_scipy.json"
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
    let rate = reference["rate"].as_f64().unwrap();
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let cases = reference["cases"].as_array().unwrap();
    let mut largest = 0.0_f64;
    for case in cases {
        let what = format!(
            "{} {} {} {}",
            case["frequency_hz"], case["quality"], case["kind"], case["pass_zero"]
        );
        let sections = iircomb(
            case["frequency_hz"].as_f64().unwrap(),
            case["quality"].as_f64().unwrap(),
            rate,
            serde_json::from_value(case["kind"].clone()).unwrap(),
            case["pass_zero"].as_bool().unwrap(),
        )
        .unwrap();
        assert_eq!(
            sections.len(),
            numbers(&case["b"]).len() / 2,
            "{what}: the order is N and the sections hold it"
        );
        let spec = dsplib_filter::FilterSpec {
            sections,
            padding: dsplib_filter::Padding::Odd,
            pad_samples: 0,
            detrend: dsplib_filter::Detrend::None,
            initial_conditions: dsplib_filter::InitialConditions::Rest,
            direction: dsplib_filter::Direction::Forward,
        };
        let input = dsplib_filter::Planar::new(&signal, 1).unwrap();
        let got = dsplib_filter::iir_segment(input, &spec, &cancel).unwrap();
        let want = numbers(&case["output"]);
        let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let worst = got
            .samples()
            .iter()
            .zip(&want)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst <= 1e-10 * scale, "{what}: {worst:e} of {scale:e}");
        largest = largest.max(worst / scale);
    }
    println!("MEASURED filter_iir_design::iircomb {largest:e}");
    assert_eq!(cases.len(), 16);
    // SciPy rejects the same frequencies.
    for (frequency, rate) in [(0.0, 1000.0), (500.0, 1000.0), (33.0, 1000.0)] {
        assert!(
            matches!(
                iircomb(frequency, 30.0, rate, CombKind::Notch, false),
                Err(DspError::Invalid(_))
            ),
            "{frequency} {rate}"
        );
    }
}
