// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! IIR design and filtering against FieldTrip and SciPy on three channels sampled at 500 Hz.

#![cfg(all(feature = "filter", feature = "time-frequency"))]

use std::sync::atomic::AtomicBool;

#[path = "common/test_data.rs"]
mod test_data;

use dsplib::filter::iir::design::{Band, BesselNorm, Family, IirDesign};
use dsplib::{Detrend, Direction, FilterSpec, InitialConditions, Padding, Planar, iir_segment};
use serde_json::Value;
use sha2::{Digest, Sha256};

const RATE: f64 = 500.0;
const CHANNELS: usize = 3;
const FRAMES: usize = 1000;

/// The FieldTrip reference cases and the first three channels it filtered.
fn reference() -> (serde_json::Map<String, Value>, Vec<f64>) {
    let fieldtrip: Value = test_data::json("eeg_filters/reference.json");
    let samples_path = test_data::path("eeg_recording/samples.f64");
    let bytes = std::fs::read(samples_path).expect("read the decoded samples");
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        fieldtrip["samples_sha256"]
            .as_str()
            .expect("samples digest"),
        "the decoded samples differ from the ones FieldTrip filtered"
    );
    let samples: Vec<f64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .take(CHANNELS * FRAMES)
        .map(|&word| f64::from_le_bytes(word))
        .collect();
    let cases = fieldtrip["cases"].as_object().expect("cases").clone();
    (cases, samples)
}

fn numbers(cases: &serde_json::Map<String, Value>, name: &str) -> Vec<f64> {
    cases
        .get(name)
        .unwrap_or_else(|| panic!("the reference has no case {name}"))
        .as_array()
        .unwrap_or_else(|| panic!("case {name} is not a list"))
        .iter()
        .map(|value| value.as_f64().expect("a number"))
        .collect()
}

fn butterworth(band: Band, order: usize) -> Vec<[f64; 6]> {
    IirDesign {
        family: Family::Butterworth,
        band,
        order,
    }
    .sections(RATE)
    .expect("design the Butterworth filter")
}

/// The transfer function of a cascade: the product of its sections.
fn transfer_function(sections: &[[f64; 6]]) -> (Vec<f64>, Vec<f64>) {
    let multiply = |left: &[f64], right: &[f64]| {
        let mut product = vec![0.0; left.len() + right.len() - 1];
        for (i, a) in left.iter().enumerate() {
            for (j, b) in right.iter().enumerate() {
                product[i + j] += a * b;
            }
        }
        product
    };
    sections
        .iter()
        .fold((vec![1.0], vec![1.0]), |(b, a), section| {
            (multiply(&b, &section[..3]), multiply(&a, &section[3..]))
        })
}

/// Largest difference relative to the largest reference magnitude.
fn relative(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want
        .iter()
        .fold(0.0_f64, |most, value| most.max(value.abs()));
    got.iter()
        .zip(want)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |worst, (a, b)| worst.max((a - b).abs()))
        / scale
}

fn filter(
    samples: &[f64],
    sections: Vec<[f64; 6]>,
    padding: Padding,
    pad_samples: usize,
    initial_conditions: InitialConditions,
    direction: Direction,
) -> Vec<f64> {
    let spec = FilterSpec {
        sections,
        padding,
        pad_samples,
        detrend: Detrend::None,
        initial_conditions,
        direction,
    };
    iir_segment(
        Planar::new(samples, CHANNELS).expect("three channels"),
        &spec,
        &AtomicBool::new(false),
    )
    .expect("filter the channels")
    .into_samples()
}

/// Butterworth filters in each direction against FieldTrip. The tolerances allow for the
/// rounding of its transfer function, from which SciPy's cascade differs in the same way.
#[test]
fn butterworth_directions_match_reference() {
    let (cases, samples) = reference();
    let odd = |coefficients: usize| 3 * (coefficients - 1);
    let steady = InitialConditions::SteadyState;
    let runs = [
        (
            "but_lp40_twopass",
            butterworth(Band::Lowpass { cutoff_hz: 40.0 }, 6),
            odd(7),
            Direction::ForwardBackward,
            1e-12,
        ),
        (
            "but_hp5_onepass",
            butterworth(Band::Highpass { cutoff_hz: 5.0 }, 6),
            0,
            Direction::Forward,
            1e-7,
        ),
        (
            "but_hp5_onepass_reverse",
            butterworth(Band::Highpass { cutoff_hz: 5.0 }, 6),
            0,
            Direction::Reverse,
            1e-7,
        ),
        (
            "but_bp5_40_twopass_reverse",
            butterworth(
                Band::Bandpass {
                    low_hz: 5.0,
                    high_hz: 40.0,
                },
                4,
            ),
            odd(9),
            Direction::BackwardForward,
            1e-8,
        ),
        (
            "but_bp5_40_twopass_average",
            butterworth(
                Band::Bandpass {
                    low_hz: 5.0,
                    high_hz: 40.0,
                },
                4,
            ),
            odd(9),
            Direction::AverageOfBothOrders,
            1e-8,
        ),
        (
            "but_bs45_55_twopass",
            butterworth(
                Band::Bandstop {
                    low_hz: 45.0,
                    high_hz: 55.0,
                },
                4,
            ),
            odd(9),
            Direction::ForwardBackward,
            1e-9,
        ),
    ];
    let mut report = Vec::new();
    for (name, sections, pad, direction, tolerance) in runs {
        let (b, a) = transfer_function(&sections);
        let coefficients = relative(&b, &numbers(&cases, &format!("{name}_b")))
            .max(relative(&a, &numbers(&cases, &format!("{name}_a"))));
        let got = filter(&samples, sections, Padding::Odd, pad, steady, direction);
        let error = relative(&got, &numbers(&cases, name));
        report.push((name, coefficients, error));
        assert!(
            coefficients < 1e-13,
            "{name}: the transfer function differs by {coefficients:e}"
        );
        assert!(error < tolerance, "{name}: {error:e} >= {tolerance:e}");
    }
    println!("IIR_DIRECTION_ERRORS {report:?}");
}

/// Gustafsson's method against SciPy's `filtfilt(method="gust")`, with the whole signal
/// and with `irlen=200`. The tolerances allow for the rounding of SciPy's transfer
/// function.
#[test]
fn gustafsson_matches_reference() {
    let (cases, samples) = reference();
    let designs = [
        ("highpass_5", Band::Highpass { cutoff_hz: 5.0 }, 8e-9),
        (
            "bandpass_5_40",
            Band::Bandpass {
                low_hz: 5.0,
                high_hz: 40.0,
            },
            1.8e-4,
        ),
    ];
    let mut report = Vec::new();
    for (name, band, tolerance) in designs {
        let sections = butterworth(band, 4);
        let (b, a) = transfer_function(&sections);
        let coefficients = relative(&b, &numbers(&cases, &format!("gust_{name}_b")))
            .max(relative(&a, &numbers(&cases, &format!("gust_{name}_a"))));
        assert!(
            coefficients < 1e-13,
            "{name}: the transfer function differs by {coefficients:e}"
        );
        for (suffix, impulse_samples) in [("all", None), ("200", Some(200))] {
            let case = format!("gust_{name}_{suffix}");
            let got = filter(
                &samples,
                sections.clone(),
                Padding::Odd,
                0,
                InitialConditions::Gustafsson { impulse_samples },
                Direction::ForwardBackward,
            );
            let error = relative(&got, &numbers(&cases, &case));
            report.push((case.clone(), error));
            assert!(error < tolerance, "{case}: {error:e} >= {tolerance:e}");
        }
    }
    println!("GUSTAFSSON_ERRORS {report:?}");
}

/// Returns the name, the section difference and the output difference of the four cases
/// of `design`, which is `ellip` or `bessel`.
///
/// The reference holds SciPy's sections and its `sosfiltfilt` output with odd padding.
fn section_and_output_errors(design: &str) -> Vec<(String, f64, f64)> {
    let (_, samples) = reference();
    let designs = test_data::json::<Value>("eeg_filters/reference.json")["scipy_sos"]
        .as_object()
        .expect("the reference has SciPy sections")
        .clone();
    let mut report = Vec::new();
    for (name, case) in designs
        .iter()
        .filter(|(_, case)| case["design"].as_str() == Some(design))
    {
        let order = case["order"].as_u64().expect("order");
        let cutoff: Vec<f64> = case["cutoff"]
            .as_array()
            .expect("cutoff")
            .iter()
            .map(|value| value.as_f64().expect("a number"))
            .collect();
        let parameters = &case["parameters"];
        let family = match case["design"].as_str().expect("design") {
            "ellip" => Family::Elliptic {
                ripple_db: parameters["rp"].as_f64().expect("rp"),
                stop_db: parameters["rs"].as_f64().expect("rs"),
            },
            "bessel" => Family::Bessel {
                norm: match parameters["norm"].as_str().expect("norm") {
                    "mag" => BesselNorm::Magnitude,
                    "delay" => BesselNorm::Delay,
                    "phase" => BesselNorm::Phase,
                    other => panic!("{name}: no Bessel norm {other}"),
                },
            },
            other => panic!("{name}: no design {other}"),
        };
        let band = match (case["btype"].as_str().expect("btype"), cutoff.as_slice()) {
            ("lowpass", &[cutoff_hz]) => Band::Lowpass { cutoff_hz },
            ("highpass", &[cutoff_hz]) => Band::Highpass { cutoff_hz },
            ("bandpass", &[low_hz, high_hz]) => Band::Bandpass { low_hz, high_hz },
            ("bandstop", &[low_hz, high_hz]) => Band::Bandstop { low_hz, high_hz },
            other => panic!("{name}: no band {other:?}"),
        };
        let sections = IirDesign {
            family,
            band,
            order: usize::try_from(order).expect("an order that fits"),
        }
        .sections(RATE)
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        let want: Vec<f64> = case["sos"]
            .as_array()
            .expect("sections")
            .iter()
            .flat_map(|row| row.as_array().expect("a section").clone())
            .map(|value| value.as_f64().expect("a number"))
            .collect();
        let got: Vec<f64> = sections.iter().flatten().copied().collect();
        let coefficients = relative(&got, &want);
        let pad = usize::try_from(case["padlen"].as_u64().expect("padlen")).expect("padlen fits");
        let filtered = filter(
            &samples,
            sections,
            Padding::Odd,
            pad,
            InitialConditions::SteadyState,
            Direction::ForwardBackward,
        );
        let expected: Vec<f64> = case["filtered"]
            .as_array()
            .expect("filtered")
            .iter()
            .map(|value| value.as_f64().expect("a number"))
            .collect();
        let error = relative(&filtered, &expected);
        report.push((name.clone(), coefficients, error));
    }
    assert_eq!(report.len(), 4, "four SciPy {design} designs");
    println!("SECTION_ERRORS_{design} {report:?}");
    report
}

fn assert_errors_within_bounds(report: Vec<(String, f64, f64)>) {
    for (name, coefficients, error) in report {
        assert!(
            coefficients < 1e-13,
            "{name}: the sections differ by {coefficients:e}"
        );
        assert!(error < 1e-11, "{name}: the output differs by {error:e}");
    }
}

/// Elliptic designs against SciPy's `ellip`.
#[test]
fn elliptic_matches_reference() {
    assert_errors_within_bounds(section_and_output_errors("ellip"));
}

/// Bessel designs against SciPy's `bessel` with `norm="mag"` and `norm="delay"`.
#[test]
fn bessel_matches_reference() {
    assert_errors_within_bounds(section_and_output_errors("bessel"));
}

/// The order-10 1-2 Hz band-pass is unstable as a transfer function and
/// stable as a cascade of sections.
#[test]
fn the_order_ten_band_pass_is_stable_as_sections_but_not_as_a_transfer_function() {
    let sections = butterworth(
        Band::Bandpass {
            low_hz: 1.0,
            high_hz: 2.0,
        },
        10,
    );
    let mut largest_section_pole = 0.0_f64;
    for section in &sections {
        // Roots of z^2 + a1 z + a2.
        let (a1, a2) = (section[4], section[5]);
        let discriminant = a1 * a1 - 4.0 * a2;
        let modulus = if discriminant < 0.0 {
            a2.sqrt()
        } else {
            let root = discriminant.sqrt();
            ((-a1 + root) / 2.0).abs().max(((-a1 - root) / 2.0).abs())
        };
        largest_section_pole = largest_section_pole.max(modulus);
    }
    let (_, a) = transfer_function(&sections);
    let degree = a.len() - 1;
    // Companion matrix of the monic denominator.
    let companion = faer::Mat::from_fn(degree, degree, |row, column| {
        if row == 0 {
            -a[column + 1] / a[0]
        } else if row == column + 1 {
            1.0
        } else {
            0.0
        }
    });
    let largest_root = companion
        .eigenvalues()
        .expect("the companion eigenvalues")
        .iter()
        .fold(0.0_f64, |most, root| most.max(root.re.hypot(root.im)));
    // The same coefficients as a direct-form recurrence: the impulse response grows.
    let mut output = vec![0.0; 5000];
    for index in 0..output.len() {
        let mut value = if index == 0 { 1.0 } else { 0.0 };
        for (lag, coefficient) in a.iter().enumerate().skip(1) {
            if lag <= index {
                value -= coefficient * output[index - lag];
            }
        }
        output[index] = value;
    }
    let diverged = output
        .iter()
        .position(|value| !value.is_finite() || value.abs() > 1e10);
    println!(
        "ORDER_TEN_BAND_PASS largest_section_pole={largest_section_pole} \
         largest_transfer_function_root={largest_root} recurrence_passes_1e10_at={diverged:?}"
    );
    assert!(largest_section_pole < 1.0, "a section pole is unstable");
    assert!(
        largest_root > 1.0,
        "the transfer-function denominator has every root inside the unit circle"
    );
    assert!(
        diverged.is_some(),
        "the transfer-function recurrence did not grow"
    );
}
