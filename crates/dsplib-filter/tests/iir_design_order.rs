// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests the public API for selecting the order of an infinite impulse response (IIR) filter.

use dsplib_filter::primitives::design::order::{
    FamilyKind, SelectOptions, Specification, butterworth, estimate_order, iirdesign, select,
    select_with,
};

const RATE: f64 = 1000.0;

/// The four families whose order sets the width of the transition. The order of a
/// Bessel filter sets the flatness of its delay.
const SHARP: [FamilyKind; 4] = [
    FamilyKind::Butterworth,
    FamilyKind::ChebyshevI,
    FamilyKind::ChebyshevII,
    FamilyKind::Elliptic,
];

fn lowpass_spec() -> Specification {
    Specification {
        pass_hz: (40.0, None),
        stop_hz: (80.0, None),
        pass_ripple_db: 1.0,
        stop_attenuation_db: 60.0,
    }
}

#[test]
fn the_families_rank_by_the_order_they_need() {
    let spec = lowpass_spec();
    let order = |kind| select(kind, &spec, RATE).unwrap().order;
    let butter = order(FamilyKind::Butterworth);
    let cheby1 = order(FamilyKind::ChebyshevI);
    let cheby2 = order(FamilyKind::ChebyshevII);
    let ellip = order(FamilyKind::Elliptic);
    assert!(ellip <= cheby1, "elliptic {ellip} vs Chebyshev I {cheby1}");
    assert!(ellip <= cheby2, "elliptic {ellip} vs Chebyshev II {cheby2}");
    assert!(
        cheby1 <= butter,
        "Chebyshev I {cheby1} vs Butterworth {butter}"
    );
    assert!(
        cheby2 <= butter,
        "Chebyshev II {cheby2} vs Butterworth {butter}"
    );
}

#[test]
fn a_tighter_requirement_never_returns_a_lower_order() {
    for kind in SHARP {
        let mut previous = 0;
        for attenuation in [20.0, 40.0, 60.0, 80.0] {
            let spec = Specification {
                stop_attenuation_db: attenuation,
                ..lowpass_spec()
            };
            let order = select(kind, &spec, RATE).unwrap().order;
            assert!(
                order >= previous,
                "{kind:?}: {attenuation} dB needed order {order}, below the {previous} before it"
            );
            previous = order;
        }
    }
}

#[test]
fn malformed_specifications_are_rejected() {
    let base = lowpass_spec();
    let cases = [
        Specification {
            stop_attenuation_db: 0.5,
            ..base
        },
        Specification {
            pass_ripple_db: -1.0,
            ..base
        },
        Specification {
            stop_hz: (40.0, None),
            ..base
        },
        Specification {
            pass_hz: (40.0, Some(80.0)),
            ..base
        },
        Specification {
            pass_hz: (600.0, None),
            ..base
        },
    ];
    for spec in cases {
        for kind in SHARP {
            assert!(
                select(kind, &spec, RATE).is_err(),
                "{kind:?} returned an order for {spec:?}"
            );
        }
    }
    for kind in SHARP {
        assert!(
            select(kind, &base, 0.0).is_err(),
            "{kind:?} returned an order at a sampling rate of zero"
        );
    }
}

#[test]
fn closed_form_orders_match_reference() {
    // `tests/data/iir_order_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_iir_order.py`: SciPy's `buttord`,
    // `cheb1ord`, `cheb2ord` and `ellipord`.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/iir_order_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let rate = reference["rate"].as_f64().unwrap();
    let cases = reference["cases"].as_array().unwrap();
    for case in cases {
        let kind = match case["family"].as_str().unwrap() {
            "butterworth" => FamilyKind::Butterworth,
            "chebyshev_i" => FamilyKind::ChebyshevI,
            "chebyshev_ii" => FamilyKind::ChebyshevII,
            _ => FamilyKind::Elliptic,
        };
        let edges = |key: &str| -> (f64, Option<f64>) {
            let values: Vec<f64> = serde_json::from_value(case[key].clone()).unwrap();
            (values[0], values.get(1).copied())
        };
        let spec = Specification {
            pass_hz: edges("pass_hz"),
            stop_hz: edges("stop_hz"),
            pass_ripple_db: case["pass_ripple_db"].as_f64().unwrap(),
            stop_attenuation_db: case["stop_attenuation_db"].as_f64().unwrap(),
        };
        let estimate = estimate_order(kind, &spec, rate).unwrap();
        assert_eq!(
            estimate.order as u64,
            case["order"].as_u64().unwrap(),
            "{spec:?}"
        );
        let want: Vec<f64> = serde_json::from_value(case["natural_hz"].clone()).unwrap();
        let got: Vec<f64> = [Some(estimate.cutoff_hz.0), estimate.cutoff_hz.1]
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(got.len(), want.len(), "{spec:?}");
        for (got, want) in got.iter().zip(&want) {
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "{kind:?} {spec:?}: {got} against {want}"
            );
        }
    }
    assert_eq!(cases.len(), 108);
    assert!(estimate_order(FamilyKind::Bessel, &lowpass_spec(), RATE).is_err());
}

#[test]
fn the_search_goes_past_twenty_four_when_the_specification_needs_it() {
    // A Butterworth with a 15 Hz transition at 100 Hz and 30 dB needs
    // order 28. The closed-form estimate raises the search limit above 24.
    let spec = Specification {
        pass_hz: (100.0, None),
        stop_hz: (115.0, None),
        pass_ripple_db: 1.0,
        stop_attenuation_db: 30.0,
    };
    let estimate = estimate_order(FamilyKind::Butterworth, &spec, RATE).unwrap();
    assert!(estimate.order > 24, "{estimate:?}");
    let selection = select(FamilyKind::Butterworth, &spec, RATE).unwrap();
    assert!(
        selection.order > 24 && selection.order <= estimate.order,
        "{}",
        selection.order
    );
}

#[test]
fn iirdesign_matches_reference() {
    // `tests/data/iirdesign_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_iirdesign.py`: the magnitude of SciPy's
    // `iirdesign` sections, which does not depend on how they are paired.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/iirdesign_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let rate = reference["rate"].as_f64().unwrap();
    let frequencies: Vec<f64> =
        serde_json::from_value(reference["frequencies_hz"].clone()).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    let mut largest = 0.0_f64;
    for case in cases {
        let kind = match case["family"].as_str().unwrap() {
            "butterworth" => FamilyKind::Butterworth,
            "chebyshev_i" => FamilyKind::ChebyshevI,
            "chebyshev_ii" => FamilyKind::ChebyshevII,
            _ => FamilyKind::Elliptic,
        };
        let edges = |key: &str| -> (f64, Option<f64>) {
            let values: Vec<f64> = serde_json::from_value(case[key].clone()).unwrap();
            (values[0], values.get(1).copied())
        };
        let spec = Specification {
            pass_hz: edges("pass_hz"),
            stop_hz: edges("stop_hz"),
            pass_ripple_db: case["pass_ripple_db"].as_f64().unwrap(),
            stop_attenuation_db: case["stop_attenuation_db"].as_f64().unwrap(),
        };
        let sections = iirdesign(kind, &spec, rate)
            .unwrap()
            .sections(rate)
            .unwrap();
        assert_eq!(
            sections.len() as u64,
            case["sections"].as_u64().unwrap(),
            "{kind:?} {spec:?}"
        );
        let got = dsplib_filter::primitives::design::response::magnitude_response(
            &sections,
            &frequencies,
            rate,
        )
        .unwrap();
        let want: Vec<f64> = serde_json::from_value(case["magnitude"].clone()).unwrap();
        let worst = got
            .iter()
            .zip(&want)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst <= 1e-9,
            "{kind:?} {spec:?}: magnitude off by {worst:e}"
        );
        largest = largest.max(worst);
    }
    println!("MEASURED filter_iir_design_order::iirdesign_magnitude {largest:e}");
    assert_eq!(cases.len(), 20);
}

#[test]
fn tf2sos_matches_reference() {
    // `tests/data/tf2sos_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_tf2sos.py`: SciPy's sections' magnitude and
    // the coefficients' group delay, which do not depend on how roots are paired.
    use dsplib_filter::primitives::design::representation::tf2sos;
    use dsplib_filter::primitives::design::response::{group_delay_samples, magnitude_response};
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/tf2sos_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let rate = reference["rate"].as_f64().unwrap();
    let frequencies: Vec<f64> =
        serde_json::from_value(reference["frequencies_hz"].clone()).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    let mut largest = 0.0_f64;
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let list = |key: &str| -> Vec<f64> { serde_json::from_value(case[key].clone()).unwrap() };
        let sections = tf2sos(&list("numerator"), &list("denominator")).unwrap();
        assert_eq!(
            sections.len() as u64,
            case["sections"].as_u64().unwrap(),
            "{name}"
        );
        let magnitude = magnitude_response(&sections, &frequencies, rate).unwrap();
        let delay = group_delay_samples(&sections, &frequencies, rate).unwrap();
        // Repeated roots move in every root solver, so the bound is four times the
        // delay error of SciPy's sections. Where SciPy drops a leading zero of `b`,
        // that error is the lost delay, and the bound is 1e-7.
        let scipy_error = case["scipy_sections_delay_error"].as_f64().unwrap();
        let delay_tolerance = if case["scipy_drops_a_delay"].as_bool().unwrap() {
            1e-7
        } else {
            (4.0 * scipy_error).max(1e-7)
        };
        for (index, (got, want, tolerance)) in [
            (magnitude, list("magnitude"), 1e-9),
            (delay, list("group_delay_samples"), delay_tolerance),
        ]
        .into_iter()
        .enumerate()
        {
            let worst = got
                .iter()
                .zip(&want)
                .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            assert!(worst <= tolerance, "{name}: off by {worst:e}");
            // The first entry is the magnitude.
            if index == 0 {
                largest = largest.max(worst);
            }
        }
    }
    println!("MEASURED filter_iir_design_order::tf2sos_magnitude {largest:e}");
    assert_eq!(cases.len(), 8);
    // As in SciPy, an unstable filter is accepted, and a zero `a[0]` or an
    // all-zero numerator is rejected.
    assert!(tf2sos(&[1.0], &[1.0, -1.5]).is_ok());
    assert!(tf2sos(&[1.0], &[0.0, 1.0]).is_err());
    assert!(tf2sos(&[0.0, 0.0], &[1.0, 0.5]).is_err());
    assert!(tf2sos(&[], &[1.0]).is_err());
}

#[test]
fn butterworth_orders_match_reference_in_both_directions() {
    // scipy.signal.buttord(wp, ws, 1, attenuation, fs=1000) in SciPy 1.17.1.
    for (pass, stop) in [(100.0, 115.0), (115.0, 100.0)] {
        let spec = Specification {
            pass_hz: (pass, None),
            stop_hz: (stop, None),
            pass_ripple_db: 1.0,
            stop_attenuation_db: 30.0,
        };
        assert_eq!(butterworth(&spec, RATE).unwrap().order, 28);
    }
    for (pass, stop) in [(40.0, 40.5), (40.5, 40.0)] {
        let spec = Specification {
            pass_hz: (pass, None),
            stop_hz: (stop, None),
            pass_ripple_db: 1.0,
            stop_attenuation_db: 120.0,
        };
        let estimate = estimate_order(FamilyKind::Butterworth, &spec, RATE).unwrap();
        assert_eq!(estimate.order, 1155);
        let error = butterworth(&spec, RATE).unwrap_err();
        assert!(error.to_string().contains("bilinear gain product"));
    }
}

#[test]
fn order_search_rejects_zero_bisections_and_nonfinite_estimates() {
    let options = SelectOptions {
        bisections: 0,
        ..SelectOptions::default()
    };
    let mut spec = lowpass_spec();
    assert!(select_with(FamilyKind::Butterworth, &spec, RATE, &options).is_err());
    spec.stop_attenuation_db = f64::MAX;
    assert!(estimate_order(FamilyKind::Butterworth, &spec, RATE).is_err());
}

#[test]
fn the_order_search_limits_are_settings() {
    let spec = Specification {
        pass_hz: (40.0, None),
        stop_hz: (80.0, None),
        pass_ripple_db: 1.0,
        stop_attenuation_db: 60.0,
    };
    for kind in [
        FamilyKind::Butterworth,
        FamilyKind::ChebyshevI,
        FamilyKind::ChebyshevII,
        FamilyKind::Elliptic,
    ] {
        let default = select(kind, &spec, 1000.0).unwrap();
        assert_eq!(
            default,
            select_with(kind, &spec, 1000.0, &SelectOptions::default()).unwrap(),
            "{kind:?}"
        );
        // A coarser sweep still meets the specification at the same order.
        let coarse = SelectOptions {
            sweep_steps: 24,
            refine_steps: 12,
            ..SelectOptions::default()
        };
        let other = select_with(kind, &spec, 1000.0, &coarse).unwrap();
        assert_eq!(other.order, default.order, "{kind:?}");
        assert!(other.achieved_pass_db >= -1.0 && other.achieved_stop_db <= -60.0);
    }
    // Bessel has no closed-form order, so the ceiling alone bounds it.
    let gentle = Specification {
        stop_hz: (300.0, None),
        stop_attenuation_db: 40.0,
        ..spec
    };
    let found = select(FamilyKind::Bessel, &gentle, 1000.0).unwrap();
    println!("bessel order {}", found.order);
    let capped = SelectOptions {
        order_ceiling: found.order - 1,
        ..SelectOptions::default()
    };
    assert!(found.order > 1);
    assert!(select_with(FamilyKind::Bessel, &gentle, 1000.0, &capped).is_err());
    let zero = SelectOptions {
        sweep_steps: 0,
        ..SelectOptions::default()
    };
    assert!(select_with(FamilyKind::Butterworth, &spec, 1000.0, &zero).is_err());
}
