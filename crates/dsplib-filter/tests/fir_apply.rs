// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests the public API for applying finite impulse response (FIR) filters and converting their
//! phase.

use dsplib_filter::{
    DEFAULT_FIR_TAP_LIMIT, FirBand, FirDesign, MinimumPhaseMethod, PhaseMode, Window, apply_fir,
    fir_delay_samples, fir_magnitude_db, minimum_phase, minimum_phase_with,
};

const RATE: f64 = 1000.0;

fn lowpass(taps: usize, cutoff: f64) -> Vec<f64> {
    FirDesign {
        taps,
        band: FirBand::Lowpass { cutoff_hz: cutoff },
        window: Window::Hamming,
        sample_rate_hz: RATE,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    }
    .coefficients()
    .unwrap()
}

fn tone(frequency: f64, length: usize) -> Vec<f64> {
    (0..length)
        .map(|index| (2.0 * std::f64::consts::PI * frequency * index as f64 / RATE).sin())
        .collect()
}

/// The samples that the ends do not affect, for a filter of `taps` coefficients.
fn interior(values: &[f64], taps: usize) -> &[f64] {
    &values[taps..values.len() - taps]
}

#[test]
fn zero_phase_preserves_a_passband_tone() {
    // A tone well inside the passband is neither shifted nor scaled.
    let taps = lowpass(101, 100.0);
    let signal = tone(20.0, 2048);
    let filtered = apply_fir(&signal, &taps, PhaseMode::Zero).unwrap();
    assert_eq!(filtered.len(), signal.len());
    let worst = interior(&signal, 101)
        .iter()
        .zip(interior(&filtered, 101))
        .map(|(input, output)| (input - output).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0_f64, f64::max);
    assert!(worst < 0.01, "the tone moved by {worst}");
}

#[test]
fn forward_delays_by_exactly_the_group_delay() {
    // One causal pass gives the tone shifted by a known whole number of samples.
    let taps = lowpass(101, 100.0);
    let signal = tone(20.0, 2048);
    let filtered = apply_fir(&signal, &taps, PhaseMode::Forward).unwrap();
    let delay = fir_delay_samples(&taps, PhaseMode::Forward).unwrap() as usize;
    assert_eq!(delay, 50);
    // Start past the filter's length. Before that, the zeros ahead of the signal still
    // affect the output.
    let worst = (taps.len()..1500)
        .map(|index| (signal[index] - filtered[index + delay]).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0_f64, f64::max);
    assert!(worst < 0.01, "the delayed tone differed by {worst}");
    assert_eq!(fir_delay_samples(&taps, PhaseMode::Zero), Some(0.0));
    assert_eq!(fir_delay_samples(&taps, PhaseMode::ZeroDouble), Some(0.0));
    assert_eq!(fir_delay_samples(&taps, PhaseMode::Minimum), None);
}

#[test]
fn zero_double_applies_the_response_twice() {
    // The response is applied twice, so 60 dB of rejection becomes 120 dB.
    let taps = lowpass(101, 100.0);
    let single = fir_magnitude_db(&taps, &[300.0], RATE).unwrap()[0];

    let signal = tone(300.0, 4096);
    let once = apply_fir(&signal, &taps, PhaseMode::Zero).unwrap();
    let twice = apply_fir(&signal, &taps, PhaseMode::ZeroDouble).unwrap();
    let amplitude = |values: &[f64]| {
        interior(values, 200)
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.abs()))
    };
    let once_db = 20.0 * amplitude(&once).log10();
    let twice_db = 20.0 * amplitude(&twice).log10();
    println!("PHASE_DOUBLE design={single:.1}dB once={once_db:.1}dB twice={twice_db:.1}dB");
    assert!(
        (twice_db - 2.0 * once_db).abs() < 1.0,
        "{twice_db} is not twice {once_db}"
    );
}

#[test]
fn zero_double_is_exactly_zero_phase_on_a_symmetric_signal() {
    // Forward-backward filtering is symmetric in time, so a symmetric signal must give a
    // symmetric result. A remaining phase shift would break the symmetry.
    let taps = lowpass(51, 150.0);
    let length = 1024;
    let signal: Vec<f64> = (0..length)
        .map(|index| {
            let centered = index as f64 - (length as f64 - 1.0) / 2.0;
            (-centered * centered / 8000.0).exp()
        })
        .collect();
    let filtered = apply_fir(&signal, &taps, PhaseMode::ZeroDouble).unwrap();
    let worst = filtered
        .iter()
        .zip(filtered.iter().rev())
        .map(|(front, back)| (front - back).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0_f64, f64::max);
    assert!(worst < 1e-12, "the result was asymmetric by {worst}");
}

#[test]
fn minimum_phase_keeps_the_magnitude_and_moves_the_energy_forward() {
    // A minimum-phase conversion keeps the magnitude response and moves the energy
    // earlier.
    let taps = lowpass(101, 100.0);
    let causal = minimum_phase(&taps).unwrap();
    assert_eq!(causal.len(), taps.len());

    let probes: Vec<f64> = (0..50).map(|index| index as f64 * 10.0).collect();
    let original = fir_magnitude_db(&taps, &probes, RATE).unwrap();
    let converted = fir_magnitude_db(&causal, &probes, RATE).unwrap();
    let worst = original
        .iter()
        .zip(&converted)
        .filter(|(value, _)| **value > -80.0)
        .map(|(left, right)| (left - right).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0_f64, f64::max);
    println!("MINIMUM_PHASE_MAGNITUDE worst={worst:.4}dB");
    assert!(worst < 0.5, "the response moved by {worst} dB");

    // At every tap, at least as much energy has arrived, as a fraction of each filter's
    // own total. The two totals agree only to the accuracy of the conversion.
    let fractions = |values: &[f64]| {
        let total: f64 = values.iter().map(|value| value * value).sum();
        let mut running = 0.0;
        values
            .iter()
            .map(|value| {
                running += value * value;
                running / total
            })
            .collect::<Vec<f64>>()
    };
    let before = fractions(&taps);
    let after = fractions(&causal);
    for (index, (linear, minimum)) in before.iter().zip(&after).enumerate() {
        assert!(
            *minimum >= linear - 1e-9,
            "at tap {index} the minimum-phase filter had delivered {minimum} \
                 against the linear-phase filter's {linear}"
        );
    }
    // The energy of a linear-phase filter is centered, so little of it has arrived a
    // fifth of the way through.
    println!(
        "MINIMUM_PHASE_ENERGY at tap 20: linear={:.5} minimum={:.5}",
        before[20], after[20]
    );
    assert!(after[20] > 10.0 * before[20]);
    assert!((after[after.len() - 1] - 1.0).abs() < 1e-12);
}

#[test]
fn minimum_phase_output_is_causal_where_zero_phase_is_not() {
    // The signal is a step halfway through. The zero-phase filter responds before the
    // step, and the minimum-phase filter does not.
    let taps = lowpass(101, 60.0);
    let length = 1024;
    let start = 512;
    let signal: Vec<f64> = (0..length)
        .map(|index| if index >= start { 1.0 } else { 0.0 })
        .collect();
    let zero = apply_fir(&signal, &taps, PhaseMode::Zero).unwrap();
    let minimum = apply_fir(&signal, &taps, PhaseMode::Minimum).unwrap();

    let early_zero = zero[start - 30..start]
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    let early_minimum = minimum[start - 30..start]
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    println!("PHASE_CAUSALITY zero={early_zero:.4} minimum={early_minimum:.2e}");
    assert!(early_zero > 0.05, "the zero-phase filter did not pre-ring");
    assert!(
        early_minimum < 1e-9,
        "the minimum-phase filter responded {early_minimum} before the step"
    );
}

#[test]
fn zero_phase_rejects_even_and_asymmetric_filters() {
    let even = lowpass(101, 100.0)[..100].to_vec();
    let signal = tone(20.0, 512);
    assert!(apply_fir(&signal, &even, PhaseMode::Zero).is_err());
    // A filter convolved with its reverse has an odd length and is symmetric, so the
    // zero-double mode accepts any filter. The causal modes also accept any filter.
    assert!(apply_fir(&signal, &even, PhaseMode::ZeroDouble).is_ok());
    assert!(apply_fir(&signal, &even, PhaseMode::Forward).is_ok());
    assert!(apply_fir(&signal, &even, PhaseMode::Minimum).is_ok());

    // An odd asymmetric filter has no single group delay, so a shift cannot remove its
    // phase.
    let mut asymmetric = lowpass(101, 100.0);
    asymmetric[3] += 0.5;
    assert!(apply_fir(&signal, &asymmetric, PhaseMode::Zero).is_err());
    assert!(apply_fir(&signal, &asymmetric, PhaseMode::Forward).is_ok());
}

#[test]
fn malformed_requests_are_rejected() {
    let taps = lowpass(101, 100.0);
    assert!(apply_fir(&[], &taps, PhaseMode::Zero).is_err());
    assert!(apply_fir(&tone(20.0, 512), &[], PhaseMode::Zero).is_err());
    assert!(apply_fir(&[f64::NAN; 512], &taps, PhaseMode::Zero).is_err());
    assert!(
        apply_fir(
            &tone(20.0, 512),
            &[f64::INFINITY, 1.0, 1.0],
            PhaseMode::Zero
        )
        .is_err()
    );
    assert!(minimum_phase(&[1.0]).is_err());
    assert!(minimum_phase(&[0.0, 0.0, 0.0]).is_err());
    assert!(minimum_phase(&[f64::NAN, 1.0, 1.0]).is_err());
    // SciPy also rejects two taps.
    assert!(minimum_phase(&[0.5, 0.5]).is_err());
    assert_eq!(fir_delay_samples(&[], PhaseMode::Zero), None);
}

#[test]
fn minimum_phase_matches_reference_for_every_method_and_length() {
    // `tests/data/minimum_phase_reference_scipy.json`, from
    // `crates/dsplib-filter/scripts/make_reference_minimum_phase.py`.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/minimum_phase_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let cases = reference["cases"].as_array().unwrap();
    let mut largest = 0.0_f64;
    for case in cases {
        let taps: Vec<f64> = serde_json::from_value(case["taps"].clone()).unwrap();
        let want: Vec<f64> = serde_json::from_value(case["minimum_phase"].clone()).unwrap();
        let method = match case["method"].as_str().unwrap() {
            "hilbert" => MinimumPhaseMethod::Hilbert,
            _ => MinimumPhaseMethod::Homomorphic,
        };
        let n_fft = case["n_fft"].as_u64().map(|value| value as usize);
        let half = case["half"].as_bool().unwrap();
        let got = minimum_phase_with(&taps, method, n_fft, half).unwrap();
        assert_eq!(got.len(), want.len(), "{case:?}");
        let worst = got
            .iter()
            .zip(&want)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        // The log of a near-zero magnitude amplifies rounding. The tolerance is ten times
        // the change of SciPy's taps under last-place changes of the input, or of its
        // spectrum for Hilbert.
        let tolerance = (10.0 * case["scipy_ulp_sensitivity"].as_f64().unwrap()).max(1e-12);
        assert!(
            worst <= tolerance,
            "{} {method:?} {n_fft:?} {half}: off by {worst:e}",
            case["name"]
        );
        if matches!(method, MinimumPhaseMethod::Homomorphic) {
            largest = largest.max(worst);
        }
    }
    println!("MEASURED filter_fir_apply::minimum_phase_homomorphic {largest:e}");
    assert_eq!(cases.len(), 28);
    let taps = [0.25, 0.5, 0.25];
    assert!(minimum_phase_with(&taps, MinimumPhaseMethod::Hilbert, None, false).is_err());
    assert!(minimum_phase_with(&taps, MinimumPhaseMethod::Homomorphic, Some(2), true).is_err());
}
