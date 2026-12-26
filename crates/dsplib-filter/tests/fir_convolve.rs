// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests direct and fast Fourier transform (FFT) convolution through the public API.

use dsplib_filter::{DEFAULT_FIR_TAP_LIMIT, DspError, convolve, convolve_direct, convolve_fft};

/// A deterministic signal whose samples differ, so a wrong alignment gives a large error.
fn signal(length: usize) -> Vec<f64> {
    (0..length)
        .map(|index| {
            let time = index as f64;
            (time * 0.031).sin() * 20.0 + (time * 0.71).cos() * 3.0 + (time % 17.0) * 0.1
        })
        .collect()
}

fn taps(count: usize) -> Vec<f64> {
    dsplib_filter::FirDesign {
        taps: count,
        band: dsplib_filter::FirBand::Bandpass {
            low_hz: 4.0,
            high_hz: 40.0,
        },
        window: dsplib_filter::Window::Hamming,
        sample_rate_hz: 250.0,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    }
    .coefficients()
    .unwrap()
}

fn worst(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len(), "lengths differ");
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0_f64, f64::max)
}

#[test]
fn a_unit_impulse_reproduces_the_filter() {
    // Filtering a unit impulse returns the taps, by the definition of an impulse response.
    let filter = taps(101);
    let mut impulse = vec![0.0; 500];
    impulse[0] = 1.0;
    for method in [convolve_direct, convolve_fft] {
        let out = method(&impulse, &filter).unwrap();
        assert_eq!(out.len(), 500 + filter.len() - 1);
        assert!(worst(&out[..filter.len()], &filter) < 1e-12);
        assert!(out[filter.len()..].iter().all(|value| value.abs() < 1e-12));
    }
}

#[test]
fn a_delayed_impulse_delays_the_output_equally() {
    let filter = taps(65);
    let mut impulse = vec![0.0; 400];
    impulse[137] = 2.0;
    for method in [convolve_direct, convolve_fft] {
        let out = method(&impulse, &filter).unwrap();
        let scaled: Vec<f64> = filter.iter().map(|value| value * 2.0).collect();
        assert!(worst(&out[137..137 + filter.len()], &scaled) < 1e-12);
        assert!(out[..137].iter().all(|value| value.abs() < 1e-12));
    }
}

#[test]
fn the_fft_path_agrees_with_direct_convolution() {
    // The two paths must agree to rounding at every filter and signal length.
    for tap_count in [3_usize, 8, 64, 65, 101, 256, 257, 1001] {
        let filter = taps(tap_count | 1);
        for length in [1_usize, 2, 100, 999, 1024, 5000] {
            let input = signal(length);
            let direct = convolve_direct(&input, &filter).unwrap();
            let transformed = convolve_fft(&input, &filter).unwrap();
            let scale = direct.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            let error = worst(&direct, &transformed);
            assert!(
                error <= 1e-9 * scale.max(1.0),
                "{tap_count} taps over {length} samples: {error} against a scale of {scale}"
            );
        }
    }
}

#[test]
fn convolution_is_commutative_in_its_two_arguments() {
    // Exchanging the arguments changes the transform length. The result must stay the same.
    let input = signal(300);
    let filter = taps(129);
    let forward = convolve(&input, &filter).unwrap();
    let reversed = convolve(&filter, &input).unwrap();
    let scale = forward.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(worst(&forward, &reversed) <= 1e-9 * scale.max(1.0));
}

#[test]
fn a_signal_shorter_than_one_block_matches_direct_convolution() {
    let filter = taps(513);
    let input = signal(7);
    let direct = convolve_direct(&input, &filter).unwrap();
    let transformed = convolve_fft(&input, &filter).unwrap();
    assert_eq!(transformed.len(), 7 + filter.len() - 1);
    let scale = direct.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(worst(&direct, &transformed) <= 1e-9 * scale.max(1.0));
}

#[test]
fn a_signal_spanning_many_blocks_matches_direct_convolution() {
    // A fault in overlap-add gives an error at every block join. A long signal with a
    // short filter has many joins.
    let filter = taps(65);
    let input = signal(20_000);
    let direct = convolve_direct(&input, &filter).unwrap();
    let transformed = convolve_fft(&input, &filter).unwrap();
    let scale = direct.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    assert!(worst(&direct, &transformed) <= 1e-9 * scale.max(1.0));
}

#[test]
fn automatic_convolution_matches_direct_convolution() {
    // At 2000 samples the switch sits at 29 taps.
    for tap_count in [7_usize, 27, 29, 31, 200] {
        let filter = taps(tap_count | 1);
        let input = signal(2000);
        let chosen = convolve(&input, &filter).unwrap();
        let direct = convolve_direct(&input, &filter).unwrap();
        let scale = direct.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(
            worst(&chosen, &direct) <= 1e-9 * scale.max(1.0),
            "{tap_count} taps"
        );
    }
}

#[test]
fn empty_and_non_finite_inputs_are_rejected() {
    let filter = taps(65);
    for method in [convolve_direct, convolve_fft] {
        assert!(method(&[], &filter).is_err());
        assert!(method(&signal(10), &[]).is_err());
        assert!(matches!(
            method(&[1.0, f64::NAN, 3.0], &filter),
            Err(DspError::NonFinite(_))
        ));
        assert!(method(&signal(10), &[1.0, f64::INFINITY]).is_err());
    }
}
