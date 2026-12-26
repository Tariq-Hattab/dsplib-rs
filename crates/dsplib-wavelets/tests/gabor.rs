// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `Gabor` against `cmor` of PyWavelets 1.8.0.

use dsplib_wavelets::{CwtWavelet, DspError, Gabor, TimeFrequencyLimits};
use num_complex::Complex;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    responses: Vec<Response>,
}

#[derive(Deserialize)]
struct Response {
    omega0: f64,
    omegas: Vec<f64>,
    response: Vec<f64>,
}

const LIMITS: TimeFrequencyLimits = TimeFrequencyLimits {
    max_samples: 1024,
    max_channels: 4,
    max_frequencies: 16,
    max_times: 1024,
    max_fft_samples: 4096,
    max_wavelet_order: 16,
    max_output_bytes: 1 << 24,
    max_buffer_bytes: 1 << 24,
};

fn reference() -> Reference {
    serde_json::from_str(include_str!("data/gabor_reference_pywt.json"))
        .expect("read the reference")
}

fn response(wavelet: Gabor, omegas: &[f64]) -> Result<Vec<Complex<f64>>, DspError> {
    let mut values = vec![Complex::default(); omegas.len()];
    wavelet.fill_analysis_response(omegas, &mut values)?;
    Ok(values)
}

#[test]
fn the_response_matches_pywavelets() {
    for case in reference().responses {
        let wavelet = Gabor {
            omega0: case.omega0,
        };
        let got = response(wavelet, &case.omegas).expect("valid frequencies");
        for ((value, want), omega) in got.iter().zip(&case.response).zip(&case.omegas) {
            assert_eq!(value.im, 0.0);
            if *omega == 0.0 {
                // The uncorrected wavelet has a mean, which the type leaves out.
                let mean = (-case.omega0 * case.omega0 / 2.0).exp();
                assert!((want - mean).abs() < 1e-13);
                assert_eq!(value.re, 0.0);
            } else {
                assert!((value.re - want).abs() < 1e-13, "{omega}: {value} {want}");
            }
        }
    }
}

#[test]
fn invalid_parameters_are_errors() {
    for omega0 in [0.0, -5.0, f64::NAN, f64::INFINITY] {
        let wavelet = Gabor { omega0 };
        assert!(wavelet.validate(&LIMITS).is_err(), "{omega0}");
        assert!(wavelet.peak_angular_frequency().is_err());
        assert!(response(wavelet, &[1.0]).is_err());
    }
    let wavelet = Gabor { omega0: 5.0 };
    assert!(wavelet.validate(&LIMITS).is_ok());
    assert!(response(wavelet, &[f64::NAN]).is_err());
    assert!(
        wavelet
            .fill_analysis_response(&[1.0, 2.0], &mut [Complex::default()])
            .is_err()
    );
}
