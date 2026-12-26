// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The continuous wavelet transform with `Gabor`, against NumPy 1.26.4.

use dsplib_core::{DspError, Planar};
use dsplib_time_frequency::{CwtBoundary, CwtNormalization, CwtOptions, CwtPlan};
use dsplib_wavelets::{Gabor, TimeFrequencyLimits};
use num_complex::Complex;
use serde::Deserialize;
use std::sync::atomic::AtomicBool;

#[derive(Deserialize)]
struct Reference {
    rate: f64,
    omega0: f64,
    frequencies: Vec<f64>,
    signal: Vec<f64>,
    real: Vec<Vec<f64>>,
    imaginary: Vec<Vec<f64>>,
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

fn fixture(cancel: &AtomicBool) -> (Reference, CwtPlan) {
    let expected: Reference =
        serde_json::from_str(include_str!("data/gabor_cwt_reference_numpy.json"))
            .expect("read the reference");
    let options = CwtOptions {
        sample_rate_hz: expected.rate,
        frequencies_hz: expected.frequencies.clone(),
        normalization: CwtNormalization::PeakAmplitude,
        boundary: CwtBoundary::Periodic,
        fft_samples: expected.signal.len(),
        edge_energy_fraction: 0.01,
    };
    let wavelet = Gabor {
        omega0: expected.omega0,
    };
    let plan = CwtPlan::with_wavelet(
        expected.signal.len(),
        1,
        &options,
        &wavelet,
        &LIMITS,
        cancel,
    )
    .expect("a valid plan");
    (expected, plan)
}

#[test]
fn rejects_overflow_from_finite_samples() {
    let cancel = AtomicBool::new(false);
    let (mut expected, plan) = fixture(&cancel);
    expected.signal.fill(f64::MAX);
    let input = Planar::new(&expected.signal, 1).expect("one channel");
    assert!(matches!(
        plan.transform(input, &cancel),
        Err(DspError::NonFinite("CWT output"))
    ));
}

#[test]
fn coefficients_match_numpy() {
    let cancel = AtomicBool::new(false);
    let (expected, plan) = fixture(&cancel);
    let input = Planar::new(&expected.signal, 1).expect("one channel");
    let result = plan.transform(input, &cancel).expect("a transform");
    for (index, (real, imaginary)) in expected.real.iter().zip(&expected.imaginary).enumerate() {
        let row = result.row(0, index).expect("a row");
        assert_eq!(row.len(), real.len());
        for (value, (re, im)) in row.iter().zip(real.iter().zip(imaginary)) {
            let error = (value - Complex::new(*re, *im)).norm();
            assert!(error < 1e-13, "{index}: {error:e}");
        }
    }
}
