// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Fourier resampling sets the output length of a periodic signal or changes the sampling rate of
//! a padded segment. Both methods use the fast Fourier transform (FFT).

pub(crate) mod periodic;
pub(crate) mod segment;

pub use periodic::{
    FourierDomain, SpectrumWindow, fourier_resample, fourier_resample_complex,
    fourier_resample_times,
};
pub use segment::{FftOptions, FftWindow};
