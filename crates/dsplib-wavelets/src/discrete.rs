// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Discrete wavelets with fixed filter coefficients.

mod biorthogonal;
mod coiflet;
mod daubechies;
mod dwt_wavelet;
mod meyer;
mod symlet;

pub use dwt_wavelet::DwtWavelet;
