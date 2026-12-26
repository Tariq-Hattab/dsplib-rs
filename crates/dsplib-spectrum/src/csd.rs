// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Cross spectra: the density and coherence of two signals, and the density of
//! every channel pair averaged over epochs.

pub(crate) mod matrix;
pub(crate) mod pair;

pub use matrix::{
    CrossSpectralMatrix, CrossSpectralMatrixMorletOptions, CrossSpectralMatrixMultitaperOptions,
    CrossSpectralMatrixOptions, cross_spectral_matrix_fourier, cross_spectral_matrix_morlet,
    cross_spectral_matrix_multitaper, cross_spectral_matrix_multitaper_with,
};
pub use pair::{coherence, csd};
