// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Independent component analysis (ICA) with Infomax, FastICA and Picard.
//! See `NOTICES/THIRD-PARTY-NOTICES.txt` for the EEGLAB and python-picard ports.

mod fastica;
mod fit;
mod infomax;
mod method;
mod orthogonalization;
mod picard;
mod result;
mod whitening;

pub use fit::{
    IcaOptions, IcaStart, PicardSourceDensity, WhiteningSign, ica, ica_decomposition,
    ica_decomposition_with_picard_density, ica_with_picard_density,
};
pub use method::{
    FastIcaApproach, FastIcaContrast, FastIcaSettings, FastIcaWhitening, IcaMethod,
    InfomaxConvention, InfomaxSettings, PicardDensity, PicardSettings, WhitenSolver,
};
pub use result::{IcaDecomposition, IcaFit};
