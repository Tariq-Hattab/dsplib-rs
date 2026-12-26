// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thomson's multitaper method averages estimates from orthogonal Slepian tapers.
//! [`multitaper_with`] uses one [`crate::Dpss`] for all channels. The time-bandwidth
//! product `NW` sets the resolution and the default count of `int(2 NW)` tapers.

pub(crate) mod harmonic_f;
mod jackknife;
pub(crate) mod spectrum;
mod thomson_f_test;
mod thomson_sinusoid_fit;

pub use harmonic_f::{
    even_taper_energy, harmonic_amplitude, harmonic_f, harmonic_f_threshold, tapered_transform,
};
pub use jackknife::{AdaptiveTaperWeights, adaptive_taper_weights, jackknife_log_variance};
pub use spectrum::{
    MultitaperNormalization, MultitaperOptions, MultitaperPlan, TaperedSpectra, multitaper,
    multitaper_with,
};
pub use thomson_f_test::{
    DetectedSinusoid, ThomsonFTest, ThomsonFTestFreedom, ThomsonFTestOptions, ThomsonFTestTapers,
    thomson_f_test,
};
pub use thomson_sinusoid_fit::{SinusoidFit, thomson_sinusoid_fit};
