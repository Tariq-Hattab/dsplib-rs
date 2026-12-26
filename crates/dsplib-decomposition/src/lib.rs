// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Source separation, dimension reduction and directional mixtures.
//!
//! Use [`pca()`] for channel rows and [`FittedPca`] for sample rows.
//! [`dss_from_trials`] finds repeatable signals and [`Nmf`] fits non-negative factors.
//!
#![doc = include_str!("../docs/pca.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

pub(crate) mod cca;
pub(crate) mod dss;
pub(crate) mod ica;
pub(crate) mod nmf;
pub(crate) mod pca;
pub(crate) mod products;
pub(crate) mod vmf;
mod zca;

pub use cca::{CcaSeparation, cca_separation, cca_separation_with_lag};
pub use dsplib_core::{DspError, Planar, PlanarBuf, SampleSource};
pub use dsplib_utils::{MersenneTwister, SignalBlockLimits};
pub use dss::{DssOptions, DssRotation, dss_from_covariances, dss_from_trials};
pub use dss::{DssSeparation, DssWhitening, symmetric_part};
pub use ica::{
    FastIcaApproach, FastIcaContrast, FastIcaSettings, FastIcaWhitening, IcaDecomposition, IcaFit,
    IcaMethod, IcaOptions, IcaStart, InfomaxConvention, InfomaxSettings, PicardDensity,
    PicardSettings, PicardSourceDensity, WhitenSolver, WhiteningSign, ica, ica_decomposition,
    ica_decomposition_with_picard_density, ica_with_picard_density,
};
pub use nmf::{BetaLoss, Nmf, NmfCsr, NmfInit, NmfOptions, NmfSolver, NmfTransform};
pub use pca::PowerIterationNormalizer;
pub use pca::{FittedPca, IncrementalPca, PcaComponents, PcaOptions, PcaSolver};
pub use pca::{
    PcaBlock, PcaModel, PcaPlan, PcaRequest, PcaResult, PcaScaling, PcaTransformPlan,
    PcaTransformRequest, pca, plan_pca, plan_pca_transform, transform_pca,
};
pub use products::{
    add_lower_product, centered_rows, channel_gram, column_gram, column_grams, column_product,
    each_column_part, left_product, mirror_lower, row_means, time_product,
};
pub use vmf::{
    VMF_MAX_CONCENTRATION, VmfConcentration, VmfMixture, VmfMixtureOptions, VmfPosterior,
    bessel_i_ratio, fit_vmf_mixture, log_bessel_i, vmf_concentration, vmf_log_normalizer,
    vmf_mean_resultant,
};
pub use zca::{Zca, zca};

type Result<T> = std::result::Result<T, DspError>;
