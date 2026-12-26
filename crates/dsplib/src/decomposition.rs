// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Source separation, dimension reduction and directional mixtures.
//!
#![doc = include_str!("../docs/decomposition.md")]

#[doc(inline)]
pub use dsplib_decomposition::{
    BetaLoss, CcaSeparation, DssOptions, DssRotation, DssSeparation, DssWhitening, FastIcaApproach,
    FastIcaContrast, FastIcaSettings, FastIcaWhitening, FittedPca, IcaDecomposition, IcaFit,
    IcaMethod, IcaOptions, IcaStart, IncrementalPca, InfomaxConvention, InfomaxSettings, Nmf,
    NmfCsr, NmfInit, NmfOptions, NmfSolver, NmfTransform, PcaBlock, PcaComponents, PcaModel,
    PcaOptions, PcaPlan, PcaRequest, PcaResult, PcaScaling, PcaSolver, PcaTransformPlan,
    PcaTransformRequest, PicardDensity, PicardSettings, PicardSourceDensity,
    PowerIterationNormalizer, VMF_MAX_CONCENTRATION, VmfConcentration, VmfMixture,
    VmfMixtureOptions, VmfPosterior, WhitenSolver, WhiteningSign, Zca, add_lower_product,
    bessel_i_ratio, cca_separation, cca_separation_with_lag, centered_rows, channel_gram,
    column_gram, column_grams, column_product, dss_from_covariances, dss_from_trials,
    each_column_part, fit_vmf_mixture, ica, ica_decomposition,
    ica_decomposition_with_picard_density, ica_with_picard_density, left_product, log_bessel_i,
    mirror_lower, pca, plan_pca, plan_pca_transform, row_means, symmetric_part, time_product,
    transform_pca, vmf_concentration, vmf_log_normalizer, vmf_mean_resultant, zca,
};
