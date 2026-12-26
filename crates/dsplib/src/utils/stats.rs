// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compatibility imports for order statistics and correlation.
//!
//! Use [`crate::stats::descriptive`] for sample summaries and correlations.
//! Use [`crate::stats::distributions`] for the normal density and cumulative probability.

#[doc(inline)]
pub use dsplib_stats::descriptive::{
    DeviationCenter, MedianDeviationSearch, NORMAL_INTERQUARTILE, NORMAL_QUARTILE, NanPolicy,
    OrderSearch, QuantileMethod, center_unit_norm, correlation_about, iqr, mad, median,
    median_abs_deviation, median_ranks, pearson, quantile, quantile_ranks, quantile_selecting,
    quantile_sorted,
};
#[doc(inline)]
pub use dsplib_stats::distributions::{normal_cdf, normal_pdf};
#[doc(inline)]
pub use dsplib_utils::{blocked_pairwise_sum, blocked_pairwise_sum_mapped};
