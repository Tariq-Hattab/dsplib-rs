// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Averages, order statistics, spread and standardization to z-scores.

mod median_deviation_search;
mod order_search;
mod pearson;
mod quantile;
mod running_standardizer;
mod sliding;
mod spread;
mod standardize;
#[cfg(test)]
mod tests;

use std::ops::Range;

use dsplib_core::invalid;
use dsplib_utils::Sum;
pub use dsplib_utils::{blocked_pairwise_sum, blocked_pairwise_sum_mapped};
pub use median_deviation_search::MedianDeviationSearch;
pub use order_search::OrderSearch;
pub use pearson::{center_unit_norm, correlation_about, pearson};
pub use quantile::{
    QuantileMethod, median, median_ranks, quantile, quantile_ranks, quantile_selecting,
    quantile_sorted,
};
pub use running_standardizer::{RunningStandardizationReport, RunningStandardizer};
pub use sliding::sliding_range;
pub use spread::{
    DeviationCenter, NORMAL_INTERQUARTILE, NORMAL_QUARTILE, NanPolicy, iqr, mad,
    median_abs_deviation,
};
pub use standardize::{StandardizationReport, StandardizationScale, standardize};

pub(crate) fn fit_range(range: &Range<usize>, frames: usize) -> crate::Result<()> {
    if range.start >= range.end || range.end > frames {
        return Err(invalid("the fit range is empty or ends after the signal"));
    }
    Ok(())
}

/// Returns the arithmetic mean using compensated summation.
///
/// Empty input or a nonfinite value gives NaN. If finite samples overflow
/// the sum, the calculation splits each sample into large and small parts.
///
/// # Examples
///
/// ```
/// use dsplib_stats::mean;
///
/// assert_eq!(mean(&[1.0, 3.0, 8.0]), 4.0);
/// assert_eq!(mean(&[f64::MAX, f64::MAX]), f64::MAX);
/// assert!(mean(&[]).is_nan());
/// ```
#[must_use]
pub fn mean(values: &[f64]) -> f64 {
    let mut sum = Sum::default();
    for &value in values {
        sum.add(value);
    }
    let total = sum.value();
    if total.is_finite() || !dsplib_core::all_finite(values) {
        return total / values.len() as f64;
    }

    // Each sample holds fewer than 2^64 units of 2^960. A slice holds fewer
    // than 2^61 samples, so the units fit in i128 and the remainders in f64.
    let unit = 2.0_f64.powi(960);
    let mut units = 0_i128;
    let mut rest = Sum::default();
    for &value in values {
        let whole = (value / unit).trunc();
        units += whole as i128;
        rest.add(value - whole * unit);
    }
    let count = values.len() as i128;
    rest.add((units % count) as f64 * unit);
    (units / count) as f64 * unit + rest.value() / values.len() as f64
}
