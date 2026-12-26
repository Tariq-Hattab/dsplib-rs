// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The median absolute deviation and the interquartile range.

use super::{QuantileMethod, median, quantile};

/// The 0.75 quantile of the standard normal distribution. Dividing a median
/// absolute deviation by it estimates a Gaussian standard deviation.
pub const NORMAL_QUARTILE: f64 = 0.674_489_750_196_081_7;

/// The scale that turns an interquartile range into a normal standard deviation,
/// `2 sqrt(2) erfinv(1/2)`. SciPy's `iqr` names it `"normal"`.
pub const NORMAL_INTERQUARTILE: f64 = 2.0 * NORMAL_QUARTILE;

/// Returns the median absolute deviation from the median. An empty slice gives NaN.
#[must_use]
pub fn mad(values: &[f64]) -> f64 {
    let center = median(&mut values.to_vec());
    let mut spread: Vec<f64> = values.iter().map(|value| (value - center).abs()).collect();
    median(&mut spread)
}

/// Selects how a statistic handles NaN values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum NanPolicy {
    /// Return NaN if any input is NaN. This is the default.
    #[default]
    Propagate,
    /// Skip all NaN values.
    Omit,
    /// Return an error if any input is NaN.
    Raise,
}

impl NanPolicy {
    /// Applies the policy to `values`. Returns `None` when the result is NaN.
    fn apply(self, values: &[f64]) -> crate::Result<Option<Vec<f64>>> {
        if !values.iter().any(|value| value.is_nan()) {
            return Ok(Some(values.to_vec()));
        }
        match self {
            Self::Propagate => Ok(None),
            Self::Omit => Ok(Some(
                values.iter().copied().filter(|v| !v.is_nan()).collect(),
            )),
            Self::Raise => Err(crate::DspError::NonFinite("the values hold a NaN")),
        }
    }
}

/// The center a median absolute deviation is measured from.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DeviationCenter {
    /// The median.
    Median,
    /// The mean.
    Mean,
    /// A stated value.
    Value(f64),
}

/// Returns the median absolute deviation from `center`, divided by `scale`.
///
/// A `scale` of [`NORMAL_QUARTILE`], `"normal"` in SciPy, estimates a normal standard deviation.
/// Returns NaN if no values remain. Matches SciPy's `median_abs_deviation`.
///
/// # Errors
///
/// Returns [`crate::DspError::NonFinite`] when a value is NaN under
/// [`NanPolicy::Raise`].
pub fn median_abs_deviation(
    values: &[f64],
    center: DeviationCenter,
    scale: f64,
    nan_policy: NanPolicy,
) -> crate::Result<f64> {
    let Some(mut work) = nan_policy.apply(values)? else {
        return Ok(f64::NAN);
    };
    if work.is_empty() {
        return Ok(f64::NAN);
    }
    let center = match center {
        DeviationCenter::Median => median(&mut work.clone()),
        DeviationCenter::Mean => work.iter().sum::<f64>() / work.len() as f64,
        DeviationCenter::Value(value) => value,
    };
    for value in &mut work {
        *value = (*value - center).abs();
    }
    Ok(median(&mut work) / scale)
}

/// Returns the range between the two percentiles of `range`, divided by `scale`.
///
/// The percentiles can appear in either order. `interpolation` selects the quantile method.
/// Returns NaN if no values remain. Matches SciPy's `iqr`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when a percentile is outside 0 to 100.
/// Returns [`crate::DspError::NonFinite`] when a value is NaN under
/// [`NanPolicy::Raise`].
pub fn iqr(
    values: &[f64],
    range: [f64; 2],
    scale: f64,
    nan_policy: NanPolicy,
    interpolation: QuantileMethod,
) -> crate::Result<f64> {
    if !range.iter().all(|percent| (0.0..=100.0).contains(percent)) {
        return Err(dsplib_core::invalid("a percentile must be in 0 to 100"));
    }
    let Some(work) = nan_policy.apply(values)? else {
        return Ok(f64::NAN);
    };
    if work.is_empty() {
        return Ok(f64::NAN);
    }
    let mut range = range;
    range.sort_unstable_by(f64::total_cmp);
    let [low, high] = range.map(|percent| quantile(&work, percent / 100.0, interpolation));
    Ok((high - low) / scale)
}
