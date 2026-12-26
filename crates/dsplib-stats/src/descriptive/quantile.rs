// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The median and quantiles of samples in memory.

/// Returns the median, which is the mean of the two middle values when the count is even.
///
/// The slice is reordered. An empty slice, or one holding a NaN, gives NaN.
#[must_use]
pub fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() || values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let middle = values.len() / 2;
    let above = *values.select_nth_unstable_by(middle, f64::total_cmp).1;
    if values.len().is_multiple_of(2) {
        let below = values[..middle]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        below.midpoint(above)
    } else {
        above
    }
}

/// Opposite signs can make the range infinite even when both samples are finite.
fn interpolate(lower: f64, upper: f64, weight: f64) -> f64 {
    let difference = upper - lower;
    if difference.is_infinite() && lower.is_finite() && upper.is_finite() {
        (1.0 - weight) * lower + weight * upper
    } else {
        lower + difference * weight
    }
}

/// Returns the linearly interpolated quantile of a sorted, nonempty slice.
/// Use a `fraction` from 0 to 1. A NaN in the slice gives NaN.
///
/// # Panics
///
/// Panics when `sorted` is empty. A fraction above one can put a rank outside the slice
/// and cause a panic.
#[must_use]
pub fn quantile_sorted(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let position = fraction * (sorted.len() - 1) as f64;
    let below = position.floor() as usize;
    let above = position.ceil() as usize;
    interpolate(sorted[below], sorted[above], position - below as f64)
}

/// Computes [`quantile_sorted`] in linear time on unsorted, nonempty `values`.
/// Use a `fraction` from 0 to 1.
///
/// It reorders `values` and places only the order statistics it needs. A NaN gives NaN.
///
/// # Panics
///
/// Panics when `values` is empty. A fraction above one can put a rank outside the slice
/// and cause a panic.
#[must_use]
pub fn quantile_selecting(values: &mut [f64], fraction: f64) -> f64 {
    if values.iter().any(|value| value.is_nan()) {
        return f64::NAN;
    }
    let position = fraction * (values.len() - 1) as f64;
    let below = position.floor() as usize;
    let above = position.ceil() as usize;
    let lower = *values.select_nth_unstable_by(below, f64::total_cmp).1;
    let upper = if above == below {
        lower
    } else {
        values[above..]
            .iter()
            .copied()
            .min_by(f64::total_cmp)
            .unwrap_or(lower)
    };
    interpolate(lower, upper, position - below as f64)
}

/// How [`quantile`] selects or interpolates sorted values. Names follow NumPy's `quantile`.
/// In the formulas, `n` counts samples, `i` counts from one and `q` is the quantile fraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuantileMethod {
    /// Piecewise linear on `(i - 1) / (n - 1)`, as [`quantile_sorted`] computes it.
    Linear,
    /// Piecewise linear on `(i - 0.5) / n`, with NaN left out. MATLAB's `quantile` uses
    /// this method.
    Hazen,
    /// The smallest value whose empirical distribution reaches the fraction.
    InvertedCdf,
    /// As [`Self::InvertedCdf`], averaged where the distribution steps exactly at the
    /// fraction.
    AveragedInvertedCdf,
    /// The order statistic nearest `n q - 0.5`, ties to the even one.
    ClosestObservation,
    /// Piecewise linear on `i / n`.
    InterpolatedInvertedCdf,
    /// Piecewise linear on `i / (n + 1)`.
    Weibull,
    /// Piecewise linear on `(i - 1/3) / (n + 1/3)`.
    MedianUnbiased,
    /// Piecewise linear on `(i - 3/8) / (n + 1/4)`.
    NormalUnbiased,
    /// The order statistic below the linear position.
    Lower,
    /// The order statistic above the linear position.
    Higher,
    /// The mean of [`Self::Lower`] and [`Self::Higher`].
    Midpoint,
    /// The order statistic nearest the linear position, ties to the even one.
    Nearest,
}

/// Where a quantile method reads the sorted values.
enum Position {
    /// One order statistic.
    At(usize),
    /// Between the order statistics at and after a fractional index. The function gives
    /// the weight of the later one.
    Between(f64, fn(f64, f64) -> f64),
}

/// Returns the zero-based position of `fraction` among `n` values, for the plotting
/// positions `alpha` and `beta`.
fn virtual_index(n: f64, fraction: f64, alpha: f64, beta: f64) -> f64 {
    n * fraction + (alpha + fraction * (1.0 - alpha - beta)) - 1.0
}

fn unchanged(gamma: f64, _: f64) -> f64 {
    gamma
}

/// Returns the position for every method but [`QuantileMethod::Hazen`], which [`quantile`]
/// computes itself.
fn quantile_position(method: QuantileMethod, count: usize, fraction: f64) -> Position {
    let n = count as f64;
    let linear = (n - 1.0) * fraction;
    // The order statistic at or after the index, never below zero.
    let boundary = |index: f64, take_previous: bool| {
        let previous = index.floor();
        let chosen = if take_previous {
            previous
        } else {
            previous + 1.0
        };
        Position::At(chosen.max(0.0) as usize)
    };
    match method {
        QuantileMethod::InvertedCdf => {
            let index = n * fraction - 1.0;
            boundary(index, index == index.floor())
        }
        QuantileMethod::ClosestObservation => {
            let index = n * fraction - 1.5;
            let previous = index.floor();
            boundary(index, index == previous && previous.rem_euclid(2.0) == 0.0)
        }
        QuantileMethod::Lower => Position::At(linear.floor() as usize),
        QuantileMethod::Higher => Position::At(linear.ceil() as usize),
        QuantileMethod::Nearest => Position::At(linear.round_ties_even() as usize),
        QuantileMethod::AveragedInvertedCdf => {
            Position::Between(
                n * fraction - 1.0,
                |gamma, _| {
                    if gamma == 0.0 { 0.5 } else { 1.0 }
                },
            )
        }
        QuantileMethod::Midpoint => {
            Position::Between(0.5 * (linear.floor() + linear.ceil()), |_, index| {
                if index % 1.0 == 0.0 { 0.0 } else { 0.5 }
            })
        }
        QuantileMethod::InterpolatedInvertedCdf => {
            Position::Between(virtual_index(n, fraction, 0.0, 1.0), unchanged)
        }
        QuantileMethod::Weibull => {
            Position::Between(virtual_index(n, fraction, 0.0, 0.0), unchanged)
        }
        QuantileMethod::MedianUnbiased => {
            Position::Between(virtual_index(n, fraction, 1.0 / 3.0, 1.0 / 3.0), unchanged)
        }
        QuantileMethod::NormalUnbiased => {
            Position::Between(virtual_index(n, fraction, 3.0 / 8.0, 3.0 / 8.0), unchanged)
        }
        QuantileMethod::Linear | QuantileMethod::Hazen => Position::Between(linear, unchanged),
    }
}

/// Returns the quantile of NaN-free `work` at `position`, in linear time.
fn quantile_at_position(work: &mut [f64], position: Position) -> f64 {
    let last = work.len() - 1;
    match position {
        Position::At(index) => {
            *work
                .select_nth_unstable_by(index.min(last), f64::total_cmp)
                .1
        }
        Position::Between(index, fix_gamma) => {
            // Past either end, both reads are that end.
            let (previous, next) = if index >= last as f64 {
                (last, last)
            } else if index < 0.0 {
                (0, 0)
            } else {
                let below = index.floor() as usize;
                (below, below + 1)
            };
            let (_, lower, above) = work.select_nth_unstable_by(previous, f64::total_cmp);
            let lower = *lower;
            let upper = if next == previous {
                lower
            } else {
                above
                    .iter()
                    .copied()
                    .min_by(f64::total_cmp)
                    .unwrap_or(lower)
            };
            let gamma = fix_gamma(index - index.floor(), index);
            // Interpolate from the nearer end.
            if gamma >= 0.5 {
                interpolate(upper, lower, 1.0 - gamma)
            } else {
                interpolate(lower, upper, gamma)
            }
        }
    }
}

/// Returns the quantile of `values` in any order. Use a `fraction` from 0 to 1.
///
/// [`QuantileMethod::Hazen`] skips NaNs. Every other method returns NaN if any value is NaN.
///
/// # Panics
///
/// Panics when `values` is empty. A fraction outside the supported range can cause
/// a panic, for example when [`QuantileMethod::Linear`] selects a rank past the end.
#[must_use]
pub fn quantile(values: &[f64], fraction: f64, method: QuantileMethod) -> f64 {
    assert!(!values.is_empty(), "a quantile needs at least one value");
    match method {
        QuantileMethod::Linear => quantile_selecting(&mut values.to_vec(), fraction),
        QuantileMethod::Hazen => {
            let mut work: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
            if work.is_empty() {
                return f64::NAN;
            }
            // Selects only the one or two order statistics needed, in linear time.
            let n = work.len();
            let position = n as f64 * fraction + 0.5;
            let rank = if position <= 1.0 {
                0
            } else if position >= n as f64 {
                n - 1
            } else {
                position.floor() as usize - 1
            };
            let (_, picked, above) = work.select_nth_unstable_by(rank, f64::total_cmp);
            let picked = *picked;
            if position <= 1.0 || position >= n as f64 {
                return picked;
            }
            let fraction = position - (rank + 1) as f64;
            let next = above
                .iter()
                .copied()
                .min_by(f64::total_cmp)
                .unwrap_or(picked);
            interpolate(picked, next, fraction)
        }
        other => {
            if values.iter().any(|value| value.is_nan()) {
                return f64::NAN;
            }
            quantile_at_position(
                &mut values.to_vec(),
                quantile_position(other, values.len(), fraction),
            )
        }
    }
}

/// Returns the ranks that [`quantile_selecting`] reads for `fraction` of `length` values, and
/// the weight of the upper one. Use a positive `length` and a `fraction` from 0 to 1.
///
/// # Panics
///
/// With overflow checks enabled, a zero `length` panics when computing a rank.
#[must_use]
pub fn quantile_ranks(length: u64, fraction: f64) -> (u64, u64, f64) {
    let position = fraction * (length - 1) as f64;
    let below = position.floor();
    (below as u64, position.ceil() as u64, position - below)
}

/// Returns the two zero-based middle ranks for [`median`]. Use a positive `length`.
/// For odd lengths the ranks are equal.
///
/// # Panics
///
/// With overflow checks enabled, a zero `length` panics when computing a rank.
#[must_use]
pub fn median_ranks(length: u64) -> (u64, u64) {
    let middle = length / 2;
    if length.is_multiple_of(2) {
        (middle - 1, middle)
    } else {
        (middle, middle)
    }
}
