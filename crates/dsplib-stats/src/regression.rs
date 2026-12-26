// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Whole-segment least-squares models: regression on reference signals and polynomial trends.
use std::ops::Range;
use std::sync::atomic::AtomicBool;

use faer::Mat;
use serde::Serialize;

use crate::descriptive::fit_range as check_fit_range;
use crate::{DspError, Result, mean};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::{Planar, PlanarBuf, invalid};
use dsplib_utils::transform::finite;
use dsplib_utils::{SignalBlockLimits, Sum};

/// Which reference means [`RegressionModel::apply`] subtracts.
#[derive(Debug, Clone, Copy, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub enum RegressionCentering {
    /// Subtract the reference means stored at fit time.
    Fit,
    /// Subtract the means of the references given to the application, as MNE's
    /// `EOGRegression` does.
    Application,
}

/// Checks that the references cover the input's frames, one row per regressor.
fn check_references(
    input: Planar<'_>,
    references: Planar<'_>,
    max_regressors: usize,
    limits: &SignalBlockLimits,
    cancel: &AtomicBool,
) -> Result<()> {
    if references.frames() != input.frames() {
        return Err(invalid("references and input differ in length"));
    }
    SignalBlockLimits {
        max_channels: max_regressors,
        ..*limits
    }
    .validate(references, cancel)
}

/// Least-squares reference regression from [`fit_regression_denoise`].
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct RegressionModel {
    /// Number of input channels.
    pub channels: usize,
    /// Number of reference regressors.
    pub regressors: usize,
    /// Mean of each reference over `fit_range`.
    pub reference_means: Vec<f64>,
    /// Coefficients grouped by channel, one per reference. Centering the references
    /// on the application data preserves each channel mean. Using the fitted means can
    /// shift it if the reference means have changed.
    pub coefficients: Vec<f64>,
    /// Sample range of the fit.
    pub fit_range: Range<usize>,
}
impl RegressionModel {
    /// Subtracts the weighted, centered references from each channel of `input`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set.
    ///
    /// Returns [`DspError::Invalid`] when:
    /// - the channel or frame count of `input` exceeds its maximum, or the
    ///   block exceeds `limits.max_block_bytes`.
    /// - the input channel count differs from `channels`, `regressors` is
    ///   zero, `reference_means` does not hold one value per regressor, or
    ///   `coefficients` does not hold `channels * regressors` values.
    /// - `references` does not hold `regressors` rows as long as `input`, or
    ///   it or the reference centers exceed `limits.max_block_bytes`.
    ///
    /// Returns [`DspError::NonFinite`] when an input or reference sample,
    /// a reference mean or center, a coefficient or an output sample is NaN or
    /// infinite.
    pub fn apply(
        &self,
        input: Planar<'_>,
        references: Planar<'_>,
        limits: &SignalBlockLimits,
        centering: RegressionCentering,
        cancel: &AtomicBool,
    ) -> Result<PlanarBuf> {
        limits.validate(input, cancel)?;
        if input.channels() != self.channels
            || self.regressors == 0
            || references.channels() != self.regressors
            || self.reference_means.len() != self.regressors
            || self.coefficients.len()
                != self
                    .channels
                    .checked_mul(self.regressors)
                    .ok_or_else(|| invalid("regression model size overflows"))?
        {
            return Err(invalid("regression model dimensions differ"));
        }
        check_references(input, references, self.regressors, limits, cancel)?;
        finite(&self.reference_means)?;
        finite(&self.coefficients)?;
        check_array_bytes(
            self.regressors,
            8,
            limits.max_block_bytes,
            "reference centers",
        )?;
        let centers = match centering {
            RegressionCentering::Fit => self.reference_means.clone(),
            RegressionCentering::Application => references.rows().map(mean).collect(),
        };
        finite(&centers)?;
        let reference_rows: Vec<&[f64]> = references.rows().collect();
        let mut output = input.to_buf();
        for (channel, row) in output.rows_mut().enumerate() {
            cancelled(cancel)?;
            for (time, value) in row.iter_mut().enumerate() {
                let mut contribution = Sum::default();
                for regressor in 0..self.regressors {
                    contribution.add(
                        self.coefficients[channel * self.regressors + regressor]
                            * (reference_rows[regressor][time] - centers[regressor]),
                    );
                }
                *value -= contribution.value();
            }
        }
        finite(output.samples())?;
        cancelled(cancel)?;
        Ok(output)
    }
}

/// Fits centered reference regressors by singular value decomposition (SVD) of the Gram matrix.
///
/// Singular or duplicate regressors use its Moore-Penrose inverse. Each array is checked
/// against `limits.max_block_bytes` separately.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
///
/// Returns [`DspError::Invalid`] when:
/// - the channel or frame count of `input` exceeds its maximum, or the block
///   exceeds `limits.max_block_bytes`.
/// - `fit_range` is empty or ends after the last frame.
/// - `references` has more than `max_regressors` rows, differs from `input`
///   in length, or exceeds `limits.max_block_bytes`.
/// - the covariance, coefficient or cross-covariance array overflows or
///   exceeds `limits.max_block_bytes` at 8 bytes per value.
///
/// Returns [`DspError::NonFinite`] when an input or reference sample, a
/// reference mean, a covariance entry or a coefficient is NaN or infinite.
///
/// Returns [`DspError::Kernel`] when the SVD of the reference covariance
/// fails.
///
/// # Examples
///
/// Each unit of the reference adds two units to the signal. Centering the reference
/// on the application block keeps the signal mean at ten.
///
/// ```
/// use dsplib_stats::{Planar, RegressionCentering, SignalBlockLimits, fit_regression_denoise};
/// use std::sync::atomic::AtomicBool;
///
/// let cancel = AtomicBool::new(false);
/// let limits = SignalBlockLimits { max_channels: 1, max_frames: 3, max_block_bytes: 1024 };
/// let signal = Planar::new(&[8.0, 10.0, 12.0], 1)?;
/// let reference = Planar::new(&[-1.0, 0.0, 1.0], 1)?;
/// let fit = fit_regression_denoise(signal, reference, &limits, 1, 0..3, &cancel)?;
/// let center = RegressionCentering::Application;
/// let cleaned = fit.apply(signal, reference, &limits, center, &cancel)?;
/// assert!(cleaned.samples().iter().all(|x| (x - 10.0).abs() < 1e-12));
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn fit_regression_denoise(
    input: Planar<'_>,
    references: Planar<'_>,
    limits: &SignalBlockLimits,
    max_regressors: usize,
    fit_range: Range<usize>,
    cancel: &AtomicBool,
) -> Result<RegressionModel> {
    fit_regression_denoise_with(
        input,
        references,
        limits,
        max_regressors,
        &[fit_range],
        RegressionSolver::Pseudoinverse,
        cancel,
    )
}

/// How the reference Gram matrix is inverted.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum RegressionSolver {
    /// The Moore-Penrose inverse with the SVD library's own cutoff.
    #[default]
    Pseudoinverse,
    /// The Moore-Penrose inverse without the singular values at or below this
    /// fraction of the largest. This is the `rcond` of NumPy's `pinv`.
    PseudoinverseCutoff(f64),
    /// An exact solve. A singular Gram matrix is rejected.
    Solve,
}

/// Inverts the square `matrix` by Gaussian elimination with partial pivoting.
fn exact_inverse(matrix: &Mat<f64>) -> Result<Mat<f64>> {
    let n = matrix.nrows();
    let mut work = Mat::from_fn(n, 2 * n, |row, col| {
        if col < n {
            matrix[(row, col)]
        } else {
            f64::from(u8::from(col - n == row))
        }
    });
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|a, b| work[(*a, col)].abs().total_cmp(&work[(*b, col)].abs()))
            .unwrap_or(col);
        if work[(pivot, col)] == 0.0 {
            return Err(invalid("the reference Gram matrix is singular"));
        }
        for k in 0..2 * n {
            let held = work[(col, k)];
            work[(col, k)] = work[(pivot, k)];
            work[(pivot, k)] = held;
        }
        for row in 0..n {
            if row != col {
                let factor = work[(row, col)] / work[(col, col)];
                for k in col..2 * n {
                    let step = factor * work[(col, k)];
                    work[(row, k)] -= step;
                }
            }
        }
    }
    Ok(Mat::from_fn(n, n, |row, col| {
        work[(row, col + n)] / work[(row, row)]
    }))
}

/// Fits centered reference regressors over one or more epochs with a chosen solver.
///
/// Each epoch is centered on its own means. The model keeps the reference means and the range of
/// the first epoch. With [`RegressionSolver::Solve`] this matches MNE's `EOGRegression`.
///
/// # Errors
///
/// Returns the errors of [`fit_regression_denoise`] for each epoch. Returns
/// [`DspError::Invalid`] when there is no epoch, when a cutoff is negative or
/// not finite, or when [`RegressionSolver::Solve`] meets a singular matrix.
pub fn fit_regression_denoise_with(
    input: Planar<'_>,
    references: Planar<'_>,
    limits: &SignalBlockLimits,
    max_regressors: usize,
    epochs: &[Range<usize>],
    solver: RegressionSolver,
    cancel: &AtomicBool,
) -> Result<RegressionModel> {
    limits.validate(input, cancel)?;
    let fit_range = epochs
        .first()
        .cloned()
        .ok_or_else(|| invalid("a regression fit needs an epoch"))?;
    for epoch in epochs {
        check_fit_range(epoch, input.frames())?;
    }
    check_references(input, references, max_regressors, limits, cancel)?;
    let regressors = references.channels();
    let reference_rows: Vec<&[f64]> = references.rows().collect();
    let covariance_values = regressors
        .checked_mul(regressors)
        .ok_or_else(|| invalid("regression covariance overflows"))?;
    let coefficient_values = input
        .channels()
        .checked_mul(regressors)
        .ok_or_else(|| invalid("regression coefficients overflow"))?;
    check_array_bytes(
        covariance_values,
        8,
        limits.max_block_bytes,
        "regression covariance/inverse",
    )?;
    check_array_bytes(
        coefficient_values,
        8,
        limits.max_block_bytes,
        "regression coefficients",
    )?;
    let epoch_means: Vec<Vec<f64>> = epochs
        .iter()
        .map(|epoch| {
            reference_rows
                .iter()
                .map(|row| mean(&row[epoch.clone()]))
                .collect()
        })
        .collect();
    for means in &epoch_means {
        finite(means)?;
    }
    let reference_means = epoch_means[0].clone();
    let covariance = Mat::from_fn(regressors, regressors, |row, col| {
        let mut sum = Sum::default();
        for (epoch, means) in epochs.iter().zip(&epoch_means) {
            for time in epoch.clone() {
                sum.add(
                    (reference_rows[row][time] - means[row])
                        * (reference_rows[col][time] - means[col]),
                );
            }
        }
        sum.value()
    });
    for col in 0..regressors {
        for row in 0..regressors {
            finite(&[covariance[(row, col)]])?;
        }
    }
    cancelled(cancel)?;
    let inverse = if solver == RegressionSolver::Solve {
        exact_inverse(&covariance)?
    } else {
        let svd = covariance.thin_svd().map_err(|error| {
            DspError::Kernel(format!("regression covariance SVD failed: {error:?}"))
        })?;
        if let RegressionSolver::PseudoinverseCutoff(rcond) = solver {
            if !(rcond.is_finite() && rcond >= 0.0) {
                return Err(invalid(
                    "a pseudoinverse cutoff must be finite and not negative",
                ));
            }
            let values: Vec<f64> = svd.S().column_vector().iter().copied().collect();
            let floor = rcond * values.iter().copied().fold(0.0_f64, f64::max);
            let (u, v) = (svd.U(), svd.V());
            Mat::from_fn(regressors, regressors, |row, col| {
                values
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| **value > floor)
                    .map(|(k, value)| v[(row, k)] * u[(col, k)] / value)
                    .sum()
            })
        } else {
            svd.pseudoinverse()
        }
    };
    let mut coefficients = vec![0.0; coefficient_values];
    check_array_bytes(
        regressors,
        8,
        limits.max_block_bytes,
        "regression cross covariance",
    )?;
    let mut cross = vec![0.0; regressors];
    for (channel, signal) in input.rows().enumerate() {
        cancelled(cancel)?;
        let centers: Vec<f64> = epochs
            .iter()
            .map(|epoch| mean(&signal[epoch.clone()]))
            .collect();
        for regressor in 0..regressors {
            let mut sum = Sum::default();
            for ((epoch, means), center) in epochs.iter().zip(&epoch_means).zip(&centers) {
                for time in epoch.clone() {
                    sum.add(
                        (signal[time] - center)
                            * (reference_rows[regressor][time] - means[regressor]),
                    );
                }
            }
            cross[regressor] = sum.value();
        }
        finite(&cross)?;
        for regressor in 0..regressors {
            let mut sum = Sum::default();
            for index in 0..regressors {
                sum.add(cross[index] * inverse[(index, regressor)]);
            }
            coefficients[channel * regressors + regressor] = sum.value();
        }
    }
    finite(&coefficients)?;
    Ok(RegressionModel {
        channels: input.channels(),
        regressors,
        reference_means,
        coefficients,
        fit_range,
    })
}

/// Polynomial trend per channel from [`fit_polynomial_trend`].
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct PolynomialTrendModel {
    /// Number of channels.
    pub channels: usize,
    /// Polynomial degree.
    pub order: usize,
    /// Coefficients grouped by channel, in ascending powers of `(sample - center) / scale`.
    pub coefficients: Vec<f64>,
    /// Sample index at the center of `fit_range`, the origin of the time axis.
    pub center: f64,
    /// Half of `fit_range.len() - 1`, at least one: the time-axis unit in samples.
    pub scale: f64,
    /// Sample range of the fit.
    pub fit_range: Range<usize>,
}
impl PolynomialTrendModel {
    /// Subtracts the polynomial trend from each channel of `input` at every sample.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set.
    ///
    /// Returns [`DspError::Invalid`] when:
    /// - the channel or frame count of `input` exceeds its maximum, or the
    ///   block exceeds `limits.max_block_bytes`.
    /// - `order + 1` overflows, the input channel count differs from
    ///   `channels`, or `coefficients` does not hold `channels * (order + 1)`
    ///   values.
    /// - `center` is not finite, or `scale` is not positive and finite.
    ///
    /// Returns [`DspError::NonFinite`] when an input sample, a coefficient
    /// or an output sample is NaN or infinite.
    pub fn apply(
        &self,
        input: Planar<'_>,
        limits: &SignalBlockLimits,
        cancel: &AtomicBool,
    ) -> Result<PlanarBuf> {
        limits.validate(input, cancel)?;
        let count = self
            .order
            .checked_add(1)
            .ok_or_else(|| invalid("polynomial order overflows"))?;
        if self.channels != input.channels()
            || self.coefficients.len()
                != self
                    .channels
                    .checked_mul(count)
                    .ok_or_else(|| invalid("polynomial coefficients overflow"))?
            || !self.center.is_finite()
            || !self.scale.is_finite()
            || self.scale <= 0.0
        {
            return Err(invalid("invalid polynomial model geometry or axis"));
        }
        finite(&self.coefficients)?;
        let mut output = input.to_buf();
        for (channel, row) in output.rows_mut().enumerate() {
            cancelled(cancel)?;
            let coefficients = &self.coefficients[channel * count..(channel + 1) * count];
            for (sample, value) in row.iter_mut().enumerate() {
                let x = (sample as f64 - self.center) / self.scale;
                let trend = coefficients
                    .iter()
                    .rev()
                    .fold(0.0, |total, &coefficient| total * x + coefficient);
                *value -= trend;
            }
        }
        finite(output.samples())?;
        cancelled(cancel)?;
        Ok(output)
    }
}
/// Fits a polynomial of degree `order` to each channel over `fit_range`.
///
/// The time coordinate is centered and scaled. A singular value decomposition (SVD) of the
/// design avoids the squared condition number of the normal equations.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
///
/// Returns [`DspError::Invalid`] when:
/// - the channel or frame count of `input` exceeds its maximum, or the block
///   exceeds `limits.max_block_bytes`.
/// - `fit_range` is empty or ends after the last frame.
/// - `order` exceeds `max_order` or `i32::MAX`, or `order + 1` overflows or
///   exceeds the length of `fit_range`.
/// - the design or coefficient array overflows or exceeds
///   `limits.max_block_bytes` at 8 bytes per value.
///
/// Returns [`DspError::NonFinite`] when an input sample or a coefficient
/// is NaN or infinite.
///
/// Returns [`DspError::Kernel`] when the SVD of the design matrix fails.
pub fn fit_polynomial_trend(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    order: usize,
    max_order: usize,
    fit_range: Range<usize>,
    cancel: &AtomicBool,
) -> Result<PolynomialTrendModel> {
    limits.validate(input, cancel)?;
    check_fit_range(&fit_range, input.frames())?;
    let count = order
        .checked_add(1)
        .ok_or_else(|| invalid("polynomial order overflows"))?;
    if order > max_order || count > fit_range.len() {
        return Err(invalid("polynomial degree exceeds limits or fit samples"));
    }
    i32::try_from(order).map_err(|_| invalid("polynomial degree exceeds signed exponent range"))?;
    let design_values = fit_range
        .len()
        .checked_mul(count)
        .ok_or_else(|| invalid("polynomial design overflows"))?;
    check_array_bytes(
        design_values,
        8,
        limits.max_block_bytes,
        "polynomial design/inverse",
    )?;
    check_array_bytes(
        count
            .checked_mul(input.channels())
            .ok_or_else(|| invalid("polynomial coefficients overflow"))?,
        8,
        limits.max_block_bytes,
        "polynomial coefficients",
    )?;
    let center = (fit_range.start as f64 + (fit_range.end - 1) as f64) / 2.0;
    let scale = ((fit_range.len() - 1) as f64 / 2.0).max(1.0);
    let design = Mat::from_fn(fit_range.len(), count, |row, col| {
        ((row as f64 + fit_range.start as f64 - center) / scale).powi(col as i32)
    });
    cancelled(cancel)?;
    let inverse = design
        .thin_svd()
        .map_err(|error| DspError::Kernel(format!("polynomial design SVD failed: {error:?}")))?
        .pseudoinverse();
    let mut coefficients = Vec::with_capacity(input.channels() * count);
    for row in input.rows() {
        cancelled(cancel)?;
        for column in 0..count {
            let mut sum = Sum::default();
            for (index, &value) in row[fit_range.clone()].iter().enumerate() {
                sum.add(inverse[(column, index)] * value);
            }
            coefficients.push(sum.value());
        }
    }
    finite(&coefficients)?;
    cancelled(cancel)?;
    Ok(PolynomialTrendModel {
        channels: input.channels(),
        order,
        coefficients,
        center,
        scale,
        fit_range,
    })
}
