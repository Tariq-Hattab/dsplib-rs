// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Savitzky-Golay smoothing: a polynomial fit in a moving window. It matches `scipy.signal`.

use std::sync::atomic::AtomicBool;

use faer::Mat;
use serde::{Deserialize, Serialize};

use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_utils::transform::{SignalBlockLimits, finite};

/// How a Savitzky-Golay window that reaches past a segment edge is filled.
///
/// The variants cover the `mode` argument of SciPy's `savgol_filter`.
/// [`Self::Interpolate`] is its `interp` and the rule of MATLAB's `sgolayfilt`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SavitzkyGolayBoundary {
    /// Fit the polynomial to the first and last whole windows and evaluate it
    /// at the edge samples.
    Interpolate,
    /// Reflect about the edge sample without repeating it.
    Mirror,
    /// Repeat the edge sample.
    Nearest,
    /// Fill with this value.
    Constant(f64),
    /// Continue from the other end of the segment.
    Wrap,
}

/// The settings of [`savitzky_golay`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SavitzkyGolay {
    /// The window length in samples. An even window fits `window / 2 - 1`
    /// samples before each output sample and `window / 2` after. Its fit is
    /// evaluated half a sample after the output sample.
    pub window: usize,
    /// The degree of the fitted polynomial, below `window`.
    pub order: usize,
    /// The derivative to return. Zero smooths. Above `order` the output is zero.
    pub derivative: usize,
    /// The sample interval that scales a derivative.
    pub sample_interval: f64,
    /// How windows past an edge are filled.
    pub boundary: SavitzkyGolayBoundary,
}

/// The least-squares fit of the window, as weights on its samples that give
/// derivative `settings.derivative` of the fit at each window position.
struct Fit {
    inverse: Mat<f64>,
    scale: f64,
    settings: SavitzkyGolay,
}

impl Fit {
    fn new(settings: SavitzkyGolay) -> Result<Self> {
        let half = settings.window / 2;
        // Scaling the positions to [-1, 1] keeps the design well conditioned.
        let scale = half.max(1) as f64;
        let design = Mat::from_fn(settings.window, settings.order + 1, |row, power| {
            ((row as f64 - half as f64) / scale).powi(power as i32)
        });
        let inverse = design
            .thin_svd()
            .map_err(|error| DspError::Kernel(format!("Savitzky-Golay SVD failed: {error:?}")))?
            .pseudoinverse();
        Ok(Self {
            inverse,
            scale,
            settings,
        })
    }

    /// Weights on the window's samples that give the fit at window position
    /// `position`, which may fall between samples.
    fn weights_at(&self, position: f64) -> Vec<f64> {
        let SavitzkyGolay {
            window,
            order,
            derivative,
            sample_interval,
            ..
        } = self.settings;
        let at = (position - (window / 2) as f64) / self.scale;
        let unit = (sample_interval * self.scale).powi(derivative as i32);
        let terms: Vec<f64> = (0..=order)
            .map(|power| {
                if power < derivative {
                    return 0.0;
                }
                let falling: f64 = ((power - derivative + 1)..=power)
                    .map(|f| f as f64)
                    .product();
                falling * at.powi((power - derivative) as i32) / unit
            })
            .collect();
        (0..window)
            .map(|sample| {
                terms
                    .iter()
                    .enumerate()
                    .map(|(power, term)| term * self.inverse[(power, sample)])
                    .sum()
            })
            .collect()
    }
}

fn padded(row: &[f64], index: isize, boundary: SavitzkyGolayBoundary) -> f64 {
    let length = row.len() as isize;
    if (0..length).contains(&index) {
        return row[index as usize];
    }
    let resolved = match boundary {
        SavitzkyGolayBoundary::Constant(value) => return value,
        SavitzkyGolayBoundary::Nearest | SavitzkyGolayBoundary::Interpolate => {
            index.clamp(0, length - 1)
        }
        SavitzkyGolayBoundary::Wrap => index.rem_euclid(length),
        SavitzkyGolayBoundary::Mirror if length == 1 => 0,
        SavitzkyGolayBoundary::Mirror => {
            let folded = index.rem_euclid(2 * length - 2);
            if folded < length {
                folded
            } else {
                2 * length - 2 - folded
            }
        }
    };
    row[resolved as usize]
}

/// Computes weights for the derivative of a least-squares polynomial of degree `order`.
///
/// As in SciPy's `savgol_coeffs`, set `derivative` to zero for smoothing. The evaluation point
/// `position` counts samples from the window start and defaults to `(window - 1) / 2`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `window` is zero, when `order` is not
/// below `window`, when `sample_interval` is not finite and positive, or when
/// `position` is not in `[0, window)`. Returns [`DspError::Kernel`] when the
/// SVD of the window design fails.
pub fn savgol_coeffs(
    window: usize,
    order: usize,
    derivative: usize,
    sample_interval: f64,
    position: Option<f64>,
    coefficient_order: CoefficientOrder,
) -> Result<Vec<f64>> {
    let position = position.unwrap_or((window as f64 - 1.0) / 2.0);
    if window == 0
        || order >= window
        || !(sample_interval.is_finite() && sample_interval > 0.0)
        || !(position >= 0.0 && position < window as f64)
    {
        return Err(invalid(
            "invalid Savitzky-Golay window, order, interval or position",
        ));
    }
    let fit = Fit::new(SavitzkyGolay {
        window,
        order,
        derivative,
        sample_interval,
        boundary: SavitzkyGolayBoundary::Interpolate,
    })?;
    let mut weights = fit.weights_at(position);
    if coefficient_order == CoefficientOrder::Convolution {
        weights.reverse();
    }
    Ok(weights)
}

/// The order of the weights [`savgol_coeffs`] returns. Corresponds to the `use` argument of
/// SciPy's `savgol_coeffs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum CoefficientOrder {
    /// Reversed, for convolution.
    Convolution,
    /// In window order, for a dot product.
    Dot,
}

/// Fits a polynomial to each window of samples and returns its value or
/// derivative at the window center. Matches SciPy's `savgol_filter`.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
/// Returns [`DspError::Invalid`] when the block exceeds `limits`, when `window`
/// is zero or above `max_frames`, when `order` is not below `window`,
/// when `sample_interval` is not finite and
/// positive, or when the boundary is [`SavitzkyGolayBoundary::Interpolate`] and
/// `window` exceeds the frame count.
/// Returns [`DspError::NonFinite`] when an input or output sample is NaN or
/// infinite, or when a constant fill value is.
/// Returns [`DspError::Kernel`] when the SVD of the window design fails.
pub fn savitzky_golay(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    settings: &SavitzkyGolay,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(input, cancel)?;
    let SavitzkyGolay {
        window,
        order,
        sample_interval,
        boundary,
        ..
    } = *settings;
    if window == 0
        || window > limits.max_frames
        || order >= window
        || !sample_interval.is_finite()
        || sample_interval <= 0.0
        || (boundary == SavitzkyGolayBoundary::Interpolate && window > input.frames())
    {
        return Err(invalid("invalid Savitzky-Golay window, order or interval"));
    }
    if let SavitzkyGolayBoundary::Constant(value) = boundary {
        finite(&[value])?;
    }
    check_array_bytes(
        window * (order + 2),
        8,
        limits.max_block_bytes,
        "Savitzky-Golay fit",
    )?;
    let fit = Fit::new(*settings)?;
    let half = window / 2;
    // The samples before each output: an even window has one more after.
    let before = (window - 1) / 2;
    let center = fit.weights_at((window as f64 - 1.0) / 2.0);
    let edges: Vec<Vec<f64>> = if boundary == SavitzkyGolayBoundary::Interpolate {
        (0..window)
            .map(|position| fit.weights_at(position as f64))
            .collect()
    } else {
        Vec::new()
    };
    let mut output = Vec::with_capacity(input.samples().len());
    for row in input.rows() {
        cancelled(cancel)?;
        let frames = row.len();
        for index in 0..frames {
            let start = index as isize - before as isize;
            let value = if !edges.is_empty() && index < half {
                dot(&edges[index], &row[..window])
            } else if !edges.is_empty() && index + half >= frames {
                dot(&edges[index + window - frames], &row[frames - window..])
            } else if start >= 0 && index + half < frames {
                dot(&center, &row[index - before..=index + half])
            } else {
                center
                    .iter()
                    .enumerate()
                    .map(|(tap, weight)| weight * padded(row, start + tap as isize, boundary))
                    .sum()
            };
            output.push(value);
        }
    }
    finite(&output)?;
    cancelled(cancel)?;
    PlanarBuf::new(output, input.channels())
}

fn dot(weights: &[f64], samples: &[f64]) -> f64 {
    weights.iter().zip(samples).map(|(w, x)| w * x).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(window: usize, order: usize, derivative: usize) -> SavitzkyGolay {
        SavitzkyGolay {
            window,
            order,
            derivative,
            sample_interval: 0.5,
            boundary: SavitzkyGolayBoundary::Interpolate,
        }
    }

    #[test]
    fn a_polynomial_of_the_fitted_order_passes_through_exactly() {
        let fit = Fit::new(settings(9, 3, 0)).unwrap();
        let cubic = |t: f64| 2.0 - 0.5 * t + 0.25 * t * t - 0.01 * t * t * t;
        let samples: Vec<f64> = (0..9).map(|i| cubic(i as f64)).collect();
        for position in 0..9 {
            let value = dot(&fit.weights_at(position as f64), &samples);
            assert!((value - cubic(position as f64)).abs() < 1e-10, "{position}");
        }
    }

    #[test]
    fn a_derivative_is_scaled_by_the_sample_interval() {
        // Samples of 3 t^2 at t = 0.5 i: the derivative at the center is 6 t.
        let fit = Fit::new(settings(7, 2, 1)).unwrap();
        let samples: Vec<f64> = (0..7).map(|i| 3.0 * (0.5 * i as f64).powi(2)).collect();
        let slope = dot(&fit.weights_at(3.0), &samples);
        assert!((slope - 6.0 * 1.5).abs() < 1e-10, "{slope}");
    }

    #[test]
    fn mirror_reflects_without_repeating_the_edge() {
        let row = [1.0, 2.0, 3.0];
        let mirror = SavitzkyGolayBoundary::Mirror;
        let values: Vec<f64> = (-4..7).map(|i| padded(&row, i, mirror)).collect();
        assert_eq!(
            values,
            [1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0]
        );
    }
}
