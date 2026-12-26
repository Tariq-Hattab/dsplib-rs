// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! One-dimensional interpolation.
//!
//! Use [`interp1d`] or [`sinc`] for evenly spaced samples. With [`pchip`], the sample
//! positions must increase but the spacing can vary.
//!
#![doc = include_str!("../docs/interpolation.md")]
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

use serde::{Deserialize, Serialize};

use dsplib_core::invalid;

mod linear;
mod nearest;
mod pchip;
mod sinc;
mod spline;

pub use dsplib_core::DspError;
pub use pchip::pchip;
pub use sinc::sinc;

type Result<T> = std::result::Result<T, DspError>;

/// The interpolation method of [`interp1d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "kebab-case")]
pub enum Interp1dKind {
    /// Joins adjacent samples with straight lines. This is the default.
    #[default]
    Linear,
    /// Chooses the closest sample. At the midpoint it takes the earlier sample.
    Nearest,
    /// Chooses the closest sample. At the midpoint it takes the later sample.
    NearestUp,
    /// Uses a constant value on each interval (a spline of order 0). It takes the
    /// sample at or before the point.
    Zero,
    /// Fits a linear spline (order 1).
    Slinear,
    /// Fits a quadratic spline (order 2) through every sample.
    Quadratic,
    /// Fits a cubic spline (order 3) through every sample. At each end, the first two
    /// intervals share a cubic polynomial (the not-a-knot condition).
    Cubic,
    /// Takes the sample at or before the point.
    Previous,
    /// Takes the sample at or after the point.
    Next,
}

impl Interp1dKind {
    fn spline_order(self) -> Option<usize> {
        match self {
            Self::Zero => Some(0),
            Self::Slinear => Some(1),
            Self::Quadratic => Some(2),
            Self::Cubic => Some(3),
            _ => None,
        }
    }
}

/// Interpolates `y`, sampled at 0, 1, 2 and so on, at the points `x_new`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `y` has fewer than two samples or
/// fewer than the spline order plus one, or when a point lies outside
/// `0..=y.len() - 1`. Returns [`DspError::NonFinite`] when a sample is not finite and
/// [`DspError::Kernel`] when the spline system is singular.
///
/// # Examples
///
/// For discrete labels, choose which neighbor wins a tie at a midpoint.
///
/// ```
/// use dsplib_interpolate::{Interp1dKind, interp1d};
///
/// let labels = [1.0, 3.0];
/// let points = [0.25, 0.5, 0.75];
/// assert_eq!(interp1d(&labels, &points, Interp1dKind::Nearest)?, [1.0, 1.0, 3.0]);
/// assert_eq!(interp1d(&labels, &points, Interp1dKind::NearestUp)?, [1.0, 3.0, 3.0]);
/// # Ok::<(), dsplib_interpolate::DspError>(())
/// ```
pub fn interp1d(y: &[f64], x_new: &[f64], kind: Interp1dKind) -> Result<Vec<f64>> {
    let n = y.len();
    let order = kind.spline_order();
    if n < 2 || order.is_some_and(|k| n < k + 1) {
        return Err(invalid(
            "the samples must number at least two and more than the spline order",
        ));
    }
    if y.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("interpolation input"));
    }
    let last = (n - 1) as f64;
    if x_new.iter().any(|x| !(*x >= 0.0 && *x <= last)) {
        return Err(invalid("an interpolation point lies outside the samples"));
    }
    if let Some(k) = order {
        return spline::spline(y, x_new, k);
    }
    Ok(x_new
        .iter()
        .map(|&x| match kind {
            Interp1dKind::Linear => linear::linear(y, x),
            _ => nearest::nearest(y, x, kind),
        })
        .collect())
}
