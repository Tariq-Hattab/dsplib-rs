// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Products of the transformed correlation matrix with given matrices.

use rayon::prelude::*;

use super::CorrelationRows;
use crate::Result;
use dsplib_core::invalid;

/// The Fisher transform settings of a projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Fisher {
    /// Limit the magnitude of each correlation before the transform. Must lie between
    /// zero and one, excluding both endpoints.
    pub clamp: f64,
    /// Correlations of a larger magnitude take a float64 dot product first.
    /// The transform then runs in float64. `None` keeps the float32 dot product.
    /// The diagonal and limits that round to one use float64 for the transform at ±1.
    pub exact_above: Option<f32>,
}

impl Fisher {
    fn validate(&self) -> Result<()> {
        if !(self.clamp > 0.0 && self.clamp < 1.0) {
            return Err(invalid("the Fisher clamp must lie between zero and one"));
        }
        if self.exact_above.is_some_and(|v| !(0.0..=1.0).contains(&v)) {
            return Err(invalid(
                "the exact Fisher limit must lie between zero and one",
            ));
        }
        Ok(())
    }

    /// The transform of a float64 correlation.
    fn exact(&self, r: f64) -> f32 {
        let r = r.clamp(-self.clamp, self.clamp);
        (0.5 * ((1.0 + r) / (1.0 - r)).ln()) as f32
    }

    /// The transform of a float32 correlation.
    fn fast(&self, r: f32) -> f32 {
        let c = self.clamp as f32;
        // A limit that rounds to one would give an infinite transform at either endpoint.
        if c == 1.0 && r.abs() >= 1.0 {
            return self.exact(f64::from(r));
        }
        r.clamp(-c, c).atanh()
    }

    /// The transform of the correlation of rows `a` and `b`.
    pub(super) fn of(&self, rows: &CorrelationRows<'_>, r: f32, a: usize, b: usize) -> f32 {
        if a == b {
            self.exact(1.0)
        } else if self.exact_above.is_some_and(|limit| r.abs() > limit) {
            self.exact(rows.exact(a, b))
        } else {
            self.fast(r)
        }
    }
}

/// What a projection term multiplies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transform {
    /// The correlations.
    Correlation,
    /// The Fisher transform of the correlations.
    Fisher,
    /// The square of the float32 Fisher transform.
    FisherSquared,
}

/// One matrix of a projection.
#[derive(Debug, Clone, Copy)]
pub struct Term<'a> {
    /// The transform of the correlations.
    pub transform: Transform,
    /// A column-major matrix with one row per series row.
    pub matrix: &'a [f32],
    /// Number of columns in `matrix`. Must be positive.
    pub columns: usize,
}

/// The product of the transformed correlation matrix with each term matrix.
///
/// Partial products over [`PRODUCT_COLUMNS`](super::PRODUCT_COLUMNS) correlation
/// columns use float32. Their sums use float64.
#[derive(Debug, Clone, Copy)]
pub struct Projection<'a> {
    /// The terms in output order.
    pub terms: &'a [Term<'a>],
    /// Settings of the Fisher terms.
    pub fisher: Fisher,
}

impl Projection<'_> {
    /// Checks each term against `n` rows and returns the number of output columns.
    pub(super) fn validate(&self, n: usize) -> Result<usize> {
        self.fisher.validate()?;
        let mut width = 0usize;
        for term in self.terms {
            if term.columns == 0 || n.checked_mul(term.columns) != Some(term.matrix.len()) {
                return Err(invalid(
                    "each projection matrix needs one row per series row",
                ));
            }
            if !term.matrix.par_iter().all(|v| v.is_finite()) {
                return Err(crate::DspError::NonFinite("projection matrix"));
            }
            width += term.columns;
        }
        if width == 0 {
            return Err(invalid("a projection needs at least one term"));
        }
        Ok(width)
    }
}
