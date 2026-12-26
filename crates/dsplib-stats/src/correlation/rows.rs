// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The series rows of a correlation, and unit rows whose dot products are
//! Pearson or Spearman correlations.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::Result;
use dsplib_core::execution::workers::in_worker_pool;
use dsplib_core::invalid;

/// The series whose rows a [`BlockCorrelation`](super::BlockCorrelation) correlates.
#[derive(Debug, Clone, Copy)]
pub struct CorrelationRows<'a> {
    /// Row-major centered values with `frames` values per row.
    pub values: &'a [f32],
    /// Values per row.
    pub frames: usize,
    /// One finite, nonnegative weight per frame. `None` gives every frame weight one.
    pub weights: Option<&'a [f32]>,
    /// Square root of the weighted sum of squares for each row. Norms must be finite
    /// and positive. `None` means the rows already have unit length.
    pub norms: Option<&'a [f32]>,
}

impl CorrelationRows<'_> {
    /// Returns the number of rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.values.len().checked_div(self.frames).unwrap_or(0)
    }

    /// Checks the shapes and values. Returns the number of rows.
    pub(super) fn validate(&self) -> Result<usize> {
        if self.frames == 0 || !self.values.len().is_multiple_of(self.frames) {
            return Err(invalid(
                "correlation rows need a positive frame count that divides the values",
            ));
        }
        let n = self.rows();
        if n == 0 || u32::try_from(n).is_err() {
            return Err(invalid(
                "correlation rows need between one and u32::MAX rows",
            ));
        }
        if !self.values.par_iter().all(|v| v.is_finite()) {
            return Err(crate::DspError::NonFinite("correlation rows"));
        }
        if let Some(w) = self.weights
            && (w.len() != self.frames || w.iter().any(|v| !v.is_finite() || *v < 0.0))
        {
            return Err(invalid(
                "correlation weights need one finite nonnegative value per frame",
            ));
        }
        if let Some(s) = self.norms
            && (s.len() != n || s.iter().any(|v| !v.is_finite() || *v <= 0.0))
        {
            return Err(invalid(
                "correlation norms need one finite positive value per row",
            ));
        }
        Ok(n)
    }

    /// Returns the samples multiplied by their frame weights, or `None` for unweighted data.
    pub(super) fn weighted(&self) -> Option<Vec<f32>> {
        self.weights.map(|w| {
            self.values
                .chunks_exact(self.frames)
                .flat_map(|row| row.iter().zip(w).map(|(v, c)| v * c))
                .collect()
        })
    }

    /// The correlation of rows `a` and `b` from their weighted dot product.
    pub(super) fn correlation(&self, dot: f32, a: usize, b: usize) -> f32 {
        if a == b {
            1.0
        } else if let Some(s) = self.norms {
            dot / (s[a] * s[b])
        } else {
            dot
        }
    }

    /// The correlation of rows `a` and `b` from a float64 dot product.
    pub(super) fn exact(&self, a: usize, b: usize) -> f64 {
        let row = |i: usize| &self.values[i * self.frames..(i + 1) * self.frames];
        let (x, y) = (row(a), row(b));
        let dot: f64 = match self.weights {
            Some(w) => x
                .iter()
                .zip(y)
                .zip(w)
                .map(|((&p, &q), &c)| f64::from(p) * (f64::from(q) * f64::from(c)))
                .sum(),
            None => x
                .iter()
                .zip(y)
                .map(|(&p, &q)| f64::from(p) * f64::from(q))
                .sum(),
        };
        match self.norms {
            Some(s) => dot / f64::from(s[a] * s[b]),
            None => dot,
        }
    }
}

/// The correlation coefficient that [`UnitRows`] prepares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum CorrelationMethod {
    /// The linear correlation of the values.
    #[default]
    Pearson,
    /// The Pearson correlation of the ranks. Equal values share their average rank.
    Spearman,
}

/// Centered rows of unit length for a [`BlockCorrelation`](super::BlockCorrelation).
///
/// The dot product of two rows is their correlation under the chosen
/// [`CorrelationMethod`].
#[derive(Debug, Clone)]
pub struct UnitRows {
    values: Vec<f32>,
    frames: usize,
}

impl UnitRows {
    /// Centers and scales each row, or its ranks for [`CorrelationMethod::Spearman`].
    ///
    /// `values` is row-major with `frames` values per row and needs no centering.
    /// The computation uses float64 and stores float32.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `frames` is zero or
    /// does not divide the values, when there are no rows or more than `u32::MAX`, and for
    /// a constant row. The message gives the index of the first constant row.
    ///
    /// Returns [`DspError::NonFinite`](crate::DspError::NonFinite) for a NaN or infinite value.
    /// Returns [`DspError::Kernel`](crate::DspError::Kernel) when the worker pool cannot start.
    pub fn new(values: &[f32], frames: usize, method: CorrelationMethod) -> Result<Self> {
        in_worker_pool(|| {
            let input = CorrelationRows {
                values,
                frames,
                weights: None,
                norms: None,
            };
            input.validate()?;
            let constant = values
                .par_chunks_exact(frames)
                .position_first(|row| row.iter().all(|v| *v == row[0]));
            if let Some(row) = constant {
                return Err(invalid(format!(
                    "row {row} is constant and has no correlation"
                )));
            }
            let mut unit = vec![0f32; values.len()];
            unit.par_chunks_exact_mut(frames)
                .zip(values.par_chunks_exact(frames))
                .for_each_init(
                    || (vec![0f64; frames], Vec::with_capacity(frames)),
                    |(centered, order), (out, row)| {
                        match method {
                            CorrelationMethod::Pearson => center(row, centered),
                            CorrelationMethod::Spearman => center_ranks(row, order, centered),
                        }
                        // Squares of float32 values stay within the float64 range. A row
                        // that is not constant therefore has a finite positive norm.
                        let norm = centered.iter().map(|v| v * v).sum::<f64>().sqrt();
                        for (o, v) in out.iter_mut().zip(centered.iter()) {
                            *o = (v / norm) as f32;
                        }
                    },
                );
            Ok(Self {
                values: unit,
                frames,
            })
        })?
    }

    /// Returns the rows without weights or norms.
    #[must_use]
    pub fn rows(&self) -> CorrelationRows<'_> {
        CorrelationRows {
            values: &self.values,
            frames: self.frames,
            weights: None,
            norms: None,
        }
    }
}

/// Subtracts the row mean from each sample and writes the result to `out`.
fn center(row: &[f32], out: &mut [f64]) {
    let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / row.len() as f64;
    for (o, &v) in out.iter_mut().zip(row) {
        *o = f64::from(v) - mean;
    }
}

/// Writes twice the average rank of each value less twice the mean rank.
/// `order` is a buffer.
fn center_ranks(row: &[f32], order: &mut Vec<(f32, usize)>, out: &mut [f64]) {
    order.clear();
    order.extend(row.iter().copied().zip(0..));
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut start = 0;
    // Zeros of either sign are adjacent in the total order and compare equal.
    for ties in order.chunk_by(|a, b| a.0 == b.0) {
        let end = start + ties.len();
        // The ranks run from start + 1 to end and average (start + end + 1) / 2.
        // The mean rank of the row is (row.len() + 1) / 2.
        let centered = (start + end) as f64 - row.len() as f64;
        for &(_, frame) in ties {
            out[frame] = centered;
        }
        start = end;
    }
}
