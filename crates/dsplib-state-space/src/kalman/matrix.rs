// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Dense matrices and the small matrix steps of the filter and the smoother.

use faer::Mat;
use serde::{Deserialize, Serialize};

use crate::{DspError, Result};
use dsplib_core::invalid;

/// A row-major dense matrix.
///
/// Models store and serialize this type independently of the `faer` matrices used for
/// calculations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DenseMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) values: Vec<f64>,
}

impl DenseMatrix {
    /// Constructs a matrix from row-major values.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`DenseMatrix::validate`].
    pub fn new(rows: usize, cols: usize, values: Vec<f64>) -> Result<Self> {
        let matrix = Self { rows, cols, values };
        matrix.validate()?;
        Ok(matrix)
    }

    /// Checks the shape and the values. Call it on a deserialized matrix before
    /// numerical use.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `rows * cols` overflows or the
    /// value count is not `rows * cols`, and [`DspError::NonFinite`] when a
    /// value is NaN or infinite.
    pub fn validate(&self) -> Result<()> {
        let expected = self
            .rows
            .checked_mul(self.cols)
            .ok_or_else(|| invalid("matrix dimensions overflow"))?;
        if self.values.len() != expected {
            return Err(invalid(format!(
                "matrix has {} values, expected {expected} for {}x{}",
                self.values.len(),
                self.rows,
                self.cols
            )));
        }
        if !self.values.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("state-space matrix"));
        }
        Ok(())
    }

    /// Constructs an identity matrix.
    pub fn identity(size: usize) -> Self {
        let mut values = vec![0.0; size.saturating_mul(size)];
        for index in 0..size {
            values[index * size + index] = 1.0;
        }
        Self {
            rows: size,
            cols: size,
            values,
        }
    }

    /// Constructs a zero matrix.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            values: vec![0.0; rows.saturating_mul(cols)],
        }
    }

    /// Returns the number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the row-major values.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Reads one entry.
    ///
    /// # Panics
    ///
    /// Panics when `row * cols + col` is not below the number of values.
    #[must_use]
    pub fn get(&self, row: usize, col: usize) -> f64 {
        self.values[row * self.cols + col]
    }

    /// Copies the matrix to a `faer` matrix.
    #[must_use]
    pub fn as_faer(&self) -> Mat<f64> {
        Mat::from_fn(self.rows, self.cols, |row, col| self.get(row, col))
    }

    /// Copies a `faer` matrix.
    #[must_use]
    pub fn from_faer(matrix: &Mat<f64>) -> Self {
        Self {
            rows: matrix.nrows(),
            cols: matrix.ncols(),
            values: (0..matrix.nrows())
                .flat_map(|row| (0..matrix.ncols()).map(move |col| matrix[(row, col)]))
                .collect(),
        }
    }
}

pub(super) fn column(values: &[f64]) -> Mat<f64> {
    Mat::from_fn(values.len(), 1, |row, _| values[row])
}

pub(super) fn vector(matrix: &Mat<f64>) -> Vec<f64> {
    (0..matrix.nrows()).map(|row| matrix[(row, 0)]).collect()
}

pub(super) fn add_in_place(left: &mut Mat<f64>, right: &Mat<f64>) {
    for row in 0..left.nrows() {
        for col in 0..left.ncols() {
            left[(row, col)] += right[(row, col)];
        }
    }
}

pub(super) fn symmetrize(matrix: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(matrix.nrows(), matrix.ncols(), |row, col| {
        matrix[(row, col)].midpoint(matrix[(col, row)])
    })
}

pub(super) fn ensure_finite(matrix: &Mat<f64>, context: &'static str) -> Result<()> {
    if (0..matrix.nrows()).any(|row| (0..matrix.ncols()).any(|col| !matrix[(row, col)].is_finite()))
    {
        return Err(DspError::NonFinite(context));
    }
    Ok(())
}

pub(super) fn ensure_finite_values(values: &[f64], context: &'static str) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite(context));
    }
    Ok(())
}
