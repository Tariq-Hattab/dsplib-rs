// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Dense column-major matrices, vector products and the singular value decomposition.
//! Adapted from SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

use faer::Mat;

/// Round each multiply-add once so cancellation can retain a small gradient.
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |sum, (x, y)| x.mul_add(*y, sum))
}

pub(super) fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// A dense `rows x cols` matrix, column-major.
pub(super) struct Dense {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) values: Vec<f64>,
}

impl Dense {
    pub(super) fn column(&self, col: usize) -> &[f64] {
        &self.values[col * self.rows..(col + 1) * self.rows]
    }

    /// Multiplies this matrix by the vector `s`.
    pub(super) fn times(&self, s: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.rows];
        for (col, &weight) in s.iter().enumerate() {
            for (value, &entry) in out.iter_mut().zip(self.column(col)) {
                *value += entry * weight;
            }
        }
        out
    }

    /// Multiplies the transpose of this matrix by the vector `f`.
    pub(super) fn transpose_times(&self, f: &[f64]) -> Vec<f64> {
        (0..self.cols).map(|col| dot(self.column(col), f)).collect()
    }
}

/// The singular value decomposition that the trust-region step needs.
pub(super) struct Decomposed {
    /// Projections of the residual vector `f` onto the left singular vectors.
    pub(super) uf: Vec<f64>,
    /// Singular values.
    pub(super) s: Vec<f64>,
    /// Right singular vectors stored as columns. There are `n` rows and one column
    /// per singular value.
    pub(super) v: Dense,
}

/// Decomposes `J diag(d)`, stacked on `diag(sqrt(diag_h))` when there are bounds, and
/// projects `f` padded with zeros.
pub(super) fn decompose(
    j_h: &Dense,
    diag_h: Option<&[f64]>,
    f: &[f64],
) -> Result<Decomposed, &'static str> {
    let (m, n) = (j_h.rows, j_h.cols);
    let rows = if diag_h.is_some() { m + n } else { m };
    let augmented = Mat::from_fn(rows, n, |row, col| {
        if row < m {
            j_h.values[col * m + row]
        } else if row - m == col {
            diag_h.map_or(0.0, |diag| diag[col].sqrt())
        } else {
            0.0
        }
    });
    let svd = augmented
        .thin_svd()
        .map_err(|_| "the singular value decomposition did not converge")?;
    let (u, s, v) = (svd.U(), svd.S().column_vector(), svd.V());
    let rank = rows.min(n);
    let uf = (0..rank)
        .map(|col| (0..m).map(|row| u[(row, col)] * f[row]).sum())
        .collect();
    Ok(Decomposed {
        uf,
        s: s.iter().copied().collect(),
        v: Dense {
            rows: n,
            cols: rank,
            values: (0..rank)
                .flat_map(|col| (0..n).map(move |row| (row, col)))
                .map(|(row, col)| v[(row, col)])
                .collect(),
        },
    })
}
