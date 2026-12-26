// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Jacobian products and scaling for the trust region methods.

use super::dense::Dense;
use super::jacobian::JacobianSparsity;
use super::options::TrustRegionSolver;

/// Sparse iterates share a column index and own only their derivative values.
pub(super) enum Jacobian<'a> {
    Dense(Dense),
    Sparse {
        pattern: &'a JacobianSparsity,
        values: Vec<f64>,
    },
}

impl Jacobian<'_> {
    pub(super) fn shape(&self) -> (usize, usize) {
        match self {
            Self::Dense(j) => (j.rows, j.cols),
            Self::Sparse { pattern, .. } => (pattern.residuals, pattern.offsets.len() - 1),
        }
    }

    pub(super) fn exact(&self, solver: TrustRegionSolver) -> Option<&Dense> {
        match self {
            Self::Dense(j) if solver != TrustRegionSolver::Lsmr => Some(j),
            _ => None,
        }
    }

    pub(super) fn column(&self, col: usize) -> &[f64] {
        match self {
            Self::Dense(j) => j.column(col),
            Self::Sparse { pattern, values } => {
                &values[pattern.offsets[col]..pattern.offsets[col + 1]]
            }
        }
    }

    pub(super) fn times(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::Dense(j) => j.times(x),
            Self::Sparse { pattern, values } => {
                let mut out = vec![0.; pattern.residuals];
                for (&weight, bounds) in x.iter().zip(pattern.offsets.windows(2)) {
                    let range = bounds[0]..bounds[1];
                    for (&r, &v) in pattern.rows[range.clone()].iter().zip(&values[range]) {
                        out[r] += v * weight;
                    }
                }
                out
            }
        }
    }

    pub(super) fn transpose_times(&self, f: &[f64]) -> Vec<f64> {
        match self {
            Self::Dense(j) => j.transpose_times(f),
            Self::Sparse { pattern, values } => pattern
                .offsets
                .windows(2)
                .map(|bounds| {
                    let range = bounds[0]..bounds[1];
                    pattern.rows[range.clone()]
                        .iter()
                        .zip(&values[range])
                        .fold(0.0, |sum, (&r, &v)| v.mul_add(f[r], sum))
                })
                .collect(),
        }
    }

    pub(super) fn scale_rows(&mut self, weights: &[f64]) -> bool {
        let entries = match self {
            Self::Dense(j) => {
                for column in j.values.chunks_exact_mut(j.rows) {
                    for (value, weight) in column.iter_mut().zip(weights) {
                        *value *= weight;
                    }
                }
                &j.values
            }
            Self::Sparse { pattern, values } => {
                for (v, &row) in values.iter_mut().zip(&pattern.rows) {
                    *v *= weights[row];
                }
                &*values
            }
        };
        dsplib_core::all_finite(entries)
    }

    pub(super) fn scaled_columns(&self, d: &[f64]) -> Self {
        let mut values = Vec::with_capacity(match self {
            Self::Dense(j) => j.values.len(),
            Self::Sparse { values, .. } => values.len(),
        });
        for (col, &scale) in d.iter().enumerate() {
            values.extend(self.column(col).iter().map(|v| v * scale));
        }
        match self {
            Self::Dense(j) => Self::Dense(Dense {
                rows: j.rows,
                cols: j.cols,
                values,
            }),
            Self::Sparse { pattern, .. } => Self::Sparse { pattern, values },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_and_sparse_gradients_retain_cancellation_terms() {
        // -1 + (1 + h)(1 - h) = -h². Rounding the product first gives zero.
        let h = 2.0_f64.powi(-27);
        let values = vec![-1.0, 1.0 + h];
        let pattern = JacobianSparsity::from_csr(1, &[0, 1, 2], &[0, 0]).unwrap();
        let dense = Jacobian::Dense(Dense {
            rows: 2,
            cols: 1,
            values: values.clone(),
        });
        let sparse = Jacobian::Sparse {
            pattern: &pattern,
            values,
        };
        for j in [dense, sparse] {
            assert_eq!(j.transpose_times(&[1.0, 1.0 - h]), [-h * h]);
        }
    }
}
