// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compressed sparse rows for non-negative matrix factorization.

use faer::MatRef;

use super::{EPSILON, check_values, power_with_exact_cases, product, view};
use crate::Result;
use dsplib_core::invalid;
use dsplib_utils::Sum;

/// A borrowed non-negative matrix in compressed sparse row (CSR) order.
/// Each sample is a row. Features absent from a row have value zero.
#[derive(Debug, Clone, Copy)]
pub struct NmfCsr<'a> {
    pub(super) n_samples: usize,
    pub(super) n_features: usize,
    indptr: &'a [usize],
    indices: &'a [usize],
    pub(super) values: &'a [f64],
}

impl<'a> NmfCsr<'a> {
    /// Borrows zero-based row offsets, feature indices and values.
    /// Row `i` uses `indptr[i]..indptr[i + 1]` in both arrays. Equal offsets
    /// encode empty rows. Explicit zeros are allowed.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] for zero or overflowing dimensions,
    /// negative values, unequal index and value counts, or indices outside the
    /// feature range or not strictly increasing within a row.
    /// The offsets must have length `n_samples + 1`, start at zero, never
    /// decrease and end at the stored value count.
    /// Returns [`crate::DspError::NonFinite`] for NaN or infinite values.
    ///
    /// # Examples
    ///
    /// ```
    /// use dsplib_decomposition::{Nmf, NmfCsr, NmfOptions};
    ///
    /// let x = NmfCsr::new(3, 2, &[0, 1, 1, 2], &[0, 1], &[3.0, 1.0])?;
    /// let options = NmfOptions { n_components: Some(1), ..Default::default() };
    /// let (model, w) = Nmf::fit_transform_csr(x, &options)?;
    /// assert_eq!(w.len(), 3);
    /// assert_eq!(model.transform_csr(x)?.w[1], 0.0);
    /// # Ok::<(), dsplib_decomposition::DspError>(())
    /// ```
    pub fn new(
        n_samples: usize,
        n_features: usize,
        indptr: &'a [usize],
        indices: &'a [usize],
        values: &'a [f64],
    ) -> Result<Self> {
        if n_samples == 0
            || n_features == 0
            || n_samples.checked_mul(n_features).is_none()
            || n_samples.checked_add(1) != Some(indptr.len())
            || indptr.first() != Some(&0)
            || indptr.last() != Some(&values.len())
            || indices.len() != values.len()
            || !indptr.is_sorted()
        {
            return Err(invalid("invalid CSR dimensions or row offsets"));
        }
        for bounds in indptr.windows(2) {
            let row = &indices[bounds[0]..bounds[1]];
            if row.last().is_some_and(|&col| col >= n_features) || !row.is_sorted_by(|a, b| a < b) {
                return Err(invalid(
                    "CSR feature indices must be in range and strictly increasing",
                ));
            }
        }
        check_values(values)?;
        Ok(Self {
            n_samples,
            n_features,
            indptr,
            indices,
            values,
        })
    }

    fn entries(self) -> impl Iterator<Item = (usize, usize, f64)> + 'a {
        self.indptr
            .windows(2)
            .enumerate()
            .flat_map(move |(row, bounds)| {
                (bounds[0]..bounds[1]).map(move |pos| (row, self.indices[pos], self.values[pos]))
            })
    }

    pub(super) fn times(self, transpose: bool, right: MatRef<'_, f64>) -> Vec<f64> {
        let rows = if transpose {
            self.n_features
        } else {
            self.n_samples
        };
        let cols = right.ncols();
        let mut out = vec![0.0; rows * cols];
        for (i, j, value) in self.entries() {
            let (to, from) = if transpose { (j, i) } else { (i, j) };
            for (c, slot) in out[to * cols..][..cols].iter_mut().enumerate() {
                *slot += value * right[(from, c)];
            }
        }
        out
    }

    fn fitted(self, w: &[f64], h: &[f64], row: usize, col: usize) -> f64 {
        let k = w.len() / self.n_samples;
        w[row * k..][..k]
            .iter()
            .zip(h.chunks_exact(self.n_features))
            .map(|(weight, component)| weight * component[col])
            .sum()
    }

    pub(super) fn fitted_values(self, w: &[f64], h: &[f64]) -> Vec<f64> {
        self.entries()
            .map(|(i, j, _)| self.fitted(w, h, i, j))
            .collect()
    }

    pub(super) fn sum_powers(self, w: &[f64], h: &[f64], beta: f64) -> f64 {
        let mut total = 0.0;
        for i in 0..self.n_samples {
            for j in 0..self.n_features {
                total += power_with_exact_cases(self.fitted(w, h, i, j), beta);
            }
        }
        total
    }

    // ||W H||² = trace((Wᵀ W)(H Hᵀ)). Compute this term without forming W H.
    pub(super) fn frobenius_error(self, w: &[f64], h: &[f64]) -> f64 {
        let k = w.len() / self.n_samples;
        let left = view(w, self.n_samples, k);
        let right = view(h, k, self.n_features);
        let wtw = product(left.transpose(), left);
        let hht = product(right, right.transpose());
        let mut total = Sum::default();
        for (a, b) in wtw.iter().zip(hht) {
            total.add(a * b);
        }
        for &x in self.values {
            total.add(x * x);
        }
        let scale = total.value();
        for (i, j, x) in self.entries() {
            total.add(-2.0 * x * self.fitted(w, h, i, j));
        }
        let squared = total.value();
        // Recompute the residual directly if squaring lost range or the
        // subtraction cancelled at least half the significand.
        if squared.is_normal() && squared > f64::EPSILON.sqrt() * scale {
            squared.sqrt()
        } else {
            self.residual_norm(w, h)
        }
    }

    // Accumulate one row at a time. Nonnegative products cannot cancel,
    // so each affected column enters the list only on its first nonzero term.
    fn residual_norm(self, w: &[f64], h: &[f64]) -> f64 {
        let columns: Vec<Vec<usize>> = h
            .chunks_exact(self.n_features)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter_map(|(j, &x)| (x != 0.0).then_some(j))
                    .collect()
            })
            .collect();
        let mut fitted = vec![0.0; self.n_features];
        let mut touched = Vec::new();
        let mut norm = 0.0_f64;
        for (i, weights) in w.chunks_exact(columns.len()).enumerate() {
            for (t, &weight) in weights.iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                for &j in &columns[t] {
                    let term = weight * h[t * self.n_features + j];
                    if fitted[j] == 0.0 && term != 0.0 {
                        touched.push(j);
                    }
                    fitted[j] += term;
                }
            }
            for pos in self.indptr[i]..self.indptr[i + 1] {
                let j = self.indices[pos];
                norm = norm.hypot(self.values[pos] - fitted[j]);
                fitted[j] = 0.0;
            }
            for j in touched.drain(..) {
                norm = norm.hypot(fitted[j]);
                fitted[j] = 0.0;
            }
        }
        norm
    }

    // Accumulate each weighted entry into its row of W or column of H.
    pub(super) fn products(
        self,
        w: &[f64],
        h: &[f64],
        beta: f64,
        update_h: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let k = w.len() / self.n_samples;
        let size = if update_h { h.len() } else { w.len() };
        let add = |out: &mut [f64], i: usize, j: usize, weight: f64| {
            for t in 0..k {
                let (a, b) = (i * k + t, t * self.n_features + j);
                if update_h {
                    out[b] += weight * w[a];
                } else {
                    out[a] += weight * h[b];
                }
            }
        };
        let mut numerator = vec![0.0; size];
        for (i, j, x) in self.entries() {
            let fit = self.fitted(w, h, i, j);
            let fit = if beta < 2.0 { fit.max(EPSILON) } else { fit };
            let weighted = if beta == 1.0 {
                x / fit
            } else if beta == 0.0 {
                fit.recip() * fit.recip() * x
            } else {
                power_with_exact_cases(fit, beta - 2.0) * x
            };
            add(&mut numerator, i, j, weighted);
        }
        // At beta one the denominator comes from the factor sums alone.
        if beta == 1.0 {
            return (numerator, Vec::new());
        }
        let mut denominator = vec![0.0; size];
        for i in 0..self.n_samples {
            for j in 0..self.n_features {
                let fit = self.fitted(w, h, i, j);
                let fit = if beta < 1.0 { fit.max(EPSILON) } else { fit };
                add(
                    &mut denominator,
                    i,
                    j,
                    power_with_exact_cases(fit, beta - 1.0),
                );
            }
        }
        (numerator, denominator)
    }
}
