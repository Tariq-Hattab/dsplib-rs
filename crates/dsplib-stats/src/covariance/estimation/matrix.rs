// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Matrix steps that the estimators share.

use faer::Mat;

/// Whether every value of `matrix` is finite.
pub(super) fn is_finite(matrix: &Mat<f64>) -> bool {
    let (rows, columns) = (matrix.nrows(), matrix.ncols());
    (0..rows).all(|r| (0..columns).all(|c| matrix[(r, c)].is_finite()))
}

/// Multiplies each pair of rows element by element, sums the products and applies `scale`.
pub(super) fn gram(rows: &[Vec<f64>], scale: f64) -> Mat<f64> {
    let size = rows.len();
    let mut matrix = Mat::<f64>::zeros(size, size);
    for i in 0..size {
        for j in i..size {
            let sum: f64 = rows[i].iter().zip(&rows[j]).map(|(x, y)| x * y).sum();
            matrix[(i, j)] = sum * scale;
            matrix[(j, i)] = sum * scale;
        }
    }
    matrix
}

/// The trace of `matrix`.
pub(super) fn trace(matrix: &Mat<f64>) -> f64 {
    (0..matrix.nrows()).map(|i| matrix[(i, i)]).sum()
}

/// The determinant and the logarithm of its absolute value, by elimination
/// with row pivots, as LAPACK's `getrf` behind NumPy's `slogdet`.
pub(super) fn determinant(matrix: &Mat<f64>) -> (f64, f64) {
    let size = matrix.nrows();
    let mut work: Vec<Vec<f64>> = (0..size)
        .map(|r| (0..size).map(|c| matrix[(r, c)]).collect())
        .collect();
    let (mut product, mut log) = (1.0_f64, 0.0_f64);
    for k in 0..size {
        let pivot = (k..size)
            .max_by(|&a, &b| work[a][k].abs().total_cmp(&work[b][k].abs()))
            .unwrap_or(k);
        if pivot != k {
            work.swap(pivot, k);
            product = -product;
        }
        let head = work[k][k];
        product *= head;
        log += head.abs().ln();
        if head == 0.0 || !head.is_finite() {
            continue;
        }
        let top = work[k].clone();
        for row in work.iter_mut().skip(k + 1) {
            let factor = row[k] / head;
            for (value, above) in row.iter_mut().zip(&top).skip(k + 1) {
                *value -= factor * above;
            }
        }
    }
    (product, log)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_determinant_takes_row_pivots() {
        let matrix = Mat::from_fn(3, 3, |r, c| {
            [[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [3.0, 0.0, 2.0]][r][c]
        });
        let (product, log) = determinant(&matrix);
        assert!((product + 7.0).abs() < 1e-14, "{product}");
        assert!((log - 7.0_f64.ln()).abs() < 1e-14);
    }
}
