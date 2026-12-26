// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The sample covariance, over `samples - 1` or over `samples`.

use faer::Mat;

use crate::covariance::estimation::matrix::gram;
use dsplib_core::Planar;

/// NumPy's `cov` on rows with their means removed, over `samples - 1`.
pub(in crate::covariance::estimation) fn unbiased_covariance(rows: &[Vec<f64>]) -> Mat<f64> {
    gram(rows, 1.0 / (rows[0].len() as f64 - 1.0))
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

/// pyriemann's `covariance_scm` with equal weights: each sample weighs
/// `1 / samples` before the product.
pub(in crate::covariance::estimation) fn sample_covariance(
    data: Planar<'_>,
    centered: bool,
) -> Mat<f64> {
    let weight = 1.0 / data.frames() as f64;
    let moved: Vec<Vec<f64>> = data
        .rows()
        .map(|row| {
            let mean = if centered {
                row.iter().map(|v| v * weight).sum::<f64>()
            } else {
                0.0
            };
            row.iter().map(|v| v - mean).collect()
        })
        .collect();
    let size = moved.len();
    let mut matrix = Mat::<f64>::zeros(size, size);
    for i in 0..size {
        for j in i..size {
            let sum: f64 = moved[i]
                .iter()
                .zip(&moved[j])
                .map(|(x, y)| (x * weight) * y)
                .sum();
            matrix[(i, j)] = sum;
            matrix[(j, i)] = sum;
        }
    }
    matrix
}

// SPDX-SnippetEnd
