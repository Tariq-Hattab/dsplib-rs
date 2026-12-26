// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2007-2026 The scikit-learn developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Oracle approximating shrinkage (OAS).

use faer::Mat;

use super::identity_target::shrunk;
use crate::covariance::estimation::matrix::{gram, trace};

/// scikit-learn's `oas` on rows that already have their means removed, or
/// kept with `assume_centered`.
pub(in crate::covariance::estimation) fn oas(rows: &[Vec<f64>]) -> Mat<f64> {
    let (features, samples) = (rows.len() as f64, rows[0].len() as f64);
    let empirical = gram(rows, 1.0 / samples);
    if rows.len() == 1 {
        return empirical;
    }
    let size = rows.len();
    let alpha = (0..size * size)
        .map(|i| empirical[(i / size, i % size)].powi(2))
        .sum::<f64>()
        / (features * features);
    let mu = trace(&empirical) / features;
    let numerator = alpha + mu * mu;
    let denominator = (samples + 1.0) * (alpha - mu * mu / features);
    let shrinkage = if denominator == 0.0 {
        1.0
    } else {
        (numerator / denominator).min(1.0)
    };
    shrunk(&empirical, shrinkage, mu)
}
