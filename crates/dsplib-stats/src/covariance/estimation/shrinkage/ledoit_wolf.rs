// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2007-2026 The scikit-learn developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Ledoit-Wolf shrinkage.

use faer::Mat;

use super::identity_target::shrunk;
use crate::covariance::estimation::matrix::{gram, trace};

/// scikit-learn's `ledoit_wolf` on rows that already have their means
/// removed, or kept with `assume_centered`.
pub(in crate::covariance::estimation) fn ledoit_wolf(rows: &[Vec<f64>]) -> Mat<f64> {
    let (features, samples) = (rows.len() as f64, rows[0].len() as f64);
    let products = gram(rows, 1.0);
    if rows.len() == 1 {
        return Mat::from_fn(1, 1, |_, _| products[(0, 0)] / samples);
    }
    let squares: Vec<Vec<f64>> = rows
        .iter()
        .map(|row| row.iter().map(|v| v * v).collect())
        .collect();
    let square_products = gram(&squares, 1.0);
    let size = rows.len();
    let variances: Vec<f64> = (0..size).map(|i| products[(i, i)] / samples).collect();
    let variance_sum: f64 = variances.iter().sum();
    let mu = variance_sum / features;
    let mut beta_sum = 0.0;
    let mut delta_sum = 0.0;
    for r in 0..size {
        for c in 0..size {
            beta_sum += square_products[(r, c)];
            delta_sum += products[(r, c)] * products[(r, c)];
        }
    }
    delta_sum /= samples * samples;
    let beta = 1.0 / (features * samples) * (beta_sum / samples - delta_sum);
    let delta = (delta_sum - 2.0 * mu * variance_sum + features * mu * mu) / features;
    let beta = beta.min(delta);
    let shrinkage = if beta == 0.0 { 0.0 } else { beta / delta };
    let empirical = gram(rows, 1.0 / samples);
    let target = trace(&empirical) / features;
    shrunk(&empirical, shrinkage, target)
}
