// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Schaefer-Strimmer shrinkage.

use faer::Mat;

use crate::covariance::estimation::matrix::gram;

/// pyriemann's `covariance_sch` on rows with their means removed.
pub(in crate::covariance::estimation) fn schaefer_strimmer(rows: &[Vec<f64>]) -> Mat<f64> {
    let size = rows.len();
    let n = rows[0].len() as f64;
    let sample = gram(rows, 1.0 / n);
    let squares: Vec<Vec<f64>> = rows
        .iter()
        .map(|row| row.iter().map(|v| v * v).collect())
        .collect();
    let square_products = gram(&squares, 1.0);
    let variances: Vec<f64> = squares
        .iter()
        .map(|row| row.iter().sum::<f64>() / n)
        .collect();
    let deviations: Vec<f64> = variances.iter().map(|v| v.sqrt()).collect();
    let mut correlation_squares = 0.0;
    let mut correlation_variance = 0.0;
    for r in 0..size {
        for c in 0..size {
            if r == c {
                continue;
            }
            let correlation = n / ((n - 1.0) * (deviations[r] * deviations[c])) * sample[(r, c)];
            let spread = (square_products[(r, c)] - n * sample[(r, c)] * sample[(r, c)])
                * (n / ((n - 1.0).powi(3) * (variances[r] * variances[c])));
            correlation_squares += correlation * correlation;
            correlation_variance += spread;
        }
    }
    let gamma = if correlation_squares == 0.0 {
        0.0
    } else {
        let ratio = correlation_variance / correlation_squares;
        // Keep a NaN ratio unchanged, as the array operation `clip` does.
        if ratio.is_nan() {
            ratio
        } else {
            ratio.clamp(0.0, 1.0)
        }
    };
    let unbiased = n / (n - 1.0);
    Mat::from_fn(size, size, |r, c| {
        let kept = (1.0 - gamma) * unbiased * sample[(r, c)];
        if r == c {
            kept + gamma * unbiased * sample[(r, c)]
        } else {
            kept
        }
    })
}
