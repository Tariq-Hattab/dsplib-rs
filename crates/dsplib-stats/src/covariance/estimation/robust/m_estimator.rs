// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The fixed point that the M-estimators share.

use faer::Mat;

use crate::Result;
use crate::covariance::estimation::CovarianceEstimatorOptions;
use crate::covariance::estimation::matrix::{gram, is_finite};
use crate::covariance::symmetric_eigen;

/// pyriemann's `covariance_mest`: the fixed point of the covariance of `rows` in which each
/// sample has the `weight` of its squared Mahalanobis distance. It starts from the sample
/// covariance.
pub(super) fn m_estimator(
    rows: &[Vec<f64>],
    weight: impl Fn(f64) -> f64,
    options: &CovarianceEstimatorOptions,
) -> Result<Mat<f64>> {
    let (size, frames) = (rows.len(), rows[0].len());
    let n = frames as f64;
    let norm = |matrix: &Mat<f64>| -> f64 {
        (0..size * size)
            .map(|i| matrix[(i / size, i % size)].powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let mut covariance = gram(rows, 1.0 / n);
    for _ in 0..options.max_iterations {
        if !is_finite(&covariance) {
            break;
        }
        let (values, vectors) = symmetric_eigen(&covariance)?;
        let whitener = Mat::from_fn(size, size, |r, c| {
            (0..size)
                .map(|k| vectors[(r, k)] * (1.0 / values[k].sqrt() * vectors[(c, k)]))
                .sum::<f64>()
        });
        let factors: Vec<f64> = (0..frames)
            .map(|t| {
                let distance: f64 = (0..size)
                    .map(|r| {
                        (0..size)
                            .map(|c| whitener[(r, c)] * rows[c][t])
                            .sum::<f64>()
                            .powi(2)
                    })
                    .sum();
                weight(distance).sqrt()
            })
            .collect();
        let weighted: Vec<Vec<f64>> = rows
            .iter()
            .map(|row| row.iter().zip(&factors).map(|(v, f)| f * v).collect())
            .collect();
        let next = gram(&weighted, 1.0 / n);
        let change = norm(&Mat::from_fn(size, size, |r, c| {
            next[(r, c)] - covariance[(r, c)]
        }));
        let before = norm(&covariance);
        covariance = next;
        if change / before <= options.tolerance {
            break;
        }
    }
    Ok(covariance)
}
