// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Robust losses and their weights on the residuals and the Jacobian.
//! Adapted from SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

use serde::{Deserialize, Serialize};

use super::matrix::Jacobian;
use dsplib_utils::blocked_pairwise_sum;

/// How a residual `f` enters the cost through `z = (f / f_scale)^2`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum RobustLoss {
    /// `rho(z) = z`, the plain sum of squares.
    #[default]
    Linear,
    /// `rho(z) = 2 (sqrt(1 + z) - 1)`.
    SoftL1,
    /// `rho(z) = z` up to one, then `2 sqrt(z) - 1`.
    Huber,
    /// `rho(z) = ln(1 + z)`.
    Cauchy,
    /// `rho(z) = arctan(z)`.
    Arctan,
}

impl RobustLoss {
    /// `rho`, its first and its second derivative at `z`.
    fn at(self, z: f64) -> [f64; 3] {
        match self {
            Self::Linear => [z, 1.0, 0.0],
            Self::SoftL1 => {
                let t = 1.0 + z;
                [2.0 * (t.sqrt() - 1.0), t.powf(-0.5), -0.5 * t.powf(-1.5)]
            }
            Self::Huber if z <= 1.0 => [z, 1.0, 0.0],
            Self::Huber => [2.0 * z.sqrt() - 1.0, z.powf(-0.5), -0.5 * z.powf(-1.5)],
            Self::Cauchy => {
                let t = 1.0 + z;
                [z.ln_1p(), 1.0 / t, -1.0 / (t * t)]
            }
            Self::Arctan => {
                let t = 1.0 + z * z;
                [z.atan(), 1.0 / t, -2.0 * z / (t * t)]
            }
        }
    }
}

pub(super) const INVALID_LOSS: &str = "the loss, derivatives and weighted values must be finite";

/// A built-in or user-supplied loss with its scale.
pub(super) struct Loss<'a> {
    pub(super) custom: Option<&'a dyn Fn(usize, f64) -> [f64; 3]>,
    pub(super) kind: RobustLoss,
    pub(super) f_scale: f64,
}

impl Loss<'_> {
    fn at(&self, row: usize, value: f64) -> Result<[f64; 3], &'static str> {
        let z = self.z(value);
        if !z.is_finite() {
            return Err(INVALID_LOSS);
        }
        let result = match self.custom {
            Some(custom) => custom(row, z),
            None => self.kind.at(z),
        };
        if result.iter().all(|x| x.is_finite()) {
            Ok(result)
        } else {
            Err(INVALID_LOSS)
        }
    }

    fn z(&self, residual: f64) -> f64 {
        (residual / self.f_scale).powi(2)
    }

    /// Returns the cost alone, without weighting.
    pub(super) fn cost(&self, f: &[f64]) -> Result<f64, &'static str> {
        let mut rho = Vec::with_capacity(f.len());
        for (row, &value) in f.iter().enumerate() {
            rho.push(self.at(row, value)?[0]);
        }
        let cost = 0.5 * self.f_scale.powi(2) * blocked_pairwise_sum(&rho);
        cost.is_finite().then_some(cost).ok_or(INVALID_LOSS)
    }

    /// Returns the cost and applies the loss weights to the Jacobian `j` and the
    /// residuals `f`.
    pub(super) fn weigh(&self, j: &mut Jacobian<'_>, f: &mut [f64]) -> Result<f64, &'static str> {
        let square = self.f_scale.powi(2);
        let mut costs = Vec::with_capacity(f.len());
        let mut weights = Vec::with_capacity(f.len());
        for (row, value) in f.iter_mut().enumerate() {
            let [rho, first, second] = self.at(row, *value)?;
            costs.push(rho * square);
            let curvature = first + 2.0 * (second / square) * (*value * *value);
            if !curvature.is_finite() {
                return Err(INVALID_LOSS);
            }
            let weight = curvature.max(f64::EPSILON).sqrt();
            *value *= first / weight;
            weights.push(weight);
        }
        let cost = 0.5 * blocked_pairwise_sum(&costs);
        if !cost.is_finite() || !dsplib_core::all_finite(f) || !j.scale_rows(&weights) {
            return Err(INVALID_LOSS);
        }
        Ok(cost)
    }
}
