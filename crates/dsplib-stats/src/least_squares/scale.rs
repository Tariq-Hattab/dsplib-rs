// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The characteristic size of each variable.
//! Adapted from SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

use serde::{Deserialize, Serialize};

use super::matrix::Jacobian;
use dsplib_utils::blocked_pairwise_sum;

/// The characteristic size of each variable.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum VariableScale {
    /// The Jacobian's column norms for `lm`, one for every variable for `trf` and
    /// `dogbox`.
    #[default]
    MethodDefault,
    /// One for every variable.
    Unit,
    /// One positive, finite size per variable.
    Given(Vec<f64>),
    /// Scale each variable by the reciprocal of the largest norm of its Jacobian column
    /// so far. A column with zero initial norm starts with scale one.
    Jacobian,
}

/// Returns each variable's size and its inverse, the column norms of `j`. A norm never
/// falls below `previous`.
pub(super) fn jacobian_scale(j: &Jacobian<'_>, previous: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let mut squares = Vec::new();
    let inverse: Vec<f64> = (0..j.shape().1)
        .map(|col| {
            squares.clear();
            squares.extend(j.column(col).iter().map(|value| value * value));
            let size = blocked_pairwise_sum(&squares).sqrt();
            match previous {
                Some(old) => size.max(old[col]),
                None if size == 0.0 => 1.0,
                None => size,
            }
        })
        .collect();
    (inverse.iter().map(|value| 1.0 / value).collect(), inverse)
}

/// The first size of each variable and its inverse, for `trf` and `dogbox`.
pub(super) fn starting_scale(x_scale: &VariableScale, j: &Jacobian<'_>) -> (Vec<f64>, Vec<f64>) {
    match x_scale {
        VariableScale::MethodDefault | VariableScale::Unit => {
            (vec![1.0; j.shape().1], vec![1.0; j.shape().1])
        }
        VariableScale::Given(sizes) => {
            (sizes.clone(), sizes.iter().map(|size| 1.0 / size).collect())
        }
        VariableScale::Jacobian => jacobian_scale(j, None),
    }
}
