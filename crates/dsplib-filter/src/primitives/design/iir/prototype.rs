// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The checks and root indices that the Butterworth and Chebyshev prototypes share.

use crate::Result;
use dsplib_core::invalid;

/// Returns the integers from `-(n - 1)` to `n - 1` in steps of two.
pub(crate) fn odd_indices(order: usize) -> Vec<f64> {
    (0..order)
        .map(|index| -(order as f64) + 1.0 + 2.0 * index as f64)
        .collect()
}

pub(crate) fn check_order(order: usize) -> Result<()> {
    if order == 0 {
        return Err(invalid("filter order must be positive"));
    }
    Ok(())
}
