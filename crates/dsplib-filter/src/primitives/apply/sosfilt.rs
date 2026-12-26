// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Filters samples with a cascade of second-order sections and an initial state.
//!
//! The function follows SciPy's `sosfilt` (BSD-3-Clause).

use crate::Result;
use dsplib_core::invalid;

/// The result of [`sosfilt`].
#[derive(Debug, Clone, PartialEq)]
pub struct CascadeFilterOutput {
    /// The filtered signal, as long as the input.
    pub output: Vec<f64>,
    /// The two states of each section after the last sample.
    pub final_state: Vec<[f64; 2]>,
}

/// Filters `x` through the second-order `sections` from `initial_state`, or
/// from rest with `None`. The state holds two values per section.
///
/// The result matches SciPy's `sosfilt` bit for bit.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when `sections` is empty, when a
/// section's `a0` is not one, or when `initial_state` does not hold one pair
/// per section.
///
/// # Examples
///
/// ```
/// let sections = [[0.5, 0.5, 0.0, 1.0, 0.0, 0.0]];
/// let filtered = dsplib_filter::sosfilt(&sections, &[2.0, 4.0], None)?;
/// assert_eq!(filtered.output, [1.0, 3.0]);
/// assert_eq!(filtered.final_state, [[2.0, 0.0]]);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn sosfilt(
    sections: &[[f64; 6]],
    x: &[f64],
    initial_state: Option<&[[f64; 2]]>,
) -> Result<CascadeFilterOutput> {
    if sections.is_empty() || sections.iter().any(|section| section[3] != 1.0) {
        return Err(invalid(
            "sosfilt needs at least one section, each with a0 equal to one",
        ));
    }
    let mut state = match initial_state {
        None => vec![[0.0; 2]; sections.len()],
        Some(state) if state.len() == sections.len() => state.to_vec(),
        Some(state) => {
            return Err(invalid(format!(
                "the initial state needs {} pairs, one per section, not {}",
                sections.len(),
                state.len()
            )));
        }
    };
    let output = x
        .iter()
        .map(|&sample| {
            let mut current = sample;
            for (section, z) in sections.iter().zip(&mut state) {
                let next = section[0] * current + z[0];
                z[0] = section[1] * current - section[4] * next + z[1];
                z[1] = section[2] * current - section[5] * next;
                current = next;
            }
            current
        })
        .collect();
    Ok(CascadeFilterOutput {
        output,
        final_state: state,
    })
}
