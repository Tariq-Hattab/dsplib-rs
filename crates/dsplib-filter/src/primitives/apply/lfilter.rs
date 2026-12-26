// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Filters samples with numerator coefficients `b`, denominator coefficients `a` and an initial
//! state.
//!
//! The function follows SciPy's `lfilter` (BSD-3-Clause).

use crate::Result;
use dsplib_core::invalid;

/// The result of [`lfilter`].
#[derive(Debug, Clone, PartialEq)]
pub struct TransferFilterOutput {
    /// The filtered signal, as long as the input.
    pub output: Vec<f64>,
    /// The filter state after the last sample. It has one value fewer than the
    /// longer of `b` and `a`.
    pub final_state: Vec<f64>,
}

/// Filters `x` by the transfer function `b`, `a` in transposed direct form II, from
/// `initial_state` or, with `None`, from rest. Matches SciPy's `lfilter` bit for bit.
///
/// With one value in `a`, SciPy sums a long `b` in another order. Rounding then differs.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when:
///
/// * `b` or `a` is empty.
/// * `a[0]` is zero and `a` has more than one coefficient.
/// * `initial_state` does not hold one value fewer than the longer of `b` and
///   `a`.
/// * `a` has one coefficient and `x` is empty.
///
/// # Examples
///
/// ```
/// let filtered = dsplib_filter::lfilter(&[0.5, 0.5], &[1.0], &[2.0, 4.0], None)?;
/// assert_eq!(filtered.output, [1.0, 3.0]);
/// assert_eq!(filtered.final_state, [2.0]);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn lfilter(
    b: &[f64],
    a: &[f64],
    x: &[f64],
    initial_state: Option<&[f64]>,
) -> Result<TransferFilterOutput> {
    if b.is_empty() || a.is_empty() {
        return Err(invalid("b and a each need at least one coefficient"));
    }
    let order = a.len().max(b.len()) - 1;
    let mut state = match initial_state {
        None => vec![0.0; order],
        Some(state) if state.len() == order => state.to_vec(),
        Some(state) => {
            return Err(invalid(format!(
                "the initial state needs {order} values, one fewer than the longer of b \
                 and a, not {}",
                state.len()
            )));
        }
    };
    if a.len() == 1 {
        return feedforward_path(b, a[0], x, &state);
    }
    let first = a[0];
    if first == 0.0 {
        return Err(invalid(
            "the first denominator coefficient must not be zero",
        ));
    }
    let at = |values: &[f64], index: usize| values.get(index).map_or(0.0, |value| value / first);
    let numerator: Vec<f64> = (0..=order).map(|index| at(b, index)).collect();
    let denominator: Vec<f64> = (0..=order).map(|index| at(a, index)).collect();
    let output = x
        .iter()
        .map(|&sample| {
            let value = state[0] + numerator[0] * sample;
            for k in 0..order - 1 {
                state[k] = state[k + 1] + sample * numerator[k + 1] - value * denominator[k + 1];
            }
            state[order - 1] = sample * numerator[order] - value * denominator[order];
            value
        })
        .collect();
    Ok(TransferFilterOutput {
        output,
        final_state: state,
    })
}

/// Filters `x` by `b / first` from `state`: the loop of [`lfilter`] with no
/// feedback terms. Each output adds its products from the last tap to the first.
fn feedforward_path(
    b: &[f64],
    first: f64,
    x: &[f64],
    state: &[f64],
) -> Result<TransferFilterOutput> {
    if x.is_empty() {
        return Err(invalid(
            "a filter with one denominator coefficient needs a sample",
        ));
    }
    let taps: Vec<f64> = b.iter().map(|value| value / first).collect();
    let (lead, later) = (taps[0], &taps[1..]);
    let mut state = state.to_vec();
    let order = state.len();
    let later = &later[..order];
    let output = x
        .iter()
        .map(|&sample| {
            let product = lead * sample;
            let Some(&held) = state.first() else {
                return product;
            };
            for k in 1..order {
                state[k - 1] = state[k] + sample * later[k - 1];
            }
            state[order - 1] = sample * later[order - 1];
            held + product
        })
        .collect();
    Ok(TransferFilterOutput {
        output,
        final_state: state,
    })
}
