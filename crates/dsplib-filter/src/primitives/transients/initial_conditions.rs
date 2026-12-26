// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Filter states to start from: the steady state of a unit step, and the state after given
//! inputs and outputs.
//!
//! The functions match SciPy's `lfilter_zi`, `sosfilt_zi` and `lfiltic`.

use crate::Result;
use dsplib_core::invalid;
use dsplib_utils::blocked_pairwise_sum;

/// Computes the steady state of the transposed direct form II filter `b`, `a` for a
/// unit step. SciPy's `lfilter_zi` can differ in the last bits.
///
/// Drop leading zeros in `a`, then divide both `b` and `a` by the first nonzero value in `a`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when `b` is empty, when every value of
/// `a` is zero, or when a coefficient is not finite. Returns the same error when
/// the coefficients of `a` sum to zero. Such a filter has no steady state.
///
/// # Examples
///
/// ```
/// let zi = dsplib_filter::lfilter_zi(&[0.3], &[1.0, -0.7])?;
/// assert!((zi[0] - 0.7).abs() < 1e-15);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn lfilter_zi(b: &[f64], a: &[f64]) -> Result<Vec<f64>> {
    if b.is_empty() {
        return Err(invalid("the numerator needs at least one coefficient"));
    }
    if !b.iter().chain(a).all(|value| value.is_finite()) {
        return Err(invalid("filter coefficients must be finite"));
    }
    let first = a
        .iter()
        .position(|&value| value != 0.0)
        .ok_or_else(|| invalid("there must be at least one nonzero denominator coefficient"))?;
    let a = &a[first..];
    let n = a.len().max(b.len());
    let at = |values: &[f64], index: usize| values.get(index).map_or(0.0, |value| value / a[0]);
    let b0 = at(b, 0);
    let a_sum: f64 = (0..n).map(|index| at(a, index)).sum();
    if a_sum == 0.0 {
        return Err(invalid(
            "the denominator coefficients sum to zero, so there is no steady state",
        ));
    }
    let head = (1..n)
        .map(|index| at(b, index) - at(a, index) * b0)
        .sum::<f64>()
        / a_sum;
    let mut a_running = 1.0;
    let mut c_running = 0.0;
    let zi = (0..n - 1)
        .map(|k| {
            if k == 0 {
                return head;
            }
            a_running += at(a, k);
            c_running += at(b, k) - at(a, k) * b0;
            a_running * head - c_running
        })
        .collect();
    Ok(zi)
}

/// Computes the steady state of second-order sections for a unit step. A row is
/// `[b0, b1, b2, a0, a1, a2]`. Matches SciPy's `sosfilt_zi`.
///
/// The gain of the earlier sections at zero frequency scales each [`lfilter_zi`].
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when `sections` is empty, and the
/// errors of [`lfilter_zi`] for a section.
///
/// # Examples
///
/// ```
/// let zi = dsplib_filter::sosfilt_zi(&[[0.3, 0.0, 0.0, 1.0, -0.7, 0.0]])?;
/// assert!((zi[0][0] - 0.7).abs() < 1e-15);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn sosfilt_zi(sections: &[[f64; 6]]) -> Result<Vec<[f64; 2]>> {
    if sections.is_empty() {
        return Err(invalid("the cascade needs at least one section"));
    }
    let mut scale = 1.0;
    let mut states = Vec::with_capacity(sections.len());
    for row in sections {
        let (b, a) = row.split_at(3);
        let zi = lfilter_zi(b, a)?;
        states.push([scale * zi[0], scale * zi[1]]);
        scale *= b.iter().sum::<f64>() / a.iter().sum::<f64>();
    }
    Ok(states)
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-SnippetCopyrightText: 2003 SciPy Developers
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
/// Computes the [`lfilter`](crate::lfilter) state that continues a filter with past outputs `y`
/// and past inputs `x`. Both are newest first.
///
/// The result matches SciPy's `lfiltic` bit for bit.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when `a` is empty, or when `a[0]` is
/// zero.
///
/// # Examples
///
/// ```
/// let state = dsplib_filter::lfiltic(&[1.0], &[1.0, -0.5], &[2.0], &[])?;
/// assert_eq!(state, [1.0]);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn lfiltic(b: &[f64], a: &[f64], y: &[f64], x: &[f64]) -> Result<Vec<f64>> {
    if a.is_empty() {
        return Err(invalid(
            "there must be at least one denominator coefficient",
        ));
    }
    let outputs = a.len() - 1;
    let inputs = b.len().saturating_sub(1);
    let past = |values: &[f64], index: usize| values.get(index).copied().unwrap_or(0.0);
    let mut state = vec![0.0; outputs.max(inputs)];
    for (m, slot) in state.iter_mut().enumerate().take(inputs) {
        let products: Vec<f64> = (0..inputs - m).map(|k| b[m + 1 + k] * past(x, k)).collect();
        *slot = blocked_pairwise_sum(&products);
    }
    for (m, slot) in state.iter_mut().enumerate().take(outputs) {
        let products: Vec<f64> = (0..outputs - m)
            .map(|k| a[m + 1 + k] * past(y, k))
            .collect();
        *slot -= blocked_pairwise_sum(&products);
    }
    if a[0] != 1.0 {
        if a[0] == 0.0 {
            return Err(invalid(
                "the first denominator coefficient must not be zero",
            ));
        }
        for value in &mut state {
            *value /= a[0];
        }
    }
    Ok(state)
}
// SPDX-SnippetEnd
