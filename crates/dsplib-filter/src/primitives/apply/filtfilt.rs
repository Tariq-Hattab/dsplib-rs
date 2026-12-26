// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Filters forward and backward with numerator coefficients `b` and denominator coefficients `a`.
//!
//! The function follows SciPy's `filtfilt` (BSD-3-Clause).

use faer::Mat;
use serde::{Deserialize, Serialize};

use crate::Result;
use crate::primitives::apply::iir::gustafsson::{pseudoinverse, solve};
use crate::primitives::apply::lfilter::lfilter;
use crate::primitives::transients::initial_conditions::lfilter_zi;
use crate::primitives::transients::padding::{PadMode, pad_into};
use dsplib_core::invalid;

/// How [`filtfilt()`] extends the signal before filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FiltfiltPadding {
    /// Point reflection about each end sample. The default.
    Odd,
    /// Mirror reflection without repeating the end sample.
    Even,
    /// The end sample repeated.
    Constant,
    /// No extension.
    None,
}

/// How [`filtfilt()`] chooses the initial state of each pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum FiltfiltMethod {
    /// Extends the signal, then starts each pass from the steady state of its
    /// first sample.
    Pad {
        /// The extension.
        padding: FiltfiltPadding,
        /// Samples added at each end. `None` adds three times the longer of `b`
        /// and `a`.
        pad_samples: Option<usize>,
    },
    /// Uses Gustafsson's initial states, for which both pass orders agree.
    Gustafsson {
        /// Samples of the impulse response used at each end. `None`, or a
        /// signal no longer than twice this count, uses the whole signal.
        impulse_samples: Option<usize>,
    },
}

impl Default for FiltfiltMethod {
    /// Odd extension with the default pad length.
    fn default() -> Self {
        Self::Pad {
            padding: FiltfiltPadding::Odd,
            pad_samples: None,
        }
    }
}

/// Filters `x` forward, then backward, by the transfer function `b`, `a`.
///
/// The result has zero phase and the squared magnitude of the filter. Matches
/// SciPy's `filtfilt`.
///
/// # Errors
///
/// Returns the errors of [`lfilter`] and of [`lfilter_zi`]. With
/// [`FiltfiltMethod::Pad`] it also returns
/// [`crate::DspError::Invalid`] when `x` is not longer than the pad.
/// With [`FiltfiltMethod::Gustafsson`] it returns that error for an empty `x`,
/// and [`crate::DspError::Kernel`] when the least-squares solve fails.
///
/// # Examples
///
/// ```
/// use dsplib_filter::{FiltfiltMethod, filtfilt};
/// let x = [1.0; 16];
/// let y = filtfilt(&[0.2], &[1.0, -0.8], &x, &FiltfiltMethod::default())?;
/// assert!(y.iter().all(|value| (value - 1.0).abs() < 1e-12));
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn filtfilt(b: &[f64], a: &[f64], x: &[f64], method: &FiltfiltMethod) -> Result<Vec<f64>> {
    match *method {
        FiltfiltMethod::Pad {
            padding,
            pad_samples,
        } => filtfilt_pad(b, a, x, padding, pad_samples),
        FiltfiltMethod::Gustafsson { impulse_samples } => {
            filtfilt_gustafsson(b, a, x, impulse_samples)
        }
    }
}

fn filtfilt_pad(
    b: &[f64],
    a: &[f64],
    x: &[f64],
    padding: FiltfiltPadding,
    pad_samples: Option<usize>,
) -> Result<Vec<f64>> {
    if b.is_empty() || a.is_empty() {
        return Err(invalid("b and a each need at least one coefficient"));
    }
    let edge = match padding {
        FiltfiltPadding::None => 0,
        _ => pad_samples.unwrap_or(3 * a.len().max(b.len())),
    };
    if x.len() <= edge {
        return Err(invalid(format!(
            "the input must be longer than the pad length of {edge} samples"
        )));
    }
    let mode = match padding {
        FiltfiltPadding::Odd | FiltfiltPadding::None => PadMode::ReflectLimited,
        FiltfiltPadding::Even => PadMode::ReflectEven,
        FiltfiltPadding::Constant => PadMode::Edge,
    };
    let mut extended = Vec::with_capacity(x.len() + 2 * edge);
    pad_into(x, edge, edge, mode, &mut extended);
    let steady = lfilter_zi(b, a)?;
    let start: Vec<f64> = steady.iter().map(|value| value * extended[0]).collect();
    let mut forward = lfilter(b, a, &extended, Some(&start))?.output;
    forward.reverse();
    let start: Vec<f64> = steady.iter().map(|value| value * forward[0]).collect();
    let mut both = lfilter(b, a, &forward, Some(&start))?.output;
    both.reverse();
    both.truncate(both.len() - edge);
    both.drain(..edge);
    Ok(both)
}

/// Returns `values` in reverse order.
fn reversed(values: &[f64]) -> Vec<f64> {
    values.iter().rev().copied().collect()
}

/// Filters forward and backward with Gustafsson's initial states. The matrices
/// `O`, `S`, `M` and `W` follow Gustafsson (1996).
fn filtfilt_gustafsson(
    b: &[f64],
    a: &[f64],
    x: &[f64],
    impulse_samples: Option<usize>,
) -> Result<Vec<f64>> {
    if b.is_empty() || a.is_empty() {
        return Err(invalid("b and a each need at least one coefficient"));
    }
    if x.is_empty() {
        return Err(invalid("Gustafsson's method needs at least one sample"));
    }
    let order = a.len().max(b.len()) - 1;
    if order == 0 {
        let scale = (b[0] / a[0]).powi(2);
        return Ok(x.iter().map(|value| scale * value).collect());
    }
    let n = x.len();
    let rows = match impulse_samples {
        Some(samples) if n > samples.saturating_mul(2) => samples,
        _ => n,
    };
    let rest = |signal: &[f64]| lfilter(b, a, signal, None).map(|filtered| filtered.output);
    let forward = rest(x)?;
    let mut forward_backward = reversed(&rest(&reversed(&forward))?);
    let backward = reversed(&rest(&reversed(x))?);
    let backward_forward = rest(&backward)?;
    if rows == 0 {
        return Ok(forward_backward);
    }

    // `O` holds the zero-input response from each unit state. Each column is
    // the first one, delayed. `S` holds each column of `O`, reversed and then
    // filtered from rest.
    let mut unit = vec![0.0; order];
    unit[0] = 1.0;
    let first = lfilter(b, a, &vec![0.0; rows], Some(&unit))?.output;
    let observed = Mat::from_fn(rows, order, |row, column| {
        if row >= column {
            first[row - column]
        } else {
            0.0
        }
    });
    let mut refiltered = Mat::zeros(rows, order);
    for column in 0..order {
        let reversed_column: Vec<f64> = (0..rows)
            .map(|row| observed[(rows - 1 - row, column)])
            .collect();
        for (row, value) in rest(&reversed_column)?.into_iter().enumerate() {
            refiltered[(row, column)] = value;
        }
    }
    let reversed_rows =
        |matrix: &Mat<f64>, row: usize, column: usize| matrix[(rows - 1 - row, column)];
    let whole = rows == n;
    let system_rows = if whole { rows } else { 2 * rows };
    // `M` is the least-squares system. `W` maps the states onto the output.
    let mut system = Mat::zeros(system_rows, 2 * order);
    let mut weights = Mat::zeros(system_rows, 2 * order);
    let end_offset = if whole { 0 } else { rows };
    for row in 0..rows {
        for column in 0..order {
            system[(row, column)] =
                reversed_rows(&refiltered, row, column) - observed[(row, column)];
            weights[(row, column)] = reversed_rows(&refiltered, row, column);
            system[(end_offset + row, order + column)] =
                reversed_rows(&observed, row, column) - refiltered[(row, column)];
            weights[(end_offset + row, order + column)] = reversed_rows(&observed, row, column);
        }
    }
    let delta: Vec<f64> = if whole {
        backward_forward
            .iter()
            .zip(&forward_backward)
            .map(|(bf, fb)| bf - fb)
            .collect()
    } else {
        (0..rows)
            .chain(n - rows..n)
            .map(|index| backward_forward[index] - forward_backward[index])
            .collect()
    };
    let states = solve(&pseudoinverse(&system)?, &delta);
    let correction: Vec<f64> = (0..system_rows)
        .map(|row| {
            (0..2 * order)
                .map(|column| weights[(row, column)] * states[column])
                .sum()
        })
        .collect();
    if whole {
        for (value, add) in forward_backward.iter_mut().zip(&correction) {
            *value += add;
        }
    } else {
        for (value, add) in forward_backward[..rows].iter_mut().zip(&correction[..rows]) {
            *value += add;
        }
        for (value, add) in forward_backward[n - rows..]
            .iter_mut()
            .zip(&correction[rows..])
        {
            *value += add;
        }
    }
    Ok(forward_backward)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_impulse_length_uses_the_whole_signal() {
        let run = |impulse_samples| {
            let method = FiltfiltMethod::Gustafsson { impulse_samples };
            filtfilt(&[0.5], &[1.0, -0.5], &[1.0, 2.0, 3.0, 4.0], &method).unwrap()
        };
        assert_eq!(run(Some(usize::MAX)), run(None));
    }
}
