// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Initial states for forward-backward filtering that make both pass orders agree, by the
//! method of F. Gustafsson, IEEE Transactions on Signal Processing 44(4), 1996. Based on
//! SciPy's `_filtfilt_gust` (BSD-3-Clause).

use std::sync::atomic::AtomicBool;

use faer::Mat;

use crate::primitives::apply::iir::kernel::{Cascade, Start, all_finite};
use crate::primitives::apply::iir::plan::correction_rows;
use crate::primitives::apply::iir::storage::LaneStore;
use crate::{DspError, Result};
use dsplib_core::execution::cancelled;

/// The two response matrices of F. Gustafsson, "Determining the initial states in
/// forward-backward filtering", 1996. They are row-major, `rows` by `states`, with two
/// states per section.
struct Responses {
    /// The matrix `O`: the zero-input response from each unit state.
    observed: Vec<f64>,
    /// The matrix `S`: each column of `O`, time-reversed, then filtered from rest.
    refiltered: Vec<f64>,
    rows: usize,
    states: usize,
}

impl Responses {
    fn new(sections: &[[f64; 6]], rows: usize) -> Result<Self> {
        let states = 2 * sections.len();
        let mut observed = vec![0.0; rows * states];
        let mut refiltered = vec![0.0; rows * states];
        let mut cascade = Cascade::new(sections, 1)?;
        let mut unit = vec![0.0; states];
        let mut column = vec![0.0; rows];
        for state in 0..states {
            unit.fill(0.0);
            unit[state] = 1.0;
            column.fill(0.0);
            cascade.begin(Start::States(&unit))?;
            cascade.process(&mut column, false)?;
            for (row, value) in column.iter().enumerate() {
                observed[row * states + state] = *value;
            }
            column.reverse();
            cascade.begin(Start::Rest)?;
            cascade.process(&mut column, false)?;
            for (row, value) in column.iter().enumerate() {
                refiltered[row * states + state] = *value;
            }
        }
        Ok(Self {
            observed,
            refiltered,
            rows,
            states,
        })
    }

    fn observed(&self, row: usize, state: usize) -> f64 {
        self.observed[row * self.states + state]
    }

    fn refiltered(&self, row: usize, state: usize) -> f64 {
        self.refiltered[row * self.states + state]
    }

    /// The start block `S^R - O`, which multiplies the forward state.
    fn start_block(&self, row: usize, state: usize) -> f64 {
        self.refiltered(self.rows - 1 - row, state) - self.observed(row, state)
    }

    /// The end block `O^R - S`, which multiplies the backward state.
    fn end_block(&self, row: usize, state: usize) -> f64 {
        self.observed(self.rows - 1 - row, state) - self.refiltered(row, state)
    }
}

pub(crate) fn pseudoinverse(matrix: &Mat<f64>) -> Result<Mat<f64>> {
    Ok(matrix
        .thin_svd()
        .map_err(|error| DspError::Kernel(format!("Gustafsson least squares failed: {error:?}")))?
        .pseudoinverse())
}

/// Multiplies `inverse` by `delta`.
pub(crate) fn solve(inverse: &Mat<f64>, delta: &[f64]) -> Vec<f64> {
    (0..inverse.nrows())
        .map(|row| {
            delta
                .iter()
                .enumerate()
                .map(|(column, value)| inverse[(row, column)] * value)
                .sum()
        })
        .collect()
}

/// Corrects each lane of `forward_backward` with Gustafsson's initial states. They
/// follow from its mismatch to `backward_forward`. Both ran from rest without padding.
///
/// [`correction_rows`] gives the number of samples at each end that take part.
pub(crate) fn correct(
    sections: &[[f64; 6]],
    forward_backward: &mut LaneStore,
    backward_forward: &mut LaneStore,
    lanes: usize,
    samples: usize,
    impulse_samples: Option<usize>,
    cancel: &AtomicBool,
) -> Result<()> {
    let rows = correction_rows(samples, impulse_samples);
    let responses = Responses::new(sections, rows)?;
    let states = responses.states;
    let whole = rows == samples;
    // For the whole segment, solve for both initial states together. For two shorter ends, the
    // system is block diagonal, so solve for each end separately.
    let inverses = if whole {
        vec![pseudoinverse(&Mat::from_fn(
            rows,
            2 * states,
            |row, column| {
                if column < states {
                    responses.start_block(row, column)
                } else {
                    responses.end_block(row, column - states)
                }
            },
        ))?]
    } else {
        vec![
            pseudoinverse(&Mat::from_fn(rows, states, |row, column| {
                responses.start_block(row, column)
            }))?,
            pseudoinverse(&Mat::from_fn(rows, states, |row, column| {
                responses.end_block(row, column)
            }))?,
        ]
    };
    let end_start = samples - rows;
    let mut head = vec![0.0; rows];
    let mut tail = vec![0.0; rows];
    let mut other = vec![0.0; rows];
    for lane in 0..lanes {
        cancelled(cancel)?;
        // The mismatch between the two orders at each end.
        forward_backward.read(lane, 0, &mut head)?;
        backward_forward.read(lane, 0, &mut other)?;
        let mut delta: Vec<f64> = other.iter().zip(&head).map(|(b, a)| b - a).collect();
        let (forward, backward) = if whole {
            let both = solve(&inverses[0], &delta);
            (both[..states].to_vec(), both[states..].to_vec())
        } else {
            forward_backward.read(lane, end_start, &mut tail)?;
            backward_forward.read(lane, end_start, &mut other)?;
            let start_delta = solve(&inverses[0], &delta);
            delta.clear();
            delta.extend(other.iter().zip(&tail).map(|(b, a)| b - a));
            (start_delta, solve(&inverses[1], &delta))
        };
        if !all_finite(&forward) || !all_finite(&backward) {
            return Err(DspError::NonFinite("Gustafsson initial states"));
        }
        // Equation (7) of the paper: add `S^R x0` at the start and `O^R x1` at the end.
        let start_term = |row: usize| -> f64 {
            (0..states)
                .map(|state| responses.refiltered(rows - 1 - row, state) * forward[state])
                .sum()
        };
        let end_term = |row: usize| -> f64 {
            (0..states)
                .map(|state| responses.observed(rows - 1 - row, state) * backward[state])
                .sum()
        };
        if whole {
            for (row, value) in head.iter_mut().enumerate() {
                *value += start_term(row) + end_term(row);
            }
            forward_backward.write(lane, 0, &head)?;
        } else {
            for (row, value) in head.iter_mut().enumerate() {
                *value += start_term(row);
            }
            for (row, value) in tail.iter_mut().enumerate() {
                *value += end_term(row);
            }
            forward_backward.write(lane, 0, &head)?;
            forward_backward.write(lane, end_start, &tail)?;
        }
    }
    Ok(())
}
