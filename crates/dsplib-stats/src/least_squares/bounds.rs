// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Bounds on the variables: active sides, feasible points and distances.
//! Adapted from SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

/// Returns -1 at an active lower bound, 1 at an active upper bound and 0 elsewhere.
fn active_constraints(x: &[f64], lb: &[f64], ub: &[f64], rtol: f64) -> Vec<i8> {
    x.iter()
        .zip(lb.iter().zip(ub))
        .map(|(&value, (&low, &high))| {
            if rtol == 0.0 {
                return if value >= high {
                    1
                } else if value <= low {
                    -1
                } else {
                    0
                };
            }
            let (lower_dist, upper_dist) = (value - low, high - value);
            let lower_threshold = rtol * low.abs().max(1.0);
            let upper_threshold = rtol * high.abs().max(1.0);
            if high.is_finite() && upper_dist <= lower_dist.min(upper_threshold) {
                1
            } else if low.is_finite() && lower_dist <= upper_dist.min(lower_threshold) {
                -1
            } else {
                0
            }
        })
        .collect()
}

/// Moves values on a bound into the allowed interval. With `rstep == 0`, each value
/// moves to the next representable number toward the interior.
pub(super) fn strictly_feasible(x: &[f64], lb: &[f64], ub: &[f64], rstep: f64) -> Vec<f64> {
    let active = active_constraints(x, lb, ub, rstep);
    x.iter()
        .zip(&active)
        .zip(lb.iter().zip(ub))
        .map(|((&value, &side), (&low, &high))| {
            let moved = match (side, rstep == 0.0) {
                (-1, true) => low.next_up(),
                (1, true) => high.next_down(),
                (-1, false) => low + rstep * low.abs().max(1.0),
                (1, false) => high - rstep * high.abs().max(1.0),
                _ => value,
            };
            if moved < low || moved > high {
                0.5 * (low + high)
            } else {
                moved
            }
        })
        .collect()
}

pub(super) fn in_bounds(x: &[f64], lb: &[f64], ub: &[f64]) -> bool {
    x.iter()
        .zip(lb.iter().zip(ub))
        .all(|(&value, (&low, &high))| value >= low && value <= high)
}

/// Returns the least `t >= 0` that puts `x + t s` on a bound, and which components
/// reach it (-1 lower, 1 upper, 0 none).
pub(super) fn step_size_to_bound(x: &[f64], s: &[f64], lb: &[f64], ub: &[f64]) -> (f64, Vec<i8>) {
    let steps: Vec<f64> = x
        .iter()
        .zip(s)
        .zip(lb.iter().zip(ub))
        .map(|((&value, &direction), (&low, &high))| {
            if direction == 0.0 {
                f64::INFINITY
            } else {
                ((low - value) / direction).max((high - value) / direction)
            }
        })
        .collect();
    let least = steps.iter().copied().fold(f64::INFINITY, f64::min);
    let hits = steps
        .iter()
        .zip(s)
        .map(|(&step, &direction)| {
            if step == least && direction != 0.0 {
                if direction > 0.0 { 1 } else { -1 }
            } else {
                0
            }
        })
        .collect();
    (least, hits)
}

/// Returns the Coleman-Li distances to the bound the gradient points away from, and
/// their derivatives.
pub(super) fn coleman_li(x: &[f64], g: &[f64], lb: &[f64], ub: &[f64]) -> (Vec<f64>, Vec<f64>) {
    x.iter()
        .zip(g)
        .zip(lb.iter().zip(ub))
        .map(|((&value, &gradient), (&low, &high))| {
            if gradient > 0.0 && low.is_finite() {
                (value - low, 1.0)
            } else if gradient < 0.0 && high.is_finite() {
                (high - value, -1.0)
            } else {
                (1.0, 0.0)
            }
        })
        .unzip()
}
