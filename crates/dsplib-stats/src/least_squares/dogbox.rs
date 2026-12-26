// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Dogleg steps in rectangular trust regions (Voglis and Lagaris 2004).
//! Adapted from SciPy 1.17.1 `optimize/_lsq/dogbox.py` (BSD-3-Clause).

use super::bounds::{in_bounds, step_size_to_bound};
use super::dense::{Dense, decompose, dot, norm};
use super::jacobian::Problem;
use super::loss::Loss;
use super::lsmr::lsmr;
use super::options::{LeastSquaresFit, LeastSquaresOptions};
use super::scale::{VariableScale, jacobian_scale, starting_scale};
use super::trust_region::{
    check_termination, evaluate_quadratic, minimize_quadratic_1d, quadratic_1d,
};

fn largest(values: impl Iterator<Item = f64>) -> f64 {
    values.fold(0.0, |most, value| most.max(value.abs()))
}

/// Returns the least-squares solution of `j x = -f` with the least norm. Singular values
/// under machine epsilon of the largest are dropped.
fn gauss_newton(j: &Dense, f: &[f64]) -> Result<Vec<f64>, &'static str> {
    let parts = decompose(j, None, f)?;
    let floor = f64::EPSILON * parts.s.iter().copied().fold(0.0, f64::max);
    let weights: Vec<f64> = parts
        .uf
        .iter()
        .zip(&parts.s)
        .map(|(u, s)| if *s > floor { u / s } else { 0.0 })
        .collect();
    let mut step = parts.v.times(&weights);
    step.iter_mut().for_each(|value| *value = -*value);
    Ok(step)
}

/// The trial point, its residuals and its cost.
struct Trial {
    x: Vec<f64>,
    f: Vec<f64>,
    cost: f64,
}

/// Inputs to `dogleg_step` for variables that can still move.
struct Free<'a> {
    x: &'a [f64],
    newton: &'a [f64],
    g: &'a [f64],
    lb: &'a [f64],
    ub: &'a [f64],
}

/// Returns the step, the bound each variable lands on (-1 lower, 1 upper, 0 none), and
/// whether the step met the trust region's edge.
fn dogleg_step(free: &Free<'_>, a: f64, b: f64, tr_bounds: &[f64]) -> (Vec<f64>, Vec<i8>, bool) {
    let count = free.x.len();
    let lb_centered: Vec<f64> = (0..count).map(|i| free.lb[i] - free.x[i]).collect();
    let ub_centered: Vec<f64> = (0..count).map(|i| free.ub[i] - free.x[i]).collect();
    let lb_total: Vec<f64> = (0..count)
        .map(|i| lb_centered[i].max(-tr_bounds[i]))
        .collect();
    let ub_total: Vec<f64> = (0..count)
        .map(|i| ub_centered[i].min(tr_bounds[i]))
        .collect();
    if in_bounds(free.newton, &lb_total, &ub_total) {
        return (free.newton.to_vec(), vec![0; count], false);
    }
    let origin = vec![0.0; count];
    let anti: Vec<f64> = free.g.iter().map(|value| -value).collect();
    let (to_bounds, _) = step_size_to_bound(&origin, &anti, &lb_total, &ub_total);
    let (stride, _) = minimize_quadratic_1d(a, b, 0.0, to_bounds, 0.0);
    let cauchy: Vec<f64> = free.g.iter().map(|value| -stride * value).collect();
    let difference: Vec<f64> = free
        .newton
        .iter()
        .zip(&cauchy)
        .map(|(a, b)| a - b)
        .collect();
    let (size, hits) = step_size_to_bound(&cauchy, &difference, &lb_total, &ub_total);
    let mut bound_hits = vec![0_i8; count];
    let mut tr_hit = false;
    for i in 0..count {
        if hits[i] < 0 {
            if lb_total[i] == lb_centered[i] {
                bound_hits[i] = -1;
            }
            tr_hit |= lb_total[i] == -tr_bounds[i];
        } else if hits[i] > 0 {
            if ub_total[i] == ub_centered[i] {
                bound_hits[i] = 1;
            }
            tr_hit |= ub_total[i] == tr_bounds[i];
        }
    }
    let step = cauchy
        .iter()
        .zip(&difference)
        .map(|(a, b)| a + size * b)
        .collect();
    (step, bound_hits, tr_hit)
}

/// Runs the dogbox solver from `x0`.
pub(super) fn run<F>(
    problem: &mut Problem<'_, '_, F>,
    loss: Option<&Loss>,
    x0: &[f64],
    options: &LeastSquaresOptions,
) -> Result<LeastSquaresFit, &'static str>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let (lb, ub, m, n) = (problem.lb, problem.ub, problem.m, x0.len());
    let max_nfev = options.max_nfev.unwrap_or(100 * n);
    let mut x = x0.to_vec();
    let mut f_true = problem.residuals(&x);
    if !f_true.iter().all(|value| value.is_finite()) {
        return Err("the residuals are not finite at the start");
    }
    let mut j = problem.jacobian(&x, &f_true)?;
    let mut nfev = 1;
    let mut f = f_true.clone();
    let mut cost = match loss {
        Some(loss) => loss.weigh(&mut j, &mut f)?,
        None => 0.5 * dot(&f, &f),
    };
    let mut g = j.transpose_times(&f);
    let follows_jacobian = options.x_scale == VariableScale::Jacobian;
    let (mut scale, mut scale_inv) = starting_scale(&options.x_scale, &j);
    let mut delta = largest(x0.iter().zip(&scale_inv).map(|(a, b)| a * b));
    if delta == 0.0 {
        delta = 1.0;
    }
    let zeros = vec![0.0; n];
    let mut status: Option<u8> = None;
    let optimality = loop {
        if !cost.is_finite() || !dsplib_core::all_finite(&g) {
            return Err("nonfinite least-squares cost or gradient");
        }
        // An unclipped Newton step can also land exactly on a bound.
        let active: Vec<bool> = (0..n)
            .map(|i| (x[i] == ub[i] && g[i] < 0.0) || (x[i] == lb[i] && g[i] > 0.0))
            .collect();
        for i in 0..n {
            if active[i] {
                g[i] = 0.0;
            }
        }
        let g_norm = largest(g.iter().copied());
        if g_norm < options.gtol {
            status = Some(1);
        }
        if status.is_some() || nfev == max_nfev {
            break g_norm;
        }
        let free: Vec<usize> = (0..n).filter(|&i| !active[i]).collect();
        let pick = |values: &[f64]| -> Vec<f64> { free.iter().map(|&i| values[i]).collect() };
        let (x_free, lb_free, ub_free, g_free) = (pick(&x), pick(lb), pick(ub), pick(&g));
        let newton = if let Some(dense) = j.exact(options.tr_solver) {
            let j_free = Dense {
                rows: m,
                cols: free.len(),
                values: free
                    .iter()
                    .flat_map(|&col| dense.column(col).iter().copied())
                    .collect(),
            };
            gauss_newton(&j_free, &f)?
        } else {
            // Only the transpose product zeroes the active variables.
            let solution = lsmr(
                |v| {
                    let scaled: Vec<f64> = v.iter().zip(&scale).map(|(a, b)| a * b).collect();
                    j.times(&scaled)
                },
                |y| {
                    let mut out = j.transpose_times(y);
                    for i in 0..n {
                        out[i] = if active[i] { 0.0 } else { scale[i] * out[i] };
                    }
                    out
                },
                (m, n),
                &f,
                options.tr_options.damp,
                &options.lsmr_options(&f_true, &f),
            );
            free.iter().map(|&i| -solution[i] * scale[i]).collect()
        };
        let anti: Vec<f64> = g.iter().map(|value| -value).collect();
        let (a, b, _) = quadratic_1d(&j, &g, &anti, &zeros, None);
        let context = Free {
            x: &x_free,
            newton: &newton,
            g: &g_free,
            lb: &lb_free,
            ub: &ub_free,
        };
        let mut reduction = -1.0;
        let mut accepted: Option<Trial> = None;
        while reduction <= 0.0 && nfev < max_nfev {
            let tr_bounds: Vec<f64> = free.iter().map(|&i| delta * scale[i]).collect();
            let (step_free, hits, tr_hit) = dogleg_step(&context, a, b, &tr_bounds);
            let mut step = vec![0.0; n];
            for (&i, value) in free.iter().zip(&step_free) {
                step[i] = *value;
            }
            let predicted = -evaluate_quadratic(&j, &g, &step, &zeros);
            let mut x_new: Vec<f64> = (0..n)
                .map(|i| (x[i] + step[i]).max(lb[i]).min(ub[i]))
                .collect();
            // Evaluate the same point that will seed the next Jacobian.
            for (&i, &hit) in free.iter().zip(&hits) {
                match hit {
                    -1 => x_new[i] = lb[i],
                    1 => x_new[i] = ub[i],
                    _ => {}
                }
            }
            let f_new = problem.residuals(&x_new);
            nfev += 1;
            let step_h_norm = largest(step.iter().zip(&scale_inv).map(|(a, b)| a * b));
            if !f_new.iter().all(|value| value.is_finite()) {
                delta = 0.25 * step_h_norm;
                continue;
            }
            let cost_new = match loss {
                Some(loss) => loss.cost(&f_new)?,
                None => 0.5 * dot(&f_new, &f_new),
            };
            reduction = cost - cost_new;
            let ratio = if predicted > 0.0 {
                reduction / predicted
            } else if predicted == 0.0 && reduction == 0.0 {
                1.0
            } else {
                0.0
            };
            if ratio < 0.25 {
                delta = 0.25 * step_h_norm;
            } else if ratio > 0.75 && tr_hit {
                delta *= 2.0;
            }
            status = check_termination(
                reduction,
                cost,
                norm(&step),
                norm(&x),
                ratio,
                options.ftol,
                options.xtol,
            );
            accepted = Some(Trial {
                x: x_new,
                f: f_new,
                cost: cost_new,
            });
            if status.is_some() {
                break;
            }
        }
        if reduction > 0.0
            && let Some(Trial {
                x: x_new,
                f: f_new,
                cost: cost_new,
            }) = accepted
        {
            x = x_new;
            j = problem.jacobian(&x, &f_new)?;
            f.clone_from(&f_new);
            f_true = f_new;
            cost = cost_new;
            if let Some(loss) = loss {
                loss.weigh(&mut j, &mut f)?;
            }
            g = j.transpose_times(&f);
            if follows_jacobian {
                (scale, scale_inv) = jacobian_scale(&j, Some(&scale_inv));
            }
        }
    };
    Ok(LeastSquaresFit {
        x,
        cost,
        residuals: f_true,
        optimality,
        evaluations: nfev,
        status: status.unwrap_or(0),
    })
}
