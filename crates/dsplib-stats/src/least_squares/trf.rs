// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The Trust Region Reflective method.
//! Adapted from SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

use super::bounds::{coleman_li, in_bounds, step_size_to_bound, strictly_feasible};
use super::dense::{Decomposed, decompose, dot, norm};
use super::jacobian::Problem;
use super::loss::Loss;
use super::lsmr;
use super::matrix::Jacobian;
use super::options::{LeastSquaresFit, LeastSquaresOptions};
use super::scale::{VariableScale, jacobian_scale, starting_scale};
use super::trust_region::{
    check_termination, evaluate_quadratic, intersect_trust_region, minimize_quadratic_1d,
    quadratic_1d, solve_lsq_trust_region,
};

/// What `select_step` reads from the current iterate.
struct StepContext<'a> {
    x: &'a [f64],
    j_h: &'a Jacobian<'a>,
    diag_h: &'a [f64],
    g_h: &'a [f64],
    d: &'a [f64],
    delta: f64,
    lb: &'a [f64],
    ub: &'a [f64],
    theta: f64,
}

/// Returns the best of the bounded step, its reflection off the first bound it meets,
/// and the Cauchy step, with the predicted reduction.
fn select_step(
    context: &StepContext<'_>,
    mut p: Vec<f64>,
    mut p_h: Vec<f64>,
) -> Result<(Vec<f64>, Vec<f64>, f64), &'static str> {
    let StepContext {
        x,
        j_h,
        diag_h,
        g_h,
        d,
        delta,
        lb,
        ub,
        theta,
    } = *context;
    let shifted: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();
    if in_bounds(&shifted, lb, ub) {
        let value = evaluate_quadratic(j_h, g_h, &p_h, diag_h);
        return Ok((p, p_h, -value));
    }
    let (p_stride, hits) = step_size_to_bound(x, &p, lb, ub);
    let mut r_h = p_h.clone();
    for (value, &hit) in r_h.iter_mut().zip(&hits) {
        if hit != 0 {
            *value = -*value;
        }
    }
    let r: Vec<f64> = d.iter().zip(&r_h).map(|(a, b)| a * b).collect();
    p.iter_mut().for_each(|value| *value *= p_stride);
    p_h.iter_mut().for_each(|value| *value *= p_stride);
    let x_on_bound: Vec<f64> = x.iter().zip(&p).map(|(a, b)| a + b).collect();
    let (_, to_tr) = intersect_trust_region(&p_h, &r_h, delta)?;
    let (to_bound, _) = step_size_to_bound(&x_on_bound, &r, lb, ub);
    let r_stride = to_bound.min(to_tr);
    let (r_stride_l, r_stride_u) = if r_stride > 0.0 {
        let upper = if r_stride == to_bound {
            theta * to_bound
        } else {
            to_tr
        };
        ((1.0 - theta) * p_stride / r_stride, upper)
    } else {
        (0.0, -1.0)
    };
    let (r_step, r_h_final, r_value) = if r_stride_l <= r_stride_u {
        let (a, b, c) = quadratic_1d(j_h, g_h, &r_h, diag_h, Some(&p_h));
        let (stride, value) = minimize_quadratic_1d(a, b, r_stride_l, r_stride_u, c);
        let r_h: Vec<f64> = r_h.iter().zip(&p_h).map(|(r, p)| r * stride + p).collect();
        let r: Vec<f64> = r_h.iter().zip(d).map(|(a, b)| a * b).collect();
        (r, r_h, value)
    } else {
        (r, r_h, f64::INFINITY)
    };
    p.iter_mut().for_each(|value| *value *= theta);
    p_h.iter_mut().for_each(|value| *value *= theta);
    let p_value = evaluate_quadratic(j_h, g_h, &p_h, diag_h);
    let mut ag_h: Vec<f64> = g_h.iter().map(|value| -value).collect();
    let mut ag: Vec<f64> = d.iter().zip(&ag_h).map(|(a, b)| a * b).collect();
    let to_tr = delta / norm(&ag_h);
    let (to_bound, _) = step_size_to_bound(x, &ag, lb, ub);
    let ag_stride = if to_bound < to_tr {
        theta * to_bound
    } else {
        to_tr
    };
    let (a, b, _) = quadratic_1d(j_h, g_h, &ag_h, diag_h, None);
    let (ag_stride, ag_value) = minimize_quadratic_1d(a, b, 0.0, ag_stride, 0.0);
    ag_h.iter_mut().for_each(|value| *value *= ag_stride);
    ag.iter_mut().for_each(|value| *value *= ag_stride);
    Ok(if p_value < r_value && p_value < ag_value {
        (p, p_h, -p_value)
    } else if r_value < p_value && r_value < ag_value {
        (r_step, r_h_final, -r_value)
    } else {
        (ag, ag_h, -ag_value)
    })
}

/// The trust-region model of one `trf` iteration.
enum Model {
    Exact(Decomposed),
    Scalar(f64),
    Subspace(lsmr::Subspace),
}

/// Runs Trust Region Reflective, with or without bounds.
pub(super) fn trf<F>(
    problem: &mut Problem<'_, '_, F>,
    loss: Option<&Loss>,
    x0: &[f64],
    options: &LeastSquaresOptions,
) -> Result<LeastSquaresFit, &'static str>
where
    F: FnMut(&[f64], &mut [f64]),
{
    let (lb, ub, m, n) = (problem.lb, problem.ub, problem.m, x0.len());
    let bounded = lb.iter().any(|low| *low != f64::NEG_INFINITY)
        || ub.iter().any(|high| *high != f64::INFINITY);
    let max_nfev = options.max_nfev.unwrap_or(100 * n);
    let mut x = strictly_feasible(x0, lb, ub, 1e-10);
    let start = x.clone();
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
    let mut reg_term = 0.0;
    // Coleman-Li distances, in the variables after `x_scale` where they bind.
    let distances = |x: &[f64], g: &[f64], scale_inv: &[f64], scaled: bool| {
        if !bounded {
            return (vec![1.0; n], vec![0.0; n]);
        }
        let (mut v, dv) = coleman_li(x, g, lb, ub);
        if scaled {
            for index in 0..n {
                if dv[index] != 0.0 {
                    v[index] *= scale_inv[index];
                }
            }
        }
        (v, dv)
    };
    let (v, _) = distances(&x, &g, &scale_inv, true);
    let mut delta = norm(
        &(0..n)
            .map(|index| start[index] * scale_inv[index] / v[index].sqrt())
            .collect::<Vec<f64>>(),
    );
    if delta == 0.0 {
        delta = 1.0;
    }
    let mut alpha = 0.0;
    let mut status: Option<u8> = None;
    let optimality = loop {
        if !cost.is_finite() || !dsplib_core::all_finite(&g) {
            return Err("nonfinite least-squares cost or gradient");
        }
        let (v, dv) = distances(&x, &g, &scale_inv, false);
        let g_norm = g
            .iter()
            .zip(&v)
            .map(|(a, b)| (a * b).abs())
            .fold(0.0, f64::max);
        if g_norm < options.gtol {
            status = Some(1);
        }
        if status.is_some() || nfev == max_nfev {
            break g_norm;
        }
        let (v, _) = distances(&x, &g, &scale_inv, true);
        let d: Vec<f64> = v.iter().zip(&scale).map(|(a, b)| a.sqrt() * b).collect();
        let diag_h: Vec<f64> = (0..n)
            .map(|index| g[index] * dv[index] * scale[index])
            .collect();
        let g_h: Vec<f64> = d.iter().zip(&g).map(|(a, b)| a * b).collect();
        let j_h = j.scaled_columns(&d);
        let model = if let Some(dense) = j_h.exact(options.tr_solver) {
            Model::Exact(decompose(dense, bounded.then_some(diag_h.as_slice()), &f)?)
        } else if n == 1 {
            // In one dimension the trust region is an interval.
            let col = j_h.column(0);
            Model::Scalar(-g_h[0] / (dot(col, col) + diag_h[0]))
        } else {
            let scaled = lsmr::Scaled {
                j_h: &j_h,
                g_h: &g_h,
                diag_h: &diag_h,
                f: &f,
                delta,
                bounded,
            };
            Model::Subspace(lsmr::Subspace::build(
                &scaled,
                &options.lsmr_options(&f_true, &f),
                &mut reg_term,
            )?)
        };
        let theta = 0.995_f64.max(1.0 - g_norm);
        let mut reduction = -1.0;
        let mut accepted: Option<(Vec<f64>, Vec<f64>, f64)> = None;
        while reduction <= 0.0 && nfev < max_nfev {
            let (p_h, next_alpha) = match &model {
                Model::Exact(parts) => solve_lsq_trust_region(n, m, parts, delta, alpha),
                Model::Scalar(step) => (vec![step.clamp(-delta, delta)], alpha),
                Model::Subspace(subspace) => (subspace.step(delta)?, alpha),
            };
            alpha = next_alpha;
            let p: Vec<f64> = d.iter().zip(&p_h).map(|(a, b)| a * b).collect();
            let (step, step_h, predicted) = if bounded {
                let context = StepContext {
                    x: &x,
                    j_h: &j_h,
                    diag_h: &diag_h,
                    g_h: &g_h,
                    d: &d,
                    delta,
                    lb,
                    ub,
                    theta,
                };
                select_step(&context, p, p_h)?
            } else {
                let predicted = -evaluate_quadratic(&j_h, &g_h, &p_h, &diag_h);
                (p, p_h, predicted)
            };
            let target: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            let x_new = if bounded {
                strictly_feasible(&target, lb, ub, 0.0)
            } else {
                target
            };
            let f_new = problem.residuals(&x_new);
            nfev += 1;
            let step_h_norm = norm(&step_h);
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
            let delta_new = if ratio < 0.25 {
                0.25 * step_h_norm
            } else if ratio > 0.75 && step_h_norm > 0.95 * delta {
                2.0 * delta
            } else {
                delta
            };
            status = check_termination(
                reduction,
                cost,
                norm(&step),
                norm(&x),
                ratio,
                options.ftol,
                options.xtol,
            );
            accepted = Some((x_new, f_new, cost_new));
            if status.is_some() {
                break;
            }
            alpha *= delta / delta_new;
            delta = delta_new;
        }
        if reduction > 0.0
            && let Some((x_new, f_new, cost_new)) = accepted
        {
            j = problem.jacobian(&x_new, &f_new)?;
            x = x_new;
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
