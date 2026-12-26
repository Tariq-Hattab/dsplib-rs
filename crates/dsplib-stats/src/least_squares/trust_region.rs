// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The quadratic model of the cost, steps inside a trust region and the stopping test.
//! Adapted from SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

use super::dense::{Decomposed, dot, norm};
use super::matrix::Jacobian;

/// Returns the roots `t` of `||x + t s|| = delta`, lower first.
pub(super) fn intersect_trust_region(
    x: &[f64],
    s: &[f64],
    delta: f64,
) -> Result<(f64, f64), &'static str> {
    let a = dot(s, s);
    if a == 0.0 {
        return Err("a reflected direction is zero");
    }
    let b = dot(x, s);
    let c = dot(x, x) - delta * delta;
    if c > 0.0 {
        return Err("a step left the trust region");
    }
    let d = (b * b - a * c).sqrt();
    let q = -(b + d.copysign(b));
    let (t1, t2) = (q / a, c / q);
    Ok(if t1 < t2 { (t1, t2) } else { (t2, t1) })
}

/// Returns the coefficients of `a t^2 + b t + c`, the model along `s` from `s0`.
pub(super) fn quadratic_1d(
    j: &Jacobian<'_>,
    g: &[f64],
    s: &[f64],
    diag: &[f64],
    s0: Option<&[f64]>,
) -> (f64, f64, f64) {
    let v = j.times(s);
    let scaled: Vec<f64> = s.iter().zip(diag).map(|(a, b)| a * b).collect();
    let a = 0.5 * (dot(&v, &v) + dot(&scaled, s));
    let mut b = dot(g, s);
    let mut c = 0.0;
    if let Some(s0) = s0 {
        let u = j.times(s0);
        b += dot(&u, &v);
        c = 0.5 * dot(&u, &u) + dot(g, s0);
        let s0_diag: Vec<f64> = s0.iter().zip(diag).map(|(a, b)| a * b).collect();
        b += dot(&s0_diag, s);
        c += 0.5 * dot(&s0_diag, s0);
    }
    (a, b, c)
}

/// Finds the least value of `t (a t + b) + c` on `[low, high]`.
pub(super) fn minimize_quadratic_1d(a: f64, b: f64, low: f64, high: f64, c: f64) -> (f64, f64) {
    let mut candidates = vec![low, high];
    if a != 0.0 {
        let extremum = -0.5 * b / a;
        if low < extremum && extremum < high {
            candidates.push(extremum);
        }
    }
    candidates
        .into_iter()
        .map(|t| (t, t * (a * t + b) + c))
        .fold((f64::NAN, f64::INFINITY), |best, next| {
            if next.1 < best.1 || best.0.is_nan() {
                next
            } else {
                best
            }
        })
}

/// Evaluates `0.5 s'(J'J + diag)s + g's`.
pub(super) fn evaluate_quadratic(j: &Jacobian<'_>, g: &[f64], s: &[f64], diag: &[f64]) -> f64 {
    let js = j.times(s);
    let q = dot(&js, &js) + s.iter().zip(diag).map(|(a, b)| a * b * a).sum::<f64>();
    0.5 * q + dot(s, g)
}

/// Returns More's Levenberg-Marquardt step of norm at most `delta`, and the parameter
/// `alpha` it took. `m` is the residual count.
pub(super) fn solve_lsq_trust_region(
    n: usize,
    m: usize,
    parts: &Decomposed,
    delta: f64,
    initial_alpha: f64,
) -> (Vec<f64>, f64) {
    let (uf, s) = (&parts.uf, &parts.s);
    let suf: Vec<f64> = s.iter().zip(uf).map(|(a, b)| a * b).collect();
    let largest = s.iter().copied().fold(0.0, f64::max);
    let smallest = s.iter().copied().fold(f64::INFINITY, f64::min);
    let full_rank = m >= n && smallest > f64::EPSILON * m as f64 * largest;
    let step_for = |weights: &[f64]| -> Vec<f64> {
        let mut p = parts.v.times(weights);
        p.iter_mut().for_each(|value| *value = -*value);
        p
    };
    if full_rank {
        let weights: Vec<f64> = uf.iter().zip(s).map(|(u, s)| u / s).collect();
        let p = step_for(&weights);
        if norm(&p) <= delta {
            return (p, 0.0);
        }
    }
    let phi_and_derivative = |alpha: f64| -> (f64, f64) {
        let mut squares = 0.0;
        let mut cubes = 0.0;
        for (value, singular) in suf.iter().zip(s) {
            let denominator = singular * singular + alpha;
            squares += (value / denominator).powi(2);
            cubes += value * value / denominator.powi(3);
        }
        let p_norm = squares.sqrt();
        (p_norm - delta, -cubes / p_norm)
    };
    let mut alpha_upper = norm(&suf) / delta;
    let mut alpha_lower = if full_rank {
        let (phi, phi_prime) = phi_and_derivative(0.0);
        -phi / phi_prime
    } else {
        0.0
    };
    let mut alpha = if !full_rank && initial_alpha == 0.0 {
        (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt())
    } else {
        initial_alpha
    };
    for _ in 0..10 {
        if alpha < alpha_lower || alpha > alpha_upper {
            alpha = (0.001 * alpha_upper).max((alpha_lower * alpha_upper).sqrt());
        }
        let (phi, phi_prime) = phi_and_derivative(alpha);
        if phi < 0.0 {
            alpha_upper = alpha;
        }
        let ratio = phi / phi_prime;
        alpha_lower = alpha_lower.max(alpha - ratio);
        alpha -= (phi + delta) * ratio / delta;
        if phi.abs() < 0.01 * delta {
            break;
        }
    }
    let weights: Vec<f64> = suf
        .iter()
        .zip(s)
        .map(|(value, singular)| value / (singular * singular + alpha))
        .collect();
    let mut p = step_for(&weights);
    let scale = delta / norm(&p);
    p.iter_mut().for_each(|value| *value *= scale);
    (p, alpha)
}

/// Returns which tolerance stops the search: 2 for `ftol`, 3 for `xtol`, 4 for both.
pub(super) fn check_termination(
    reduction: f64,
    cost: f64,
    step_norm: f64,
    x_norm: f64,
    ratio: f64,
    ftol: f64,
    xtol: f64,
) -> Option<u8> {
    let ftol_met = reduction < ftol * cost && ratio > 0.25;
    let xtol_met = step_norm < xtol * (xtol + x_norm);
    match (ftol_met, xtol_met) {
        (true, true) => Some(4),
        (true, false) => Some(2),
        (false, true) => Some(3),
        (false, false) => None,
    }
}
