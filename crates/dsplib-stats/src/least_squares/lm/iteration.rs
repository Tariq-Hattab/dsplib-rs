// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileCopyrightText: 1999 University of Chicago
// SPDX-FileCopyrightText: 2024 SciPy developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause AND Minpack

//! The Levenberg-Marquardt iteration and the damping of each step.
//! Adapted from SciPy 1.17.1 `__minpack.c` (BSD-3-Clause and Minpack) and
//! the `call_minpack` wrapper (BSD-3-Clause).

use super::qr::{Pivoted, column_dot, enorm, qrfac, qrsolv};
use crate::least_squares::dense::{Dense, dot};
use crate::least_squares::jacobian::Problem;
use crate::least_squares::options::{LeastSquaresFit, LeastSquaresOptions};
use crate::least_squares::scale::VariableScale;

/// Finds the Levenberg-Marquardt parameter `par` for the radius `delta`, and returns the
/// step `x` it gives.
fn lmpar(
    r: &mut Dense,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    delta: f64,
    par: &mut f64,
) -> Vec<f64> {
    let (ldr, n) = (r.rows, r.cols);
    let dwarf = f64::MIN_POSITIVE;
    let nsing = (0..n)
        .position(|j| r.values[j + j * ldr] == 0.0)
        .unwrap_or(n);
    let mut wa1 = qtb[..n].to_vec();
    wa1[nsing..].fill(0.0);
    for j in (0..nsing).rev() {
        wa1[j] /= r.values[j + j * ldr];
        let temp = wa1[j];
        for (value, entry) in wa1[..j].iter_mut().zip(&r.values[j * ldr..]) {
            *value -= entry * temp;
        }
    }
    let mut x = vec![0.0; n];
    for j in 0..n {
        x[ipvt[j]] = wa1[j];
    }
    let mut wa2: Vec<f64> = diag.iter().zip(&x).map(|(a, b)| a * b).collect();
    let mut dxnorm = enorm(&wa2);
    let mut fp = dxnorm - delta;
    if fp <= 0.1 * delta {
        *par = 0.0;
        return x;
    }
    let mut parl = 0.0;
    if nsing == n {
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            let sum = column_dot(&r.values[j * ldr..], &wa1[..j]);
            wa1[j] = (wa1[j] - sum) / r.values[j + j * ldr];
        }
        let temp = enorm(&wa1);
        parl = ((fp / delta) / temp) / temp;
    }
    for j in 0..n {
        let sum = column_dot(&r.values[j * ldr..], &qtb[..=j]);
        wa1[j] = sum / diag[ipvt[j]];
    }
    let gnorm = enorm(&wa1);
    let mut paru = gnorm / delta;
    if paru == 0.0 {
        paru = dwarf / delta.min(0.1);
    }
    *par = par.max(parl).min(paru);
    if *par == 0.0 {
        *par = gnorm / dxnorm;
    }
    let mut iter = 0;
    loop {
        iter += 1;
        if *par == 0.0 {
            *par = dwarf.max(paru * 0.001);
        }
        let root = par.sqrt();
        let damped: Vec<f64> = diag.iter().map(|value| root * value).collect();
        let (step, sdiag) = qrsolv(r, ipvt, &damped, qtb);
        x = step;
        for j in 0..n {
            wa2[j] = diag[j] * x[j];
        }
        dxnorm = enorm(&wa2);
        let previous = fp;
        fp = dxnorm - delta;
        if fp.abs() <= 0.1 * delta
            || (parl == 0.0 && fp <= previous && previous < 0.0)
            || iter == 10
        {
            return x;
        }
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            wa1[j] /= sdiag[j];
            let temp = wa1[j];
            let below = &r.values[j * ldr + j + 1..j * ldr + n];
            for (value, entry) in wa1[j + 1..].iter_mut().zip(below) {
                *value -= entry * temp;
            }
        }
        let temp = enorm(&wa1);
        let parc = ((fp / delta) / temp) / temp;
        if fp > 0.0 {
            parl = parl.max(*par);
        }
        if fp < 0.0 {
            paru = paru.min(*par);
        }
        *par = parl.max(*par + parc);
    }
}

/// Runs the solver from `x0`. The first step bound is 100 times the norm of the scaled
/// variables. When that norm is zero, the bound is 100.
pub(in crate::least_squares) fn run<F>(
    problem: &mut Problem<'_, '_, F>,
    x0: &[f64],
    options: &LeastSquaresOptions,
) -> Result<LeastSquaresFit, &'static str>
where
    F: FnMut(&[f64], &mut [f64]),
{
    const FACTOR: f64 = 100.0;
    let (m, n) = (problem.m, x0.len());
    let max_nfev = options.max_nfev.unwrap_or(100 * n);
    let (follows_jacobian, mut diag) = match &options.x_scale {
        VariableScale::Jacobian | VariableScale::MethodDefault => (true, vec![0.0; n]),
        VariableScale::Unit => (false, vec![1.0; n]),
        VariableScale::Given(sizes) => (false, sizes.iter().map(|size| 1.0 / size).collect()),
    };
    let mut x = x0.to_vec();
    let mut fvec = problem.residuals(&x);
    if !fvec.iter().all(|value| value.is_finite()) {
        return Err("the residuals are not finite at the start");
    }
    let mut nfev = 1;
    let mut fnorm = enorm(&fvec);
    let (mut par, mut delta, mut xnorm) = (0.0, 0.0, 0.0);
    let mut first = true;
    let info = 'outer: loop {
        let mut fjac = problem.dense_jacobian(&x, &fvec)?;
        let Pivoted {
            ipvt,
            rdiag,
            acnorm,
        } = qrfac(&mut fjac);
        if first {
            if follows_jacobian {
                for j in 0..n {
                    diag[j] = if acnorm[j] == 0.0 { 1.0 } else { acnorm[j] };
                }
            }
            let scaled: Vec<f64> = diag.iter().zip(&x).map(|(a, b)| a * b).collect();
            xnorm = enorm(&scaled);
            delta = FACTOR * xnorm;
            if delta == 0.0 {
                delta = FACTOR;
            }
        }
        // Store the projection `Q'f` in `qtf`, then restore the diagonal of `R`.
        let mut wa4 = fvec.clone();
        let mut qtf = vec![0.0; n];
        for j in 0..n {
            let pivot = fjac.values[j + m * j];
            if pivot != 0.0 {
                let reflector = &fjac.values[m * j + j..m * (j + 1)];
                let temp = -column_dot(reflector, &wa4[j..]) / pivot;
                for (value, entry) in wa4[j..].iter_mut().zip(reflector) {
                    *value += entry * temp;
                }
            }
            fjac.values[j + m * j] = rdiag[j];
            qtf[j] = wa4[j];
        }
        let mut gnorm = 0.0_f64;
        if fnorm != 0.0 {
            for (j, &l) in ipvt.iter().enumerate() {
                if acnorm[l] != 0.0 {
                    let sum = fjac.values[m * j..]
                        .iter()
                        .zip(&qtf[..=j])
                        .fold(0.0, |sum, (entry, value)| sum + entry * (value / fnorm));
                    gnorm = gnorm.max((sum / acnorm[l]).abs());
                }
            }
        }
        if gnorm <= options.gtol {
            break 4;
        }
        if follows_jacobian {
            for j in 0..n {
                diag[j] = diag[j].max(acnorm[j]);
            }
        }
        loop {
            let mut step = lmpar(&mut fjac, &ipvt, &diag, &qtf, delta, &mut par);
            step.iter_mut().for_each(|value| *value = -*value);
            let trial: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
            let scaled: Vec<f64> = diag.iter().zip(&step).map(|(a, b)| a * b).collect();
            let pnorm = enorm(&scaled);
            if first {
                delta = delta.min(pnorm);
            }
            let f_trial = problem.residuals(&trial);
            nfev += 1;
            let fnorm1 = enorm(&f_trial);
            let actred = if 0.1 * fnorm1 < fnorm {
                1.0 - (fnorm1 / fnorm).powi(2)
            } else {
                -1.0
            };
            let mut wa3 = vec![0.0; n];
            for (j, &l) in ipvt.iter().enumerate() {
                let temp = step[l];
                for (value, entry) in wa3[..=j].iter_mut().zip(&fjac.values[m * j..]) {
                    *value += entry * temp;
                }
            }
            let temp1 = enorm(&wa3) / fnorm;
            let temp2 = (par.sqrt() * pnorm) / fnorm;
            let prered = temp1 * temp1 + temp2 * temp2 / 0.5;
            let dirder = -(temp1 * temp1 + temp2 * temp2);
            let ratio = if prered == 0.0 { 0.0 } else { actred / prered };
            if ratio <= 0.25 {
                let mut temp = if actred < 0.0 {
                    (0.5 * dirder) / (dirder + 0.5 * actred)
                } else {
                    0.5
                };
                if 0.1 * fnorm1 >= fnorm || temp < 0.1 {
                    temp = 0.1;
                }
                delta = temp * delta.min(pnorm / 0.1);
                par /= temp;
            } else if par == 0.0 || ratio >= 0.75 {
                delta = pnorm / 0.5;
                par *= 0.5;
            }
            if ratio >= 0.0001 {
                x = trial;
                let scaled: Vec<f64> = diag.iter().zip(&x).map(|(a, b)| a * b).collect();
                fvec = f_trial;
                xnorm = enorm(&scaled);
                fnorm = fnorm1;
                first = false;
            }
            let ftol_met =
                actred.abs() <= options.ftol && prered <= options.ftol && 0.5 * ratio <= 1.0;
            let xtol_met = delta <= options.xtol * xnorm;
            match (ftol_met, xtol_met) {
                (true, true) => break 'outer 3,
                (false, true) => break 'outer 2,
                (true, false) => break 'outer 1,
                (false, false) => {}
            }
            if nfev >= max_nfev {
                break 'outer 5;
            }
            if ratio >= 0.0001 {
                break;
            }
        }
    };
    let j = problem.dense_jacobian(&x, &fvec)?;
    let g = j.transpose_times(&fvec);
    Ok(LeastSquaresFit {
        cost: 0.5 * dot(&fvec, &fvec),
        optimality: g.iter().fold(0.0, |most, value| most.max(value.abs())),
        x,
        residuals: fvec,
        evaluations: nfev,
        // The numbering of `LeastSquaresFit::status`.
        status: match info {
            1 => 2,
            2 => 3,
            3 => 4,
            4 => 1,
            _ => 0,
        },
    })
}
