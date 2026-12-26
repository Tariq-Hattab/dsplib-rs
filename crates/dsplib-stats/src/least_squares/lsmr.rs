// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileCopyrightText: 2010 David Fong and Michael Saunders
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! LSMR iterative least squares (Fong and Saunders 2011).
//! Adapted from SciPy 1.17.1 (BSD-3-Clause).

use super::dense::{Dense, norm};
use super::matrix::Jacobian;
use super::options::LsmrOptions;
use super::trust_region::{minimize_quadratic_1d, quadratic_1d};
use dsplib_utils::polyroots;

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2006 Systems Optimization Laboratory
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
/// Returns the Givens rotation `(c, s, r)` of `(a, b)`.
/// SciPy's LSMR imports `_sym_ortho` from `lsqr.py`.
fn sym_ortho(a: f64, b: f64) -> (f64, f64, f64) {
    let sign = |value: f64| {
        if value > 0.0 {
            1.0
        } else if value < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    if b == 0.0 {
        (sign(a), 0.0, a.abs())
    } else if a == 0.0 {
        (0.0, sign(b), b.abs())
    } else if b.abs() > a.abs() {
        let tau = a / b;
        let s = sign(b) / (1.0 + tau * tau).sqrt();
        (s * tau, s, b / s)
    } else {
        let tau = b / a;
        let c = sign(a) / (1.0 + tau * tau).sqrt();
        (c, c * tau, a / c)
    }
}
// SPDX-SnippetEnd

/// Returns the least-squares solution for the `rows x cols` operator that `matvec` and
/// `rmatvec` apply.
pub(super) fn lsmr(
    matvec: impl Fn(&[f64]) -> Vec<f64>,
    rmatvec: impl Fn(&[f64]) -> Vec<f64>,
    (rows, cols): (usize, usize),
    b: &[f64],
    damp: f64,
    options: &LsmrOptions,
) -> Vec<f64> {
    let maxiter = options.maxiter.unwrap_or(rows.min(cols));
    let normb = norm(b);
    let mut x = vec![0.0; cols];
    let mut beta = normb;
    let mut u = b.to_vec();
    let (mut v, mut alpha) = if beta > 0.0 {
        u.iter_mut().for_each(|value| *value *= 1.0 / beta);
        let v = rmatvec(&u);
        let alpha = norm(&v);
        (v, alpha)
    } else {
        (vec![0.0; cols], 0.0)
    };
    if alpha > 0.0 {
        v.iter_mut().for_each(|value| *value *= 1.0 / alpha);
    }
    let mut zetabar = alpha * beta;
    let mut alphabar = alpha;
    let (mut rho, mut rhobar, mut cbar, mut sbar) = (1.0, 1.0, 1.0, 0.0);
    let mut h = v.clone();
    let mut hbar = vec![0.0; cols];
    let mut betadd = beta;
    let (mut betad, mut rhodold, mut tautildeold, mut thetatilde) = (0.0, 1.0, 0.0, 0.0);
    let (mut zeta, mut d) = (0.0, 0.0);
    let mut norm_a2 = alpha * alpha;
    let (mut maxrbar, mut minrbar) = (0.0_f64, 1e100_f64);
    let ctol = if options.conlim > 0.0 {
        1.0 / options.conlim
    } else {
        0.0
    };
    if alpha * beta == 0.0 {
        return x;
    }
    let mut itn = 0;
    while itn < maxiter {
        itn += 1;
        let av = matvec(&v);
        for (value, add) in u.iter_mut().zip(&av) {
            *value = *value * -alpha + add;
        }
        beta = norm(&u);
        if beta > 0.0 {
            u.iter_mut().for_each(|value| *value *= 1.0 / beta);
            let atu = rmatvec(&u);
            for (value, add) in v.iter_mut().zip(&atu) {
                *value = *value * -beta + add;
            }
            alpha = norm(&v);
            if alpha > 0.0 {
                v.iter_mut().for_each(|value| *value *= 1.0 / alpha);
            }
        }
        let (chat, shat, alphahat) = sym_ortho(alphabar, damp);
        let rhoold = rho;
        let (c, s, rho_new) = sym_ortho(alphahat, beta);
        rho = rho_new;
        let thetanew = s * alpha;
        alphabar = c * alpha;
        let rhobarold = rhobar;
        let zetaold = zeta;
        let thetabar = sbar * rho;
        let rhotemp = cbar * rho;
        (cbar, sbar, rhobar) = sym_ortho(cbar * rho, thetanew);
        zeta = cbar * zetabar;
        zetabar *= -sbar;
        let hbar_factor = -(thetabar * rho / (rhoold * rhobarold));
        let x_factor = zeta / (rho * rhobar);
        let h_factor = -(thetanew / rho);
        for index in 0..cols {
            hbar[index] = hbar[index] * hbar_factor + h[index];
            x[index] += x_factor * hbar[index];
            h[index] = h[index] * h_factor + v[index];
        }
        let betaacute = chat * betadd;
        let betacheck = -shat * betadd;
        let betahat = c * betaacute;
        betadd = -s * betaacute;
        let thetatildeold = thetatilde;
        let (ctildeold, stildeold, rhotildeold) = sym_ortho(rhodold, thetabar);
        thetatilde = stildeold * rhobar;
        rhodold = ctildeold * rhobar;
        betad = -stildeold * betad + ctildeold * betahat;
        tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold;
        let taud = (zeta - thetatilde * tautildeold) / rhodold;
        d += betacheck * betacheck;
        let normr = (d + (betad - taud).powi(2) + betadd * betadd).sqrt();
        norm_a2 += beta * beta;
        let norm_a = norm_a2.sqrt();
        norm_a2 += alpha * alpha;
        maxrbar = maxrbar.max(rhobarold);
        if itn > 1 {
            minrbar = minrbar.min(rhobarold);
        }
        let cond_a = maxrbar.max(rhotemp) / minrbar.min(rhotemp);
        let normar = zetabar.abs();
        let normx = norm(&x);
        let test1 = normr / normb;
        let test2 = if norm_a * normr == 0.0 {
            f64::INFINITY
        } else {
            normar / (norm_a * normr)
        };
        let test3 = 1.0 / cond_a;
        let t1 = test1 / (1.0 + norm_a * normx / normb);
        let rtol = options.btol + options.atol * norm_a * normx / normb;
        let stop = itn >= maxiter
            || 1.0 + test3 <= 1.0
            || 1.0 + test2 <= 1.0
            || 1.0 + t1 <= 1.0
            || test3 <= ctol
            || test2 <= options.atol
            || test1 <= rtol;
        if stop {
            break;
        }
    }
    x
}

/// Compensate the long dot products in the two-dimensional model. A rounding
/// error in the first reflector otherwise affects every component of the step.
fn projection(x: &[f64], y: &[f64]) -> f64 {
    let mut sum = dsplib_utils::Sum::default();
    for (a, b) in x.iter().zip(y) {
        sum.add(a * b);
    }
    sum.value()
}

/// Returns the orthonormal basis of the span of `first` and `second`, by two Householder
/// reflections as LAPACK's economic QR builds it.
fn orthonormal_pair(first: &[f64], second: &[f64]) -> Dense {
    let n = first.len();
    // The reflector `(tau, v)` that zeroes `column[1..]`, with `v[0] = 1`.
    let reflector = |column: &[f64]| -> (f64, Vec<f64>) {
        let tail = projection(&column[1..], &column[1..]).sqrt();
        let mut v = column.to_vec();
        v[0] = 1.0;
        if tail == 0.0 {
            return (0.0, v);
        }
        let head = column[0];
        let beta = -head.hypot(tail).copysign(head);
        v[1..].iter_mut().for_each(|value| *value /= head - beta);
        ((beta - head) / beta, v)
    };
    let reflect = |tau: f64, v: &[f64], target: &mut [f64]| {
        let scale = tau * projection(v, target);
        for (value, component) in target.iter_mut().zip(v) {
            *value -= scale * component;
        }
    };
    let (tau1, v1) = reflector(first);
    let mut reduced = second.to_vec();
    reflect(tau1, &v1, &mut reduced);
    let (tau2, v2) = reflector(&reduced[1..]);
    let mut q1 = vec![0.0; n];
    q1[0] = 1.0;
    reflect(tau1, &v1, &mut q1);
    let mut q2 = vec![0.0; n];
    q2[1] = 1.0;
    reflect(tau2, &v2, &mut q2[1..]);
    reflect(tau1, &v1, &mut q2);
    q1.extend(q2);
    Dense {
        rows: n,
        cols: 2,
        values: q1,
    }
}

/// What the subspace model reads from the current iterate, in the scaled
/// variables.
pub(super) struct Scaled<'a> {
    pub(super) j_h: &'a Jacobian<'a>,
    pub(super) g_h: &'a [f64],
    pub(super) diag_h: &'a [f64],
    pub(super) f: &'a [f64],
    pub(super) delta: f64,
    pub(super) bounded: bool,
}

/// The quadratic model on the span of the gradient and the LSMR step.
pub(super) struct Subspace {
    basis: Dense,
    b: [f64; 3],
    g: [f64; 2],
}

impl Subspace {
    /// Builds the model. `reg_term` carries the regularization from one iteration to the
    /// next.
    pub(super) fn build(
        scaled: &Scaled<'_>,
        options: &LsmrOptions,
        reg_term: &mut f64,
    ) -> Result<Self, &'static str> {
        let Scaled {
            j_h,
            g_h,
            diag_h,
            f,
            delta,
            bounded,
        } = *scaled;
        let (m, n) = j_h.shape();
        if n < 2 {
            return Err("the lsmr solver of trf needs two or more variables");
        }
        if options.regularize {
            let anti: Vec<f64> = g_h.iter().map(|value| -value).collect();
            let (a, b, _) = quadratic_1d(j_h, g_h, &anti, diag_h, None);
            let to_tr = delta / norm(g_h);
            let (_, ag_value) = minimize_quadratic_1d(a, b, 0.0, to_tr, 0.0);
            *reg_term = -ag_value / (delta * delta);
        }
        let gn_h = if bounded {
            let tail: Vec<f64> = diag_h
                .iter()
                .map(|value| (value + *reg_term).sqrt())
                .collect();
            let mut padded = f.to_vec();
            padded.resize(m + n, 0.0);
            lsmr(
                |x| {
                    let mut out = j_h.times(x);
                    out.extend(tail.iter().zip(x).map(|(a, b)| a * b));
                    out
                },
                |y| {
                    let mut out = j_h.transpose_times(&y[..m]);
                    for (index, value) in out.iter_mut().enumerate() {
                        *value += tail[index] * y[m + index];
                    }
                    out
                },
                (m + n, n),
                &padded,
                options.damp,
                options,
            )
        } else {
            let damp = (options.damp * options.damp + *reg_term).sqrt();
            lsmr(
                |x| j_h.times(x),
                |y| j_h.transpose_times(y),
                (m, n),
                f,
                damp,
                options,
            )
        };
        let basis = orthonormal_pair(g_h, &gn_h);
        let (s0, s1) = (basis.column(0), basis.column(1));
        let (js0, js1) = (j_h.times(s0), j_h.times(s1));
        let mut b = [
            projection(&js0, &js0),
            projection(&js0, &js1),
            projection(&js1, &js1),
        ];
        if bounded {
            let weighted = |a: &[f64], b: &[f64]| -> f64 {
                let mut sum = dsplib_utils::Sum::default();
                for index in 0..n {
                    sum.add(a[index] * diag_h[index] * b[index]);
                }
                sum.value()
            };
            b[0] += weighted(s0, s0);
            b[1] += weighted(s0, s1);
            b[2] += weighted(s1, s1);
        }
        let g = [projection(s0, g_h), projection(s1, g_h)];
        Ok(Self { basis, b, g })
    }

    /// Returns the step that minimizes the model within `delta`, in the scaled variables.
    pub(super) fn step(&self, delta: f64) -> Result<Vec<f64>, &'static str> {
        let p = self.minimizer(delta)?;
        Ok(self.basis.times(&p))
    }

    fn minimizer(&self, delta: f64) -> Result<[f64; 2], &'static str> {
        let ([b00, b01, b11], [g0, g1]) = (self.b, self.g);
        // Try to factor the model matrix as `R'R` and solve for the unconstrained step.
        if b00 > 0.0 {
            let r00 = b00.sqrt();
            let r01 = b01 / r00;
            let rest = b11 - r01 * r01;
            if rest > 0.0 {
                let r11 = rest.sqrt();
                let y0 = g0 / r00;
                let y1 = (g1 - r01 * y0) / r11;
                let p1 = y1 / r11;
                let p0 = (y0 - r01 * p1) / r00;
                if p0 * p0 + p1 * p1 <= delta * delta {
                    return Ok([-p0, -p1]);
                }
            }
        }
        let square = delta * delta;
        let (a, b, c) = (b00 * square, b01 * square, b11 * square);
        let (d, f) = (g0 * delta, g1 * delta);
        let quartic = [
            -b + d,
            2.0 * (a - c + f),
            6.0 * b,
            2.0 * (-a + c + f),
            -b - d,
        ];
        let roots = polyroots(&quartic).map_err(|_| "the trust-region quartic has no roots")?;
        let mut best: Option<([f64; 2], f64)> = None;
        for root in roots.iter().filter(|root| root.im == 0.0) {
            let t = root.re;
            let p = [
                delta * (2.0 * t / (1.0 + t * t)),
                delta * ((1.0 - t * t) / (1.0 + t * t)),
            ];
            let value = 0.5 * (p[0] * (b00 * p[0] + b01 * p[1]) + p[1] * (b01 * p[0] + b11 * p[1]))
                + (g0 * p[0] + g1 * p[1]);
            if best.is_none_or(|(_, least)| value < least) {
                best = Some((p, value));
            }
        }
        best.map(|(p, _)| p)
            .ok_or("the trust-region quartic has no roots on the line")
    }
}
