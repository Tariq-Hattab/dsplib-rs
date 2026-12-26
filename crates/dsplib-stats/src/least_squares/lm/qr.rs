// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileCopyrightText: 1999 University of Chicago
// SPDX-FileCopyrightText: 2024 SciPy developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause AND Minpack

//! QR factorization with column pivoting and the solution of the damped system.
//! Adapted from SciPy 1.17.1 `__minpack.c` (BSD-3-Clause and Minpack).

use crate::least_squares::dense::Dense;

/// Returns the Euclidean norm, summed in three ranges so that tiny components do not
/// underflow and huge components do not overflow.
pub(super) fn enorm(x: &[f64]) -> f64 {
    let rgiant = 2.0_f64.powf(63.5);
    let rdwarf = 0.5 / rgiant;
    let (mut s1, mut s2, mut s3, mut x1max, mut x3max) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0, 0.0);
    let agiant = rgiant / x.len() as f64;
    for value in x {
        let xabs = value.abs();
        if xabs <= rdwarf || xabs >= agiant {
            if xabs > rdwarf {
                if xabs > x1max {
                    s1 = 1.0 + s1 * (x1max / xabs).powi(2);
                    x1max = xabs;
                } else {
                    s1 += (xabs / x1max).powi(2);
                }
            } else if xabs > x3max {
                s3 = 1.0 + s3 * (x3max / xabs).powi(2);
                x3max = xabs;
            } else if xabs != 0.0 {
                s3 += (xabs / x3max).powi(2);
            }
        } else {
            s2 += xabs * xabs;
        }
    }
    if s1 != 0.0 {
        x1max * (s1 + (s2 / x1max) / x1max).sqrt()
    } else if s2 != 0.0 {
        if s2 >= x3max {
            (s2 * (1.0 + (x3max / s2) * (x3max * s3))).sqrt()
        } else {
            (x3max * ((s2 / x3max) + (x3max * s3))).sqrt()
        }
    } else {
        x3max * s3.sqrt()
    }
}

/// Sums the products of `column` and `vector` in order from zero, over the shorter of the
/// two.
pub(super) fn column_dot(column: &[f64], vector: &[f64]) -> f64 {
    column
        .iter()
        .zip(vector)
        .fold(0.0, |sum, (entry, value)| sum + entry * value)
}

/// Column order, diagonal and original column norms returned by `qrfac`.
pub(super) struct Pivoted {
    /// The column each pivoted position came from.
    pub(super) ipvt: Vec<usize>,
    /// The diagonal of `R`.
    pub(super) rdiag: Vec<f64>,
    /// The column norms of the matrix before the factorization.
    pub(super) acnorm: Vec<f64>,
}

/// Factorizes `a` in place as `QR` with column pivoting. Householder vectors go below the
/// diagonal of `a`, and the strict upper triangle of `R` above it.
pub(super) fn qrfac(a: &mut Dense) -> Pivoted {
    let (m, n) = (a.rows, a.cols);
    let acnorm: Vec<f64> = (0..n).map(|col| enorm(a.column(col))).collect();
    let mut rdiag = acnorm.clone();
    let mut wa = acnorm.clone();
    let mut ipvt: Vec<usize> = (0..n).collect();
    for j in 0..m.min(n) {
        let mut kmax = j;
        for k in j..n {
            if rdiag[k] > rdiag[kmax] {
                kmax = k;
            }
        }
        if kmax != j {
            for i in 0..m {
                a.values.swap(i + m * j, i + m * kmax);
            }
            rdiag[kmax] = rdiag[j];
            wa[kmax] = wa[j];
            ipvt.swap(j, kmax);
        }
        let mut ajnorm = enorm(&a.values[m * j + j..m * (j + 1)]);
        if ajnorm == 0.0 {
            rdiag[j] = -ajnorm;
            continue;
        }
        if a.values[m * j + j] < 0.0 {
            ajnorm = -ajnorm;
        }
        for i in j..m {
            a.values[i + m * j] /= ajnorm;
        }
        a.values[j + m * j] += 1.0;
        for k in j + 1..n {
            let mut sum = 0.0;
            for i in j..m {
                sum += a.values[i + m * j] * a.values[i + m * k];
            }
            let temp = sum / a.values[j + m * j];
            for i in j..m {
                a.values[i + m * k] -= temp * a.values[i + m * j];
            }
            if rdiag[k] != 0.0 {
                let temp = a.values[j + m * k] / rdiag[k];
                rdiag[k] *= (1.0 - temp * temp).max(0.0).sqrt();
                if 0.05 * (rdiag[k] / wa[k]).powi(2) <= f64::EPSILON {
                    // MINPACK's rows below the pivot. SciPy 1.17.1's C port
                    // reads one value past the column here.
                    rdiag[k] = enorm(&a.values[m * k + j + 1..m * (k + 1)]);
                    wa[k] = rdiag[k];
                }
            }
        }
        rdiag[j] = -ajnorm;
    }
    Pivoted {
        ipvt,
        rdiag,
        acnorm,
    }
}

/// Solves the least-squares system formed by stacking `R P' x = Q'b` above `D x = 0`.
/// Returns `x` and the diagonal `sdiag` of the new triangular factor. Its remaining entries
/// are stored below the diagonal of `r`.
pub(super) fn qrsolv(
    r: &mut Dense,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let (ldr, n) = (r.rows, r.cols);
    let r = &mut r.values;
    let mut x = vec![0.0; n];
    let mut sdiag = vec![0.0; n];
    let mut wa = qtb[..n].to_vec();
    for j in 0..n {
        for i in j..n {
            r[i + j * ldr] = r[j + i * ldr];
        }
        x[j] = r[j + j * ldr];
    }
    for j in 0..n {
        let l = ipvt[j];
        if diag[l] != 0.0 {
            sdiag[j..].fill(0.0);
            sdiag[j] = diag[l];
            let mut qtbpj = 0.0;
            for k in j..n {
                if sdiag[k] == 0.0 {
                    continue;
                }
                let (ccos, ssin) = if r[ldr * k + k].abs() < sdiag[k].abs() {
                    let ccotan = r[ldr * k + k] / sdiag[k];
                    let ssin = 0.5 / (0.25 + 0.25 * ccotan * ccotan).sqrt();
                    (ssin * ccotan, ssin)
                } else {
                    let ttan = sdiag[k] / r[ldr * k + k];
                    let ccos = 0.5 / (0.25 + 0.25 * ttan * ttan).sqrt();
                    (ccos, ccos * ttan)
                };
                r[ldr * k + k] *= ccos;
                r[ldr * k + k] += ssin * sdiag[k];
                let temp = ccos * wa[k] + ssin * qtbpj;
                qtbpj = -ssin * wa[k] + ccos * qtbpj;
                wa[k] = temp;
                for i in k + 1..n {
                    let temp = ccos * r[i + ldr * k] + ssin * sdiag[i];
                    sdiag[i] = -ssin * r[i + ldr * k] + ccos * sdiag[i];
                    r[i + ldr * k] = temp;
                }
            }
        }
        sdiag[j] = r[ldr * j + j];
        r[ldr * j + j] = x[j];
    }
    let nsing = sdiag.iter().position(|value| *value == 0.0).unwrap_or(n);
    wa[nsing..].fill(0.0);
    for j in (0..nsing).rev() {
        let mut sum = 0.0;
        for i in j + 1..nsing {
            sum += r[i + j * ldr] * wa[i];
        }
        wa[j] = (wa[j] - sum) / sdiag[j];
    }
    for j in 0..n {
        x[ipvt[j]] = wa[j];
    }
    (x, sdiag)
}
