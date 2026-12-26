// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Dense row-major Cholesky factorization, solve and symmetrization.

use crate::{DspError, Result};

/// Writes the lower Cholesky factor of a symmetric positive-definite `a` into `l`.
/// Both are `n` by `n`, row-major. Only the lower triangles are read and written.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] before writing if either slice does not
/// contain exactly `n * n` entries or the product overflows.
/// Returns [`DspError::Kernel`] if a diagonal pivot is nonpositive or nonfinite.
/// In that case `l` can contain a partial factor.
///
/// # Examples
///
/// Factor the matrix once and reuse it for two right-hand sides.
/// [`cholesky_solve`] replaces each right-hand side with its solution.
///
/// ```
/// use dsplib_utils::linalg::{cholesky, cholesky_solve};
///
/// let matrix = [4.0, 2.0, 2.0, 5.0];
/// let mut factor = [0.0; 4];
/// cholesky(&matrix, &mut factor, 2)?;
/// let mut first = [4.0, 2.0];
/// let mut second = [2.0, 5.0];
/// cholesky_solve(&factor, &mut first, 2);
/// cholesky_solve(&factor, &mut second, 2);
/// assert_eq!(first, [1.0, 0.0]);
/// assert_eq!(second, [0.0, 1.0]);
/// # Ok::<(), dsplib_utils::DspError>(())
/// ```
pub fn cholesky(a: &[f64], l: &mut [f64], n: usize) -> Result<()> {
    if n.checked_mul(n) != Some(a.len()) || l.len() != a.len() {
        return Err(dsplib_core::invalid("Cholesky needs two n by n matrices"));
    }
    for row in 0..n {
        for col in 0..=row {
            let mut sum = a[row * n + col];
            for (x, y) in l[row * n..row * n + col]
                .iter()
                .zip(&l[col * n..col * n + col])
            {
                sum -= x * y;
            }
            if row == col {
                if !(sum > 0.0 && sum.is_finite()) {
                    return Err(DspError::Kernel(
                        "the matrix is not positive definite".into(),
                    ));
                }
                l[row * n + col] = sum.sqrt();
            } else {
                l[row * n + col] = sum / l[col * n + col];
            }
        }
    }
    Ok(())
}

/// Solves `L Lᵀ x = b` in place, with `l` from [`cholesky`].
/// Pass the `n` by `n` row-major factor and a vector `b` of length `n`.
/// The solution replaces `b`.
///
/// # Panics
///
/// Panics if `l` has fewer than `n * n` entries or `b` has fewer than `n`.
pub fn cholesky_solve(l: &[f64], b: &mut [f64], n: usize) {
    for row in 0..n {
        let mut sum = b[row];
        for (x, y) in l[row * n..row * n + row].iter().zip(&b[..row]) {
            sum -= x * y;
        }
        b[row] = sum / l[row * n + row];
    }
    for row in (0..n).rev() {
        let mut sum = b[row];
        // Column `row` below the diagonal (empty for the last row).
        let below = l.get((row + 1) * n + row..).unwrap_or(&[]);
        for (x, y) in below.iter().step_by(n).zip(&b[row + 1..]) {
            sum -= x * y;
        }
        b[row] = sum / l[row * n + row];
    }
}

/// Averages the `n` by `n` row-major matrix `p` with its transpose in place.
///
/// # Panics
///
/// For `n` above one, panics if `p` has fewer than `n * n` entries.
pub fn symmetrize(p: &mut [f64], n: usize) {
    for row in 0..n {
        for col in row + 1..n {
            let mean = 0.5 * (p[row * n + col] + p[col * n + row]);
            p[row * n + col] = mean;
            p[col * n + row] = mean;
        }
    }
}
