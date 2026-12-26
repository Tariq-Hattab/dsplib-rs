// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Polynomial roots from companion-matrix eigenvalues, as in NumPy's `roots`.

use faer::Mat;
use num_complex::Complex64;

use crate::{DspError, Result};
use dsplib_core::invalid;

/// Returns the roots of a polynomial with a nonzero leading coefficient, highest power
/// first, as the eigenvalues of its companion matrix.
fn roots(coefficients: &[f64]) -> Result<Vec<Complex64>> {
    let degree = coefficients.len().saturating_sub(1);
    let leading = coefficients.first().copied().unwrap_or(0.0);
    if leading == 0.0 || !leading.is_finite() {
        return Err(invalid("the polynomial has no leading coefficient"));
    }
    if degree == 0 {
        return Ok(Vec::new());
    }
    let monic: Vec<f64> = coefficients.iter().map(|value| value / leading).collect();
    let mut companion = Mat::<f64>::zeros(degree, degree);
    for column in 0..degree {
        companion[(0, column)] = -monic[column + 1];
    }
    for row in 1..degree {
        companion[(row, row - 1)] = 1.0;
    }
    let eigenvalues = companion
        .eigenvalues()
        .map_err(|error| DspError::Kernel(format!("polynomial root solve failed: {error:?}")))?;
    Ok(eigenvalues
        .into_iter()
        .map(|value| Complex64::new(value.re, value.im))
        .collect())
}

/// Returns the roots of a polynomial whose coefficients start with the highest power.
/// Leading zeros are skipped. Each trailing zero gives a root at the origin.
/// An empty or all-zero input gives an empty list.
#[doc(hidden)]
pub fn polyroots(coefficients: &[f64]) -> Result<Vec<Complex64>> {
    let Some(first) = coefficients.iter().position(|value| *value != 0.0) else {
        return Ok(Vec::new());
    };
    let last = coefficients
        .iter()
        .rposition(|value| *value != 0.0)
        .unwrap_or(first);
    let mut found = if last > first {
        roots(&coefficients[first..=last])?
    } else {
        Vec::new()
    };
    found.extend(std::iter::repeat_n(
        Complex64::new(0.0, 0.0),
        coefficients.len() - last - 1,
    ));
    Ok(found)
}
