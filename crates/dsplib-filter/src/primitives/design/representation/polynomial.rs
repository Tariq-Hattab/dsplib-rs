// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Conversions between the transfer-function, zero-pole-gain and
//! second-order-section forms of a filter.
//!
//! The functions match SciPy's `tf2zpk`, `zpk2tf`, `sos2tf` and `sos2zpk`.

use num_complex::Complex64;

use crate::Result;
use crate::primitives::design::arithmetic::convolve;
use crate::primitives::design::representation::Zpk;
use dsplib_core::invalid;
use dsplib_utils::polyroots;

/// Divides both polynomials by the first nonzero denominator coefficient, then
/// drops leading numerator coefficients at or below `1e-14` in magnitude.
pub(crate) fn normalize(numerator: &[f64], denominator: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let first = denominator
        .iter()
        .position(|value| *value != 0.0)
        .ok_or_else(|| invalid("the denominator must have a nonzero coefficient"))?;
    if numerator.is_empty() {
        return Err(invalid("the numerator must have a coefficient"));
    }
    let leading = denominator[first];
    let numerator: Vec<f64> = numerator.iter().map(|value| value / leading).collect();
    let denominator: Vec<f64> = denominator[first..]
        .iter()
        .map(|value| value / leading)
        .collect();
    let zeros = numerator
        .iter()
        .take_while(|value| value.abs() <= 1e-14)
        .count()
        .min(numerator.len() - 1);
    Ok((numerator[zeros..].to_vec(), denominator))
}

/// Returns the monic polynomial with these roots, in descending powers.
pub(crate) fn poly(roots: &[Complex64]) -> Result<Vec<f64>> {
    if roots.iter().any(|root| !root.is_finite()) {
        return Err(invalid("the roots must be finite"));
    }
    // Pair by both coordinates. Equal imaginary magnitudes alone allow
    // (1 + 2i) and (3 - 2i), whose product is 7 + 4i.
    let (mut upper, mut lower): (Vec<_>, Vec<_>) = roots
        .iter()
        .copied()
        .filter(|root| root.im != 0.0)
        .partition(|root| root.im > 0.0);
    for side in [&mut upper, &mut lower] {
        side.sort_unstable_by(|a, b| {
            if a.re == b.re {
                a.im.abs().total_cmp(&b.im.abs())
            } else {
                a.re.total_cmp(&b.re)
            }
        });
    }
    if !upper.iter().copied().eq(lower.iter().map(Complex64::conj)) {
        return Err(invalid("the roots must form conjugate pairs"));
    }
    let mut coefficients = vec![Complex64::new(1.0, 0.0)];
    for root in roots {
        let factor = -root;
        let mut next = Vec::with_capacity(coefficients.len() + 1);
        for index in 0..=coefficients.len() {
            // Each output sums at most two products: the previous coefficient
            // times `-root` and this coefficient times one.
            let mut sums = [0.0_f64; 4];
            let mut add = |x: Complex64, y: Complex64| {
                sums[0] += x.re * y.re;
                sums[1] += x.im * y.im;
                sums[2] += x.re * y.im;
                sums[3] += x.im * y.re;
            };
            if index >= 1 {
                add(coefficients[index - 1], factor);
            }
            if index < coefficients.len() {
                add(coefficients[index], Complex64::new(1.0, 0.0));
            }
            next.push(Complex64::new(sums[0] - sums[1], sums[2] + sums[3]));
        }
        coefficients = next;
    }
    Ok(coefficients.into_iter().map(|value| value.re).collect())
}

/// Multiplies two polynomials after dropping the leading zeros of each.
fn polymul(a: &[f64], b: &[f64]) -> Vec<f64> {
    let trim = |values: &[f64]| -> Vec<f64> {
        let first = values.iter().position(|value| *value != 0.0);
        first.map_or_else(|| vec![0.0], |first| values[first..].to_vec())
    };
    convolve(&trim(a), &trim(b))
}

/// Converts a transfer function, in descending powers, to zeros, poles and gain.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the numerator
/// is empty or the denominator has no nonzero coefficient. Returns
/// [`DspError::Kernel`](crate::DspError::Kernel) when a root solve fails.
pub fn tf2zpk(numerator: &[f64], denominator: &[f64]) -> Result<Zpk> {
    let (numerator, denominator) = normalize(numerator, denominator)?;
    let gain = numerator[0];
    Ok(Zpk {
        zeros: polyroots(&numerator)?,
        poles: polyroots(&denominator)?,
        gain,
    })
}

/// Converts zeros, poles and gain to numerator and denominator coefficients in descending
/// powers. Each nonreal root needs its complex conjugate in the same list.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) for a nonfinite root or
/// a nonreal zero or pole without an exact conjugate.
pub fn zpk2tf(zpk: &Zpk) -> Result<(Vec<f64>, Vec<f64>)> {
    let numerator = poly(&zpk.zeros)?
        .into_iter()
        .map(|value| zpk.gain * value)
        .collect();
    Ok((numerator, poly(&zpk.poles)?))
}

/// Multiplies a cascade of second-order sections out to one numerator and
/// denominator.
pub fn sos2tf(sections: &[[f64; 6]]) -> (Vec<f64>, Vec<f64>) {
    sections.iter().fold(
        (vec![1.0], vec![1.0]),
        |(numerator, denominator), section| {
            (
                polymul(&numerator, &section[..3]),
                polymul(&denominator, &section[3..]),
            )
        },
    )
}

/// Converts a cascade of second-order sections to zeros, poles and gain.
///
/// Each section gives two zeros and two poles, and the gains are multiplied. A
/// section of lower degree leaves its unused zeros or poles at the origin.
///
/// # Errors
///
/// Returns the errors of [`tf2zpk`] for each section.
pub fn sos2zpk(sections: &[[f64; 6]]) -> Result<Zpk> {
    let mut zeros = vec![Complex64::new(0.0, 0.0); 2 * sections.len()];
    let mut poles = zeros.clone();
    let mut gain = 1.0;
    for (index, section) in sections.iter().enumerate() {
        let part = tf2zpk(&section[..3], &section[3..])?;
        for (slot, zero) in zeros[2 * index..].iter_mut().zip(&part.zeros) {
            *slot = *zero;
        }
        for (slot, pole) in poles[2 * index..].iter_mut().zip(&part.poles) {
            *slot = *pole;
        }
        gain *= part.gain;
    }
    Ok(Zpk { zeros, poles, gain })
}
