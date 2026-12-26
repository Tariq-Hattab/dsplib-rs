// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Conversion of zeros, poles and gain, or of a transfer function, to second-order
//! sections. The functions follow SciPy's `zpk2sos` and `tf2sos`.

use num_complex::Complex64;

use crate::Result;
use crate::primitives::design::arithmetic::{abs, div};
use crate::primitives::design::representation::Zpk;
use crate::primitives::design::representation::polynomial::poly;
use dsplib_core::invalid;
use dsplib_utils::polyroots;

/// How [`zpk2sos`] pairs the roots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Pairing {
    /// An odd order gets a zero and a pole at the origin, so every section is
    /// second order.
    Nearest,
    /// An odd order keeps one first-order section, written as a second-order
    /// row with a zero last coefficient.
    KeepOdd,
    /// No roots are added, so unpaired roots give first-order sections. An
    /// analog filter needs this pairing.
    Minimal,
}

/// Splits roots into one per conjugate pair and the real-valued roots, both sorted.
///
/// Average each root with positive imaginary part and the conjugate of its partner.
fn cplxreal(roots: &[Complex64]) -> Result<(Vec<Complex64>, Vec<f64>)> {
    let tolerance = 100.0 * f64::EPSILON;
    let order = |left: f64, right: f64| {
        left.partial_cmp(&right)
            .unwrap_or_else(|| left.is_nan().cmp(&right.is_nan()))
    };
    let mut sorted = roots.to_vec();
    sorted.sort_by(|left, right| {
        order(left.re, right.re).then_with(|| order(left.im.abs(), right.im.abs()))
    });
    let is_real = |root: &Complex64| root.im.abs() <= tolerance * abs(*root);
    let real: Vec<f64> = sorted
        .iter()
        .filter(|root| is_real(root))
        .map(|root| root.re)
        .collect();
    let complex: Vec<Complex64> = sorted.into_iter().filter(|root| !is_real(root)).collect();
    let mut upper: Vec<Complex64> = complex
        .iter()
        .copied()
        .filter(|root| root.im > 0.0)
        .collect();
    let mut lower: Vec<Complex64> = complex
        .iter()
        .copied()
        .filter(|root| root.im < 0.0)
        .collect();
    if upper.len() != lower.len() || upper.len() * 2 != complex.len() {
        return Err(invalid("a complex root has no matching conjugate"));
    }
    // Runs of nearly equal real part are sorted again by imaginary magnitude.
    let mut start = 0;
    while start < upper.len() {
        let mut stop = start;
        while stop + 1 < upper.len()
            && upper[stop + 1].re - upper[stop].re <= tolerance * abs(upper[stop])
        {
            stop += 1;
        }
        if stop > start {
            for run in [&mut upper[start..=stop], &mut lower[start..=stop]] {
                run.sort_by(|left, right| order(left.im.abs(), right.im.abs()));
            }
        }
        start = stop + 1;
    }
    if upper
        .iter()
        .zip(&lower)
        .any(|(up, low)| abs(up - low.conj()) > tolerance * abs(*low))
    {
        return Err(invalid("a complex root has no matching conjugate"));
    }
    let averaged = upper
        .iter()
        .zip(&lower)
        .map(|(up, low)| div(up + low.conj(), Complex64::new(2.0, 0.0)))
        .collect();
    Ok((averaged, real))
}

/// Joins the output of [`cplxreal`]: one root per conjugate pair, then the
/// real-valued roots.
fn representatives(roots: &[Complex64]) -> Result<Vec<Complex64>> {
    let (complex, real) = cplxreal(roots)?;
    Ok(complex
        .into_iter()
        .chain(real.into_iter().map(|value| Complex64::new(value, 0.0)))
        .collect())
}

fn is_real(root: Complex64) -> bool {
    root.im == 0.0
}

/// Returns the index of the next pole to pair: the one closest to the unit
/// circle, or to the imaginary axis for an analog filter. Ties go to the first.
fn worst(poles: &[Complex64], analog: bool) -> usize {
    let distance = |pole: &Complex64| {
        if analog {
            pole.re.abs()
        } else {
            (1.0 - abs(*pole)).abs()
        }
    };
    (0..poles.len())
        .reduce(|best, index| {
            if distance(&poles[index]) < distance(&poles[best]) {
                index
            } else {
                best
            }
        })
        .unwrap_or(0)
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Real,
    Complex,
    Any,
}

/// Returns the index of the root nearest to `target` among the roots of `kind`.
fn nearest(roots: &[Complex64], target: Complex64, kind: Kind) -> Result<usize> {
    let mut order: Vec<usize> = (0..roots.len()).collect();
    order.sort_by(|left, right| abs(roots[*left] - target).total_cmp(&abs(roots[*right] - target)));
    order
        .into_iter()
        .find(|index| match kind {
            Kind::Any => true,
            Kind::Real => is_real(roots[*index]),
            Kind::Complex => !is_real(roots[*index]),
        })
        .ok_or_else(|| invalid("no root of the needed kind is left to pair"))
}

/// Builds one section from at most two zeros and two poles, right-aligned in
/// the row.
fn single(zeros: &[Complex64], poles: &[Complex64]) -> Result<[f64; 6]> {
    let numerator = poly(zeros)?;
    let denominator = poly(poles)?;
    let mut section = [0.0; 6];
    section[3 - numerator.len()..3].copy_from_slice(&numerator);
    section[6 - denominator.len()..].copy_from_slice(&denominator);
    Ok(section)
}

/// Converts zeros, poles and gain to second-order sections.
///
/// SciPy's defaults are [`Pairing::Nearest`] for a digital filter and
/// [`Pairing::Minimal`] for an analog one. An analog row is in powers of `s`.
///
/// # Order of the sections
///
/// Each section holds poles and zeros that lie near each other, and conjugate pairs
/// stay together. The section with poles nearest the unit circle, or the imaginary
/// axis for an analog filter, runs last. The first section carries the overall gain.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
///
/// * `analog` is set with a pairing other than [`Pairing::Minimal`].
/// * A minimal pairing has more zeros than poles.
/// * A complex root has no conjugate.
pub fn zpk2sos(zpk: &Zpk, pairing: Pairing, analog: bool) -> Result<Vec<[f64; 6]>> {
    if analog && pairing != Pairing::Minimal {
        return Err(invalid(
            "an analog conversion to sections needs the minimal pairing",
        ));
    }
    let gain = zpk.gain;
    if zpk.zeros.is_empty() && zpk.poles.is_empty() {
        return Ok(vec![if analog {
            [0.0, 0.0, gain, 0.0, 0.0, 1.0]
        } else {
            [gain, 0.0, 0.0, 1.0, 0.0, 0.0]
        }]);
    }
    let mut zeros = zpk.zeros.clone();
    let mut poles = zpk.poles.clone();
    let origin = Complex64::new(0.0, 0.0);
    let count = if pairing == Pairing::Minimal {
        if poles.len() < zeros.len() {
            return Err(invalid(
                "a minimal pairing needs at least as many poles as zeros",
            ));
        }
        poles.len().div_ceil(2)
    } else {
        poles.resize(poles.len().max(zeros.len()), origin);
        zeros.resize(poles.len(), origin);
        if poles.len() % 2 == 1 && pairing == Pairing::Nearest {
            poles.push(origin);
            zeros.push(origin);
        }
        poles.len().div_ceil(2)
    };
    let mut zeros = representatives(&zeros)?;
    let mut poles = representatives(&poles)?;
    let mut sections = vec![[0.0; 6]; count];
    for section in sections.iter_mut().rev() {
        let first = poles.remove(worst(&poles, analog));
        let real_poles = poles.iter().filter(|pole| is_real(**pole)).count();
        *section = if is_real(first) && real_poles == 0 {
            // The last real-valued pole.
            if pairing != Pairing::Minimal {
                let zero = zeros.remove(nearest(&zeros, first, Kind::Real)?);
                single(&[zero, origin], &[first, origin])?
            } else if !zeros.is_empty() {
                let zero = zeros.remove(nearest(&zeros, first, Kind::Real)?);
                single(&[zero], &[first])?
            } else {
                single(&[], &[first])?
            }
        } else if poles.len() + 1 == zeros.len()
            && !is_real(first)
            && real_poles == 1
            && zeros.iter().filter(|zero| is_real(**zero)).count() == 1
        {
            // One real-valued pole and one real-valued zero are left for a later
            // section, so this complex pole takes a complex zero.
            let zero = zeros.remove(nearest(&zeros, first, Kind::Complex)?);
            single(&[zero, zero.conj()], &[first, first.conj()])?
        } else {
            let second = if is_real(first) {
                let real: Vec<usize> = (0..poles.len()).filter(|i| is_real(poles[*i])).collect();
                let candidates: Vec<Complex64> = real.iter().map(|i| poles[*i]).collect();
                poles.remove(real[worst(&candidates, analog)])
            } else {
                first.conj()
            };
            if zeros.is_empty() {
                single(&[], &[first, second])?
            } else {
                let zero = zeros.remove(nearest(&zeros, first, Kind::Any)?);
                if !is_real(zero) {
                    single(&[zero, zero.conj()], &[first, second])?
                } else if zeros.is_empty() {
                    single(&[zero], &[first, second])?
                } else {
                    let other = zeros.remove(nearest(&zeros, first, Kind::Real)?);
                    single(&[zero, other], &[first, second])?
                }
            }
        };
    }
    if !poles.is_empty() || !zeros.is_empty() {
        return Err(invalid("roots were left over after pairing"));
    }
    for coefficient in sections[0].iter_mut().take(3) {
        *coefficient *= gain;
    }
    Ok(sections)
}

/// Converts digital zeros, poles and gain to sections with
/// [`Pairing::Nearest`]. A design whose poles are not strictly stable returns an
/// error.
pub(crate) fn from_zpk(zpk: &Zpk) -> Result<Vec<[f64; 6]>> {
    if zpk.poles.is_empty() {
        return Err(invalid("a filter needs at least one pole"));
    }
    if zpk.zeros.len() > zpk.poles.len() {
        return Err(invalid("more zeros than poles is not a realizable filter"));
    }
    if !zpk.gain.is_finite()
        || zpk
            .zeros
            .iter()
            .chain(&zpk.poles)
            .any(|root| !root.re.is_finite() || !root.im.is_finite())
    {
        return Err(invalid("the design produced a non-finite root or gain"));
    }
    let sections = zpk2sos(zpk, Pairing::Nearest, false)?;
    if !sections.iter().flatten().all(|value| value.is_finite()) {
        return Err(invalid("a section coefficient is not finite"));
    }
    for section in &sections {
        // The Jury conditions of `validate_sections`.
        if section[5].abs() >= 1.0
            || 1.0 + section[4] + section[5] <= 0.0
            || 1.0 - section[4] + section[5] <= 0.0
        {
            return Err(invalid(
                "the design is numerically unstable at this order, so use a lower order or a wider band",
            ));
        }
    }
    Ok(sections)
}

/// Converts a transfer function in powers of `z^-1` to second-order sections, paired with
/// [`Pairing::Nearest`]. Check their stability with [`crate::validate_sections`].
///
/// Each leading zero of `numerator` stays a one-sample delay. SciPy's `tf2sos` drops it.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when either list is
/// empty, when a coefficient is not finite, or when `denominator[0]` is zero.
/// Returns the same error when the numerator is all zeros, or when the roots do
/// not come in conjugate pairs. Returns
/// [`DspError::Kernel`](crate::DspError::Kernel) when
/// a root solve fails.
pub fn tf2sos(numerator: &[f64], denominator: &[f64]) -> Result<Vec<[f64; 6]>> {
    if numerator.is_empty() || denominator.is_empty() {
        return Err(invalid(
            "a transfer function needs a numerator and a denominator",
        ));
    }
    if !numerator
        .iter()
        .chain(denominator)
        .all(|value| value.is_finite())
    {
        return Err(invalid("a transfer function coefficient is not finite"));
    }
    if denominator[0] == 0.0 {
        return Err(invalid(
            "the first denominator coefficient must not be zero",
        ));
    }
    let length = numerator.len().max(denominator.len());
    let extend = |values: &[f64]| {
        let mut extended = values.to_vec();
        extended.resize(length, 0.0);
        extended
    };
    let numerator = extend(numerator);
    let denominator = extend(denominator);
    let first = numerator
        .iter()
        .position(|value| *value != 0.0)
        .ok_or_else(|| invalid("the numerator is all zeros"))?;
    let mut sections = zpk2sos(
        &Zpk {
            zeros: polyroots(&numerator[first..])?,
            poles: polyroots(&denominator)?,
            gain: numerator[first] / denominator[0],
        },
        Pairing::Nearest,
        false,
    )?;
    // Pairing adds one zero at the origin per leading zero of `numerator`, which
    // removes that delay. Each puts a trailing zero in a section's numerator.
    // Shifting that numerator right restores the delay.
    let mut delay = first;
    for section in &mut sections {
        while delay > 0 && section[2] == 0.0 {
            section.copy_within(0..2, 1);
            section[0] = 0.0;
            delay -= 1;
        }
    }
    Ok(sections)
}
