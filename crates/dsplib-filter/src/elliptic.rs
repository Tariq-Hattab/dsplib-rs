// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Elliptic (Cauer) prototypes with ripple in both bands.
//!
//! The code follows SciPy's `ellipap` and its helpers. The equations come from
//! S. J. Orfanidis, "Lecture Notes on Elliptic Filter Design" (2006).

use num_complex::Complex64;
use spec_math::Ellip;
use spec_math::cephes64::ellpk;

use crate::Result;
use crate::primitives::design::arithmetic::{div, mul, prod, sum8};
use crate::primitives::design::iir::iir_design::Family;
use crate::primitives::design::iir::iirfilter::{
    BandType, Domain, IirCoefficients, IirOutput, iirfilter,
};
use crate::primitives::design::representation::Zpk;
use dsplib_core::invalid;

/// Designs an elliptic [`iirfilter`] with `ripple_db` of passband ripple and
/// `stop_db` of stopband attenuation.
///
/// # Errors
///
/// Returns the errors of [`iirfilter`].
pub fn ellip(
    order: usize,
    ripple_db: f64,
    stop_db: f64,
    wn: &[f64],
    band: BandType,
    domain: Domain,
    output: IirOutput,
) -> Result<IirCoefficients> {
    iirfilter(
        order,
        wn,
        Family::Elliptic { ripple_db, stop_db },
        band,
        domain,
        output,
    )
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-SnippetCopyrightText: 2003 SciPy Developers
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
/// A Jacobi `sn` at or below this counts as zero. A pole counts as real-valued
/// when its imaginary part is that small relative to the norm of all poles.
const EPSILON: f64 = 2e-16;

/// The most Landen steps before the modulus reaches zero. Each step roughly
/// squares the modulus, so ten cover every modulus below one.
const LANDEN_STEPS: usize = 10;

/// Computes the complete elliptic integral of the first kind at parameter `m = k^2`, with
/// the CEPHES port in `spec_math`.
fn ellipk(m: f64) -> f64 {
    m.ellip_k()
}

/// Computes the Jacobi functions `sn`, `cn` and `dn` at `u` with parameter `m`, with the
/// CEPHES port in `spec_math`.
fn jacobi(u: f64, m: f64) -> (f64, f64, f64) {
    let out = u.ellip_j(m);
    (out.sn, out.cn, out.dn)
}

/// Computes `10^x - 1` through `exp_m1`, so a small `x` keeps its digits.
fn pow10m1(x: f64) -> f64 {
    (std::f64::consts::LN_10 * x).exp_m1()
}

/// Solves the degree equation for `m = k^2` from the squared selectivity
/// `m1 = k1^2`.
fn degree(order: usize, m1: f64) -> f64 {
    // `ellpk(m1)` is `K` at parameter `1 - m1`, without forming `1 - m1`.
    let nome1 = (-std::f64::consts::PI * ellpk(m1) / ellipk(m1)).exp();
    let nome = nome1.powf(1.0 / order as f64);
    let numerator = sum8(std::array::from_fn(|m| nome.powf((m * (m + 1)) as f64)));
    let denominator = 1.0
        + 2.0
            * sum8(std::array::from_fn(|m| {
                nome.powf(((m + 1) * (m + 1)) as f64)
            }));
    16.0 * nome * (numerator / denominator).powf(4.0)
}
// SPDX-SnippetEnd

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2007, 2011 David Schultz <das@FreeBSD.ORG>
// SPDX-SnippetCopyrightText: 2012 Stephen Montgomery-Smith <stephen@FreeBSD.ORG>
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-2-Clause
/// Computes the imaginary part of `asin(j x)` for a real-valued `x`, which is
/// the inverse hyperbolic sine of `x`.
///
/// The code follows FreeBSD's `casinh`, as NumPy uses it.
fn asinh_of_imaginary(x: f64) -> f64 {
    // sqrt(6 * DBL_EPSILON).
    const SQRT_6_EPSILON: f64 = 3.650_024_149_988_857e-8;
    let ax = x.abs();
    let rx = if ax > 1.0 / f64::EPSILON {
        ax.ln() + std::f64::consts::LN_2
    } else if ax < SQRT_6_EPSILON / 4.0 {
        ax
    } else {
        let r = ax.hypot(1.0);
        let s = ax.hypot(-1.0);
        let a = ((r + s) / 2.0).max(1.0);
        if a < 10.0 {
            if ax >= f64::EPSILON {
                let half = |hypotenuse: f64| ax * ax / (hypotenuse + 1.0) / 2.0;
                let am1 = half(r) + half(s);
                (am1 + (am1 * (a + 1.0)).sqrt()).ln_1p()
            } else {
                ax
            }
        } else {
            (a + (a * a - 1.0).sqrt()).ln()
        }
    };
    rx.copysign(x)
}
// SPDX-SnippetEnd

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-SnippetCopyrightText: 2003 SciPy Developers
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
/// Computes the inverse Jacobi `sc` at `w`, which is `F(atan(w), k1')` with `m1 = k1^2`,
/// by descending Landen transformations.
///
/// It is the imaginary part of the inverse `sn` at `j w`.
fn inverse_jacobi_sc(w: f64, m1: f64) -> Result<f64> {
    let complement = |k: f64| ((1.0 - k) * (1.0 + k)).powf(0.5);
    let mut moduli = vec![m1.powf(0.5)];
    if moduli[0] >= 1.0 {
        return Err(invalid("the elliptic selectivity must be below one"));
    }
    while let Some(&modulus) = moduli.last().filter(|modulus| **modulus != 0.0) {
        if moduli.len() > LANDEN_STEPS {
            return Err(invalid(
                "the Landen transformation of the elliptic selectivity did not converge",
            ));
        }
        let prime = complement(modulus);
        moduli.push((1.0 - prime) / (1.0 + prime));
    }
    let quarter = moduli[1..]
        .iter()
        .map(|modulus| 1.0 + modulus)
        .reduce(|product, factor| product * factor)
        .unwrap_or(1.0)
        * std::f64::consts::PI
        / 2.0;
    // The argument stays on the imaginary axis: each step maps `j y` to
    // `j 2y / ((1 + k') (1 + sqrt(1 + (k y)^2)))`.
    let mut imaginary = w;
    for pair in moduli.windows(2) {
        let scaled = pair[0] * imaginary;
        let root = (1.0 + scaled * scaled).powf(0.5);
        imaginary = 2.0 * imaginary / ((1.0 + pair[1]) * (1.0 + root));
    }
    Ok(quarter * (2.0 / std::f64::consts::PI * asinh_of_imaginary(imaginary)))
}

/// Returns the elliptic prototype with `ripple_db` of passband ripple and
/// `stop_db` of stopband attenuation. The passband edge is at 1 rad/s.
///
/// Matches SciPy's `ellipap`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
///
/// * `order` is zero.
/// * Either level is not positive and finite, or `stop_db` is not above
///   `ripple_db`.
/// * The design equations have no solution.
pub fn elliptic_prototype(order: usize, ripple_db: f64, stop_db: f64) -> Result<Zpk> {
    if order == 0 {
        return Err(invalid("filter order must be positive"));
    }
    if !(ripple_db.is_finite() && ripple_db > 0.0) {
        return Err(invalid(
            "elliptic passband ripple must be positive decibels",
        ));
    }
    if !(stop_db.is_finite() && stop_db > 0.0) {
        return Err(invalid(
            "elliptic stopband attenuation must be positive decibels",
        ));
    }
    if stop_db <= ripple_db {
        return Err(invalid(
            "elliptic stopband attenuation must exceed the passband ripple",
        ));
    }
    // A first-order elliptic filter is one real-valued pole with no finite zero. The pole
    // gives `ripple_db` of loss at the passband edge.
    if order == 1 {
        let pole = -(1.0 / pow10m1(0.1 * ripple_db)).sqrt();
        return Ok(Zpk {
            zeros: Vec::new(),
            poles: vec![Complex64::new(pole, 0.0)],
            gain: -pole,
        });
    }
    let epsilon_squared = pow10m1(0.1 * ripple_db);
    let epsilon = epsilon_squared.sqrt();
    let m1 = epsilon_squared / pow10m1(0.1 * stop_db);
    if !(m1 > 0.0 && m1 < 1.0) {
        return Err(invalid(
            "the requested ripple and attenuation do not define an elliptic filter",
        ));
    }
    let m = degree(order, m1);
    if !(m > 0.0 && m < 1.0) {
        return Err(invalid(
            "the elliptic degree equation has no solution at this order and selectivity",
        ));
    }
    let quarter = ellipk(m);
    // An odd order includes the node at index zero. Its zero lies at infinity and
    // is left out. Its pole is the only real-valued one.
    let nodes: Vec<(f64, f64, f64)> = (1 - order % 2..order)
        .step_by(2)
        .map(|index| jacobi(index as f64 * quarter / order as f64, m))
        .collect();
    let root = m.sqrt();
    let upper: Vec<Complex64> = nodes
        .iter()
        .filter(|(sn, _, _)| sn.abs() > EPSILON)
        .map(|(sn, _, _)| {
            mul(
                Complex64::new(0.0, 1.0),
                Complex64::new(1.0 / (root * sn), 0.0),
            )
        })
        .collect();
    let zeros: Vec<Complex64> = upper
        .iter()
        .copied()
        .chain(upper.iter().map(Complex64::conj))
        .collect();

    let damping = quarter * inverse_jacobi_sc(1.0 / epsilon, m1)? / (order as f64 * ellipk(m1));
    let (sv, cv, dv) = jacobi(damping, 1.0 - m);
    let nodes: Vec<Complex64> = nodes
        .iter()
        .map(|(sn, cn, dn)| {
            let numerator = Complex64::new(cn * dn * sv * cv, sn * dv);
            let denominator = 1.0 - (dn * sv) * (dn * sv);
            div(-numerator, Complex64::new(denominator, 0.0))
        })
        .collect();
    let scale = nodes.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
    let poles: Vec<Complex64> = if order % 2 == 1 {
        let complex = nodes
            .iter()
            .filter(|pole| pole.im.abs() > EPSILON * scale)
            .map(Complex64::conj);
        nodes.iter().copied().chain(complex).collect()
    } else {
        nodes
            .iter()
            .copied()
            .chain(nodes.iter().map(Complex64::conj))
            .collect()
    };
    if poles.len() != order {
        return Err(invalid(
            "the elliptic prototype produced the wrong number of poles",
        ));
    }
    if poles
        .iter()
        .any(|pole| pole.re >= 0.0 || !pole.norm().is_finite())
    {
        return Err(invalid("the elliptic prototype produced an unstable pole"));
    }
    // The passband peaks are unity: an odd order starts at a peak, an even one
    // at the bottom of the ripple band.
    let mut gain = div(
        prod(poles.iter().map(|pole| -pole)),
        prod(zeros.iter().map(|zero| -zero)),
    )
    .re;
    if order.is_multiple_of(2) {
        gain /= (1.0 + epsilon_squared).sqrt();
    }
    if !(gain.is_finite() && gain > 0.0) {
        return Err(invalid("the elliptic prototype produced a non-finite gain"));
    }
    Ok(Zpk { zeros, poles, gain })
}
// SPDX-SnippetEnd

#[cfg(test)]
mod tests {
    use super::*;

    /// `|H(j omega)|` of the analog zero-pole-gain form, gain excluded.
    fn shape(zeros: &[Complex64], poles: &[Complex64], omega: f64) -> f64 {
        let point = Complex64::new(0.0, omega);
        let numerator: f64 = zeros.iter().map(|zero| (point - zero).norm()).product();
        let denominator: f64 = poles.iter().map(|pole| (point - pole).norm()).product();
        numerator / denominator
    }

    /// The magnitude of the prototype in decibels, gain included.
    fn response(zpk: &Zpk, omega: f64) -> f64 {
        20.0 * (zpk.gain * shape(&zpk.zeros, &zpk.poles, omega)).log10()
    }

    #[test]
    fn the_passband_ripples_between_zero_and_exactly_the_requested_ripple() {
        for ripple_db in [0.1_f64, 0.5, 1.0, 3.0] {
            for order in 2..=10 {
                let zpk = elliptic_prototype(order, ripple_db, 60.0).unwrap();
                let band: Vec<f64> = (0..=4000).map(|index| index as f64 / 4000.0).collect();
                let values: Vec<f64> = band.iter().map(|w| response(&zpk, *w)).collect();
                let highest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
                assert!(
                    highest <= 1e-9,
                    "order {order} ripple {ripple_db}: passband peaked at {highest} dB"
                );
                assert!(
                    (lowest + ripple_db).abs() < 1e-6,
                    "order {order} ripple {ripple_db}: passband floor was {lowest} dB"
                );
                // The loss at the passband edge equals the ripple.
                assert!(
                    (response(&zpk, 1.0) + ripple_db).abs() < 1e-6,
                    "order {order}: the edge was {} dB",
                    response(&zpk, 1.0)
                );
            }
        }
    }

    #[test]
    fn the_stopband_is_equiripple_at_exactly_the_requested_attenuation() {
        for stop_db in [40.0_f64, 60.0, 80.0] {
            for order in 2..=10 {
                let zpk = elliptic_prototype(order, 1.0, stop_db).unwrap();
                // The stopband begins at 1/k, the reciprocal of the modulus.
                let m = degree(order, {
                    let ep = (10.0_f64.powf(0.1) - 1.0).sqrt();
                    let es = (10.0_f64.powf(0.1 * stop_db) - 1.0).sqrt();
                    (ep / es).powi(2)
                });
                let edge = 1.0 / m.sqrt();
                let band: Vec<f64> = (0..=4000)
                    .map(|index| edge + index as f64 * (200.0 * edge - edge) / 4000.0)
                    .collect();
                let highest = band
                    .iter()
                    .map(|w| response(&zpk, *w))
                    .fold(f64::NEG_INFINITY, f64::max);
                assert!(
                    (highest + stop_db).abs() < 1e-3,
                    "order {order} floor {stop_db}: stopband peaked at {highest} dB"
                );
            }
        }
    }

    #[test]
    fn an_elliptic_transition_is_never_wider_than_a_chebyshev_one() {
        // At equal order, ripple and attenuation, the elliptic stopband starts
        // earlier than Chebyshev I's.
        for order in 3..=9 {
            let ellip = elliptic_prototype(order, 1.0, 60.0).unwrap();
            let cheby = crate::chebyshev::chebyshev_i_prototype(order, 1.0).unwrap();
            let reaches = |zpk: &Zpk| {
                let mut omega = 1.0_f64;
                for _ in 0..100_000 {
                    if response(zpk, omega) <= -60.0 {
                        return omega;
                    }
                    omega *= 1.0001;
                }
                f64::INFINITY
            };
            let fast = reaches(&ellip);
            let slow = reaches(&cheby);
            assert!(
                fast < slow,
                "order {order}: elliptic reached -60 dB at {fast}, Chebyshev I at {slow}"
            );
        }
    }

    #[test]
    fn every_pole_is_stable_and_the_roots_are_conjugate_symmetric() {
        for order in 1..=12 {
            let zpk = elliptic_prototype(order, 0.5, 50.0).unwrap();
            assert_eq!(zpk.poles.len(), order, "order {order} pole count");
            assert!(zpk.poles.iter().all(|pole| pole.re < 0.0), "order {order}");
            let imaginary: f64 = zpk.poles.iter().map(|pole| pole.im).sum();
            assert!(imaginary.abs() < 1e-9, "order {order} poles not symmetric");
            let zero_sum: f64 = zpk.zeros.iter().map(|zero| zero.im).sum();
            assert!(zero_sum.abs() < 1e-9, "order {order} zeros not symmetric");
            // An odd order keeps one zero at infinity, so it has one fewer pair.
            let expected_zeros = if order.is_multiple_of(2) {
                order
            } else {
                order - 1
            };
            assert_eq!(zpk.zeros.len(), expected_zeros, "order {order} zero count");
        }
    }

    #[test]
    fn impossible_ripple_and_attenuation_combinations_are_rejected() {
        assert!(elliptic_prototype(0, 1.0, 60.0).is_err());
        assert!(elliptic_prototype(4, 0.0, 60.0).is_err());
        assert!(elliptic_prototype(4, 1.0, 0.0).is_err());
        assert!(elliptic_prototype(4, 60.0, 1.0).is_err());
        assert!(elliptic_prototype(4, f64::NAN, 60.0).is_err());
    }
}
