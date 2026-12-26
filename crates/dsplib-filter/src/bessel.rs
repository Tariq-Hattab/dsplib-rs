// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The Bessel-Thomson low-pass prototype, by the method of SciPy's `besselap`.
//!
//! The poles come from the modified Bessel function `K` of half-integer order. This
//! avoids the poorly conditioned coefficients of the Bessel polynomial.

use num_complex::Complex64;

use crate::Result;
use crate::primitives::design::arithmetic::{abs, div, mul, prod};
use crate::primitives::design::iir::iir_design::Family;
use crate::primitives::design::iir::iirfilter::{
    BandType, Domain, IirCoefficients, IirOutput, iirfilter,
};
use crate::primitives::design::representation::Zpk;
use dsplib_core::invalid;

/// Designs a Bessel [`iirfilter`]. `norm` sets what the critical frequency
/// means.
///
/// SciPy's default is [`BesselNorm::Phase`].
///
/// # Errors
///
/// Returns the errors of [`iirfilter`].
pub fn bessel(
    order: usize,
    wn: &[f64],
    band: BandType,
    domain: Domain,
    output: IirOutput,
    norm: BesselNorm,
) -> Result<IirCoefficients> {
    iirfilter(order, wn, Family::Bessel { norm }, band, domain, output)
}

/// The tolerance for the Aberth and Newton steps and for the sum of the zeros.
const ZERO_TOLERANCE: f64 = 1e-15;

/// The iteration limit for the Aberth and Newton steps.
const ZERO_ITERATIONS: usize = 50;

/// What the cutoff frequency means for a Bessel design.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum BesselNorm {
    /// The cutoff is the half-power frequency, as for a Butterworth design.
    /// SciPy calls this `norm='mag'`.
    #[default]
    Magnitude,
    /// The group delay at zero frequency is the reciprocal of the cutoff in
    /// radians per second. SciPy calls this `norm='delay'`.
    Delay,
    /// The phase reaches half its final shift at the cutoff. The response at high
    /// frequencies approaches that of a Butterworth filter. SciPy calls this
    /// `norm='phase'`. It is the default in SciPy, and therefore in MNE.
    Phase,
}

/// Returns starting points for the zeros of the Bessel polynomial of degree
/// `n`, from the fit of Campos and Calderon (2011).
fn campos_zeros(n: usize) -> Vec<Complex64> {
    if n == 1 {
        return vec![Complex64::new(-1.0, 0.0)];
    }
    let poly = |x: f64, ascending: &[f64]| ascending.iter().rev().fold(0.0, |sum, c| sum * x + c);
    let order = n as f64;
    let s = poly(order, &[0.0, 0.0, 2.0, 0.0, -3.0, 1.0]);
    let b3 = poly(order, &[16.0, -8.0]) / s;
    let b2 = poly(order, &[-24.0, -12.0, 12.0]) / s;
    let b1 = poly(order, &[8.0, 24.0, -12.0, -2.0]) / s;
    let b0 = poly(order, &[0.0, -6.0, 0.0, 5.0, -1.0]) / s;
    let r = poly(order, &[0.0, 0.0, 2.0, 1.0]);
    let a1 = poly(order, &[-6.0, -6.0]) / r;
    let a2 = 6.0 / r;
    (1..=n)
        .map(|k| {
            let k = k as f64;
            Complex64::new(poly(k, &[0.0, a1, a2]), poly(k, &[b0, b1, b2, b3]))
        })
        .collect()
}

/// Evaluates the scaled modified Bessel function `K[v](z) exp(z)` for `n >= 1`.
/// For stability, reflect points in the left half-plane into the right half-plane.
///
/// ```text
/// K[v](-w) = exp(s i pi v) K[v](w) + s i pi I[v](w)
/// ```
///
/// where:
///
/// * `w = -z` is the reflected argument. All quantities are dimensionless.
/// * `v` takes the orders `n - 1/2`, `n + 1/2` and `n + 3/2`.
/// * `I` and `K` are the modified Bessel functions of the first and second kind.
/// * `i` is the imaginary unit. The sign `s` is -1 for `Im(z) >= 0` and 1 otherwise.
fn scaled_bessel_k(n: usize, z: Complex64) -> [Complex64; 3] {
    let rising = |w: Complex64| {
        let mut k = Vec::with_capacity(n + 2);
        k.push((std::f64::consts::PI / (2.0 * w)).sqrt());
        k.push(k[0] * (1.0 + 1.0 / w));
        for j in 1..=n {
            k.push(k[j - 1] + k[j] * ((2 * j + 1) as f64 / w));
        }
        k
    };
    if z.re >= 0.0 {
        let k = rising(z);
        return [k[n - 1], k[n], k[n + 1]];
    }
    let w = -z;
    let k = rising(w);
    // `i[j]` is `I` of order `j + 1/2`, up to one common factor.
    let mut i = vec![Complex64::ZERO; n + 2];
    let (mut above, mut at) = (Complex64::ZERO, Complex64::ONE);
    for j in (0..=2 * n + 30).rev() {
        if j <= n + 1 {
            i[j] = at;
        }
        let below = above + at * ((2 * j + 1) as f64 / w);
        above = std::mem::replace(&mut at, below);
    }
    // The factor comes from `I[1/2](w) exp(-w) = sqrt(2 / (pi w)) (1 - exp(-2 w)) / 2`.
    let decay = (-2.0 * w).exp();
    let factor = (2.0 / (std::f64::consts::PI * w)).sqrt() * (1.0 - decay) / 2.0 / i[0];
    let turn = Complex64::new(0.0, if z.im >= 0.0 { -1.0 } else { 1.0 });
    [n - 1, n, n + 1].map(|j| {
        let parity = if j % 2 == 0 { 1.0 } else { -1.0 };
        turn * (parity * k[j] * decay + std::f64::consts::PI * i[j] * factor)
    })
}

/// Computes the scaled `K[n + 1/2](1 / x)` and its derivative in `x`.
fn bessel_k_and_slope(n: usize, x: Complex64) -> (Complex64, Complex64) {
    let [below, at, above] = scaled_bessel_k(n, 1.0 / x);
    let square = x * x;
    (
        at,
        below / (2.0 * square) - at / square + above / (2.0 * square),
    )
}

/// Computes the zeros of the Bessel polynomial of degree `n`, by the
/// Aberth-Ehrlich method and then Newton's method on each zero.
fn bessel_zeros(n: usize) -> Result<Vec<Complex64>> {
    let mut x = campos_zeros(n);
    let mut converged = false;
    for _ in 0..ZERO_ITERATIONS {
        let alpha: Vec<Complex64> = x
            .iter()
            .map(|&point| {
                let (value, slope) = bessel_k_and_slope(n, point);
                -value / slope
            })
            .collect();
        let next: Vec<Complex64> = (0..n)
            .map(|k| {
                let after: Complex64 = x[k + 1..].iter().map(|other| 1.0 / (x[k] - other)).sum();
                let before: Complex64 = x[..k].iter().map(|other| 1.0 / (x[k] - other)).sum();
                x[k] + alpha[k] / (1.0 + alpha[k] * (after + before))
            })
            .collect();
        x = next;
        if x.iter().any(|point| !point.is_finite()) {
            return Err(invalid("the Bessel root search failed at this order"));
        }
        if alpha.iter().all(|step| step.norm() <= ZERO_TOLERANCE) {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(invalid("the Bessel zeros did not converge"));
    }
    for point in &mut x {
        *point = newton(n, *point)?;
    }
    let mirrored: Vec<Complex64> = x
        .iter()
        .zip(x.iter().rev())
        .map(|(point, mirror)| (point + mirror.conj()) / 2.0)
        .collect();
    let sum: Complex64 = mirrored.iter().sum();
    if (sum + 1.0).norm() > ZERO_TOLERANCE {
        return Err(invalid("the Bessel zeros are inaccurate at this order"));
    }
    Ok(mirrored)
}

/// Refines one zero from `start` by Newton's method with the exact derivative.
fn newton(n: usize, start: Complex64) -> Result<Complex64> {
    let mut point = start;
    for _ in 0..ZERO_ITERATIONS {
        let (value, slope) = bessel_k_and_slope(n, point);
        if value == Complex64::ZERO || slope == Complex64::ZERO {
            return Ok(point);
        }
        let next = point - value / slope;
        if (next - point).norm() <= ZERO_TOLERANCE {
            return Ok(next);
        }
        point = next;
    }
    Err(invalid("the Bessel zeros did not converge"))
}

/// Returns the Bessel prototype of `order`, normalized by `norm`.
///
/// The poles have the same order as those of SciPy's `besselap`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `order` is
/// outside 1 to 150, when the zeros or the normalization do not converge,
/// or when a pole or the gain is nonfinite.
pub fn bessel_prototype(order: usize, norm: BesselNorm) -> Result<Zpk> {
    if order == 0 {
        return Err(invalid("Bessel order must be at least one"));
    }
    // All three normalizations use (2n - 1)!!. The first value above f64::MAX is 301!!.
    if order > 150 {
        return Err(invalid("the Bessel polynomial constant exceeds f64"));
    }
    let mut poles: Vec<Complex64> = bessel_zeros(order)?
        .into_iter()
        .map(|zero| 1.0 / zero)
        .collect();
    // The constant term of the polynomial, `(2N)! / (2^N N!)`.
    let last = constant_term(order);
    let gain = match norm {
        BesselNorm::Delay => last,
        BesselNorm::Magnitude => {
            let factor = norm_factor(&poles, last)?;
            for pole in &mut poles {
                *pole = div(*pole, Complex64::new(factor, 0.0));
            }
            factor.powf(-(order as f64)) * last
        }
        BesselNorm::Phase => {
            let factor = 10.0_f64.powf(-last.log10() / order as f64);
            for pole in &mut poles {
                *pole = mul(*pole, Complex64::new(factor, 0.0));
            }
            1.0
        }
    };
    if !gain.is_finite() || poles.iter().any(|pole| !pole.norm().is_finite()) {
        return Err(invalid("the Bessel prototype produced a non-finite gain"));
    }
    Ok(Zpk {
        zeros: Vec::new(),
        poles,
        gain,
    })
}

/// Computes `(2N)! / (2^N N!)`, the product of the odd numbers below `2N`.
///
/// The product is exact in integers. It is rounded once to the nearest `f64`,
/// with ties to even.
fn constant_term(order: usize) -> f64 {
    let mut limbs: Vec<u32> = vec![1];
    for k in 1..=order as u64 {
        let mut carry = 0_u64;
        for limb in &mut limbs {
            let value = u64::from(*limb) * (2 * k - 1) + carry;
            *limb = value as u32;
            carry = value >> 32;
        }
        if carry > 0 {
            limbs.push(carry as u32);
        }
    }
    let bit = |index: usize| (limbs[index / 32] >> (index % 32)) & 1 == 1;
    let top = limbs.len() - 1;
    let bits = 32 * top + (32 - limbs[top].leading_zeros() as usize);
    let shift = bits.saturating_sub(64);
    let mut head = (shift..bits)
        .rev()
        .fold(0_u64, |head, index| (head << 1) | u64::from(bit(index)));
    // The low bit records whether any discarded bit was set. This distinguishes ties from values
    // just above them.
    if (0..shift).any(bit) {
        head |= 1;
    }
    head as f64 * 2.0_f64.powi(shift as i32)
}

/// Computes the frequency where the delay-normalized prototype is at half
/// power, by secant iteration from 1.5.
fn norm_factor(poles: &[Complex64], gain: f64) -> Result<f64> {
    const TOLERANCE: f64 = 1.48e-8;
    let cutoff = |omega: f64| {
        let denominator = prod(poles.iter().map(|pole| Complex64::new(0.0, omega) - pole));
        abs(div(Complex64::new(gain, 0.0), denominator)) - 1.0 / 2.0_f64.sqrt()
    };
    let mut p0 = 1.5_f64;
    let mut p1 = p0 * (1.0 + 1e-4) + 1e-4;
    let (mut q0, mut q1) = (cutoff(p0), cutoff(p1));
    if q1.abs() < q0.abs() {
        std::mem::swap(&mut p0, &mut p1);
        std::mem::swap(&mut q0, &mut q1);
    }
    for _ in 0..50 {
        if q1 == q0 {
            if p1 != p0 {
                break;
            }
            return Ok((p1 + p0) / 2.0);
        }
        let next = if q1.abs() > q0.abs() {
            (-q0 / q1 * p1 + p0) / (1.0 - q0 / q1)
        } else {
            (-q1 / q0 * p0 + p1) / (1.0 - q1 / q0)
        };
        if (next - p1).abs() <= TOLERANCE {
            return Ok(next);
        }
        p0 = p1;
        q0 = q1;
        p1 = next;
        q1 = cutoff(p1);
    }
    Err(invalid("the Bessel normalization did not converge"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `|H(j omega)|` of an all-pole prototype with these poles, normalized to
    /// one at zero frequency.
    fn magnitude(poles: &[Complex64], omega: f64) -> f64 {
        let point = Complex64::new(0.0, omega);
        let denominator: f64 = poles.iter().map(|pole| (point - pole).norm()).product();
        let at_zero: f64 = poles.iter().map(|pole| pole.norm()).product();
        if denominator == 0.0 {
            f64::INFINITY
        } else {
            at_zero / denominator
        }
    }

    /// The group delay at zero frequency of an all-pole response:
    /// `sum(-Re p_k / |p_k|^2)`.
    fn dc_group_delay(poles: &[Complex64]) -> f64 {
        poles.iter().map(|pole| -pole.re / pole.norm_sqr()).sum()
    }

    #[test]
    fn the_constant_term_is_the_exact_double_factorial() {
        assert_eq!(constant_term(1), 1.0);
        assert_eq!(constant_term(4), 105.0);
        // Python `float((2 * n)! // (2 ** n * n!))`.
        assert_eq!(constant_term(24), 1.1925681927744342e+30);
        assert_eq!(constant_term(50), 2.7253921397507295e+78);
        assert!(constant_term(150).is_finite());
        assert!(constant_term(151).is_infinite());
        for order in [151, usize::MAX] {
            assert!(bessel_prototype(order, BesselNorm::Phase).is_err());
        }
    }

    #[test]
    fn high_order_bessel_prototypes_are_stable_and_normalized() {
        for order in 85..=135 {
            for norm in [BesselNorm::Delay, BesselNorm::Phase, BesselNorm::Magnitude] {
                let zpk = bessel_prototype(order, norm)
                    .unwrap_or_else(|error| panic!("order {order}, {norm:?}: {error}"));
                assert_eq!(zpk.poles.len(), order);
                assert!(zpk.poles.iter().all(|pole| pole.re < 0.0));
                let dc = zpk.poles.iter().map(|p| p.norm()).product::<f64>();
                assert!((zpk.gain / dc - 1.0).abs() < 1e-12, "{order}, {norm:?}");
                match norm {
                    BesselNorm::Delay => {
                        assert!((dc_group_delay(&zpk.poles) - 1.0).abs() < 1e-13);
                    }
                    BesselNorm::Phase => assert_eq!(zpk.gain, 1.0),
                    BesselNorm::Magnitude => {
                        let response = magnitude(&zpk.poles, 1.0);
                        assert!((response - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn every_supported_order_gives_stable_poles_of_unit_delay() {
        for order in 1..=84 {
            let zpk = bessel_prototype(order, BesselNorm::Delay).unwrap();
            assert_eq!(zpk.poles.len(), order);
            assert!(zpk.poles.iter().all(|pole| pole.re < 0.0), "order {order}");
            let delay = dc_group_delay(&zpk.poles);
            assert!((delay - 1.0).abs() < 1e-13, "order {order}: {delay}");
        }
    }

    #[test]
    fn magnitude_normalization_puts_half_power_at_one_radian() {
        for order in 1..=24 {
            let zpk = bessel_prototype(order, BesselNorm::Magnitude).unwrap();
            let response = magnitude(&zpk.poles, 1.0);
            assert!(
                (response - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12,
                "order {order}: magnitude at one radian was {response}"
            );
        }
    }

    #[test]
    fn phase_normalization_matches_the_reference_poles() {
        // SciPy 1.17.1 `besselap(n, 'phase')`, the upper-half poles and k = 1.
        let mut worst = 0.0_f64;
        for (order, expected) in [
            (1, vec![(-0.9999999999999998, 0.0)]),
            (
                4,
                vec![
                    (-0.9047587967882447, 0.27091873300387453),
                    (-0.6572111716718827, 0.830161435004873),
                ],
            ),
            (
                9,
                vec![
                    (-0.9154957797499037, 0.0),
                    (-0.8911217017079759, 0.25265809345821644),
                    (-0.8148021112269013, 0.50858156896315),
                    (-0.6743622686854763, 0.7730546212691185),
                    (-0.4331415561553621, 1.0600736701359301),
                ],
            ),
        ] {
            let zpk = bessel_prototype(order, BesselNorm::Phase).unwrap();
            assert!((zpk.gain - 1.0).abs() < 1e-12, "{order}: {}", zpk.gain);
            worst = worst.max((zpk.gain - 1.0).abs());
            for (re, im) in expected {
                let nearest = zpk
                    .poles
                    .iter()
                    .map(|p| (p - Complex64::new(re, im)).norm())
                    .fold(f64::INFINITY, f64::min);
                assert!(nearest < 1e-12, "{order}: ({re}, {im}) off by {nearest}");
                worst = worst.max(nearest);
            }
        }
        println!("MEASURED bessel::phase_normalization {worst:e}");
    }

    #[test]
    fn order_zero_is_rejected() {
        assert!(bessel_prototype(0, BesselNorm::Magnitude).is_err());
    }
}
