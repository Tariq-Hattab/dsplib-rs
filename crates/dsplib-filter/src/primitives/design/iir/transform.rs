// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Maps from an analog prototype at 1 rad/s to a target band, and from analog to digital.
//!
//! The functions match those with the same names in SciPy. The caller pre-warps the
//! edges before [`bilinear_zpk`].

use num_complex::Complex64;

use crate::Result;
use crate::primitives::design::arithmetic::{convolve, div, mul, prod, sqrt};
use crate::primitives::design::representation::Zpk;
use crate::primitives::design::representation::polynomial::normalize;
use dsplib_core::invalid;

/// Returns how many more poles than zeros the filter has.
fn relative_degree(zpk: &Zpk) -> Result<usize> {
    zpk.poles
        .len()
        .checked_sub(zpk.zeros.len())
        .ok_or_else(|| invalid("the transfer function must have at least as many poles as zeros"))
}

/// Returns the gain after a map that scales the response by `f` at every root:
/// `k * real(prod(f(z)) / prod(f(p)))`.
fn gain_change(zpk: &Zpk, f: impl Fn(&Complex64) -> Complex64) -> f64 {
    zpk.gain
        * div(
            prod(zpk.zeros.iter().map(&f)),
            prod(zpk.poles.iter().map(&f)),
        )
        .re
}

fn check_rate(sample_rate: f64) -> Result<()> {
    if !(sample_rate.is_finite() && sample_rate > 0.0) {
        return Err(invalid("the sampling rate must be positive and finite"));
    }
    Ok(())
}

/// Scales a low-pass prototype to a low-pass with edge `wo`, in radians per
/// second.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the filter has
/// more zeros than poles.
pub fn lp2lp_zpk(zpk: &Zpk, wo: f64) -> Result<Zpk> {
    let degree = relative_degree(zpk)?;
    let scale = Complex64::new(wo, 0.0);
    Ok(Zpk {
        zeros: zpk.zeros.iter().map(|zero| mul(*zero, scale)).collect(),
        poles: zpk.poles.iter().map(|pole| mul(*pole, scale)).collect(),
        gain: zpk.gain * wo.powf(degree as f64),
    })
}

/// Reflects a low-pass prototype into a high-pass with edge `wo`, in radians
/// per second.
///
/// Prototype zeros at infinity become zeros at the origin.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the filter has
/// more zeros than poles.
pub fn lp2hp_zpk(zpk: &Zpk, wo: f64) -> Result<Zpk> {
    let degree = relative_degree(zpk)?;
    let edge = Complex64::new(wo, 0.0);
    let mut zeros: Vec<Complex64> = zpk.zeros.iter().map(|zero| div(edge, *zero)).collect();
    zeros.extend(std::iter::repeat_n(Complex64::new(0.0, 0.0), degree));
    Ok(Zpk {
        zeros,
        poles: zpk.poles.iter().map(|pole| div(edge, *pole)).collect(),
        gain: gain_change(zpk, |root| -root),
    })
}

/// Each root `r` gives two roots offset by `sqrt(r² - wo²)` from `r`. Return all sums first,
/// followed by all differences.
fn split(roots: &[Complex64], wo: f64) -> Vec<Complex64> {
    let offsets: Vec<Complex64> = roots
        .iter()
        .map(|root| sqrt(mul(*root, *root) - wo.powf(2.0)))
        .collect();
    let plus = roots
        .iter()
        .zip(&offsets)
        .map(|(root, offset)| root + offset);
    let minus = roots
        .iter()
        .zip(&offsets)
        .map(|(root, offset)| root - offset);
    plus.chain(minus).collect()
}

/// Maps a low-pass prototype to a band-pass of width `bw` around the center
/// `wo`, both in radians per second.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the filter has
/// more zeros than poles.
pub fn lp2bp_zpk(zpk: &Zpk, wo: f64, bw: f64) -> Result<Zpk> {
    let degree = relative_degree(zpk)?;
    let scale = |root: &Complex64| {
        div(
            mul(*root, Complex64::new(bw, 0.0)),
            Complex64::new(2.0, 0.0),
        )
    };
    let zeros: Vec<Complex64> = zpk.zeros.iter().map(scale).collect();
    let poles: Vec<Complex64> = zpk.poles.iter().map(scale).collect();
    let mut zeros = split(&zeros, wo);
    zeros.extend(std::iter::repeat_n(Complex64::new(0.0, 0.0), degree));
    Ok(Zpk {
        zeros,
        poles: split(&poles, wo),
        gain: zpk.gain * bw.powf(degree as f64),
    })
}

/// Maps a low-pass prototype to a band-stop of width `bw` around the center
/// `wo`, both in radians per second.
///
/// Each prototype zero at infinity becomes a conjugate pair at `+-j wo`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the filter has
/// more zeros than poles.
pub fn lp2bs_zpk(zpk: &Zpk, wo: f64, bw: f64) -> Result<Zpk> {
    let degree = relative_degree(zpk)?;
    let half = Complex64::new(bw / 2.0, 0.0);
    let zeros: Vec<Complex64> = zpk.zeros.iter().map(|zero| div(half, *zero)).collect();
    let poles: Vec<Complex64> = zpk.poles.iter().map(|pole| div(half, *pole)).collect();
    let mut zeros = split(&zeros, wo);
    zeros.extend(std::iter::repeat_n(Complex64::new(0.0, wo), degree));
    zeros.extend(std::iter::repeat_n(Complex64::new(0.0, -wo), degree));
    Ok(Zpk {
        zeros,
        poles: split(&poles, wo),
        gain: gain_change(zpk, |root| -root),
    })
}

/// Maps an analog filter to a digital one at sampling rate `fs`.
///
/// Every finite root maps by `(2 fs + s) / (2 fs - s)`. The zeros at infinity
/// map to `z = -1`, which is Nyquist.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `fs` is not
/// positive and finite or the filter has more zeros than poles.
pub fn bilinear_zpk(zpk: &Zpk, fs: f64) -> Result<Zpk> {
    check_rate(fs)?;
    let degree = relative_degree(zpk)?;
    let twice = Complex64::new(2.0 * fs, 0.0);
    let map = |root: &Complex64| div(twice + root, twice - root);
    let mut zeros: Vec<Complex64> = zpk.zeros.iter().map(map).collect();
    zeros.extend(std::iter::repeat_n(Complex64::new(-1.0, 0.0), degree));
    Ok(Zpk {
        zeros,
        poles: zpk.poles.iter().map(map).collect(),
        gain: gain_change(zpk, |root| twice - root),
    })
}

/// Pre-warps a normalized edge, so that the bilinear map at a sampling rate of two
/// moves it to its target frequency.
///
/// `normalized` is the edge as a fraction of Nyquist, strictly between zero and one.
pub(crate) fn prewarp(normalized: f64) -> Result<f64> {
    if !(normalized.is_finite() && normalized > 0.0 && normalized < 1.0) {
        return Err(invalid(
            "every band edge must lie strictly between zero and the Nyquist frequency",
        ));
    }
    Ok(4.0 * (std::f64::consts::PI * normalized / 2.0).tan())
}

fn check_polynomials(numerator: &[f64], denominator: &[f64]) -> Result<()> {
    if numerator.is_empty() || denominator.is_empty() {
        return Err(invalid(
            "a transfer function needs a numerator and a denominator",
        ));
    }
    Ok(())
}

/// Scales a low-pass prototype as [`lp2lp_zpk`] does, in transfer-function form.
/// Both polynomials are in descending powers of `s`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when either
/// polynomial is empty or the denominator is all zeros.
pub fn lp2lp(numerator: &[f64], denominator: &[f64], wo: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    check_polynomials(numerator, denominator)?;
    let (d, n) = (denominator.len(), numerator.len());
    let length = d.max(n);
    let powers: Vec<f64> = (0..length)
        .map(|index| wo.powf((length - 1 - index) as f64))
        .collect();
    let start1 = n.saturating_sub(d);
    let start2 = d.saturating_sub(n);
    let b: Vec<f64> = numerator
        .iter()
        .enumerate()
        .map(|(index, value)| value * powers[start1] / powers[start2 + index])
        .collect();
    let a: Vec<f64> = denominator
        .iter()
        .enumerate()
        .map(|(index, value)| value * powers[start1] / powers[start1 + index])
        .collect();
    normalize(&b, &a)
}

/// Reflects a low-pass prototype as [`lp2hp_zpk`] does, in transfer-function
/// form.
///
/// # Errors
///
/// Returns the errors of [`lp2lp`].
pub fn lp2hp(numerator: &[f64], denominator: &[f64], wo: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    check_polynomials(numerator, denominator)?;
    let (d, n) = (denominator.len(), numerator.len());
    let length = d.max(n);
    let powers: Vec<f64> = if wo == 1.0 {
        vec![1.0; length]
    } else {
        (0..length).map(|index| wo.powf(index as f64)).collect()
    };
    let reflect = |values: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; length];
        for (index, value) in values.iter().rev().enumerate() {
            out[index] = value * powers[index];
        }
        out
    };
    normalize(&reflect(numerator), &reflect(denominator))
}

/// Computes the binomial coefficient of whole numbers by the product formula.
fn binomial(n: usize, k: usize) -> f64 {
    let n = n as f64;
    let mut k = k as f64;
    if k > n / 2.0 && n > 0.0 {
        k = n - k;
    }
    let mut numerator = 1.0;
    let mut denominator = 1.0;
    let mut index = 1.0;
    while index < 1.0 + k {
        numerator *= index + n - k;
        denominator *= index;
        if numerator.abs() > 1e50 {
            numerator /= denominator;
            denominator = 1.0;
        }
        index += 1.0;
    }
    numerator / denominator
}

/// Maps a low-pass prototype to a band-pass as [`lp2bp_zpk`] does, in
/// transfer-function form.
///
/// # Errors
///
/// Returns the errors of [`lp2lp`].
pub fn lp2bp(
    numerator: &[f64],
    denominator: &[f64],
    wo: f64,
    bw: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    check_polynomials(numerator, denominator)?;
    let order = denominator.len().max(numerator.len()) - 1;
    let wosq = wo * wo;
    let expand = |values: &[f64]| -> Vec<f64> {
        let degree = values.len() - 1;
        let length = degree + order;
        let mut out = vec![0.0; length + 1];
        for j in 0..=length {
            let mut sum = 0.0;
            for i in 0..=degree {
                for k in 0..=i {
                    if order + 2 * k == j + i {
                        sum += binomial(i, k) * values[degree - i] * wosq.powf((i - k) as f64)
                            / bw.powf(i as f64);
                    }
                }
            }
            out[length - j] = sum;
        }
        out
    };
    normalize(&expand(numerator), &expand(denominator))
}

/// Maps a low-pass prototype to a band-stop as [`lp2bs_zpk`] does, in
/// transfer-function form.
///
/// # Errors
///
/// Returns the errors of [`lp2lp`].
pub fn lp2bs(
    numerator: &[f64],
    denominator: &[f64],
    wo: f64,
    bw: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    check_polynomials(numerator, denominator)?;
    let order = denominator.len().max(numerator.len()) - 1;
    let wosq = wo * wo;
    let expand = |values: &[f64]| -> Vec<f64> {
        let degree = values.len() - 1;
        let length = 2 * order;
        let mut out = vec![0.0; length + 1];
        for j in 0..=length {
            let mut sum = 0.0;
            for i in 0..=degree {
                for k in 0..=order - i {
                    if i + 2 * k == j {
                        sum += binomial(order - i, k)
                            * values[degree - i]
                            * wosq.powf((order - i - k) as f64)
                            * bw.powf(i as f64);
                    }
                }
            }
            out[length - j] = sum;
        }
        out
    };
    normalize(&expand(numerator), &expand(denominator))
}

/// Drops trailing zero coefficients and keeps at least one coefficient.
fn trim_high(mut values: Vec<f64>) -> Vec<f64> {
    while values.len() > 1 && values.last() == Some(&0.0) {
        values.pop();
    }
    values
}

/// Raises a polynomial with ascending coefficients to a power by repeated
/// products.
fn power(base: &[f64], exponent: usize) -> Vec<f64> {
    match exponent {
        0 => vec![1.0],
        1 => base.to_vec(),
        _ => (2..=exponent).fold(base.to_vec(), |product, _| convolve(&product, base)),
    }
}

/// Adds two polynomials with ascending coefficients.
fn add(left: Vec<f64>, right: Vec<f64>) -> Vec<f64> {
    let (mut long, short) = if left.len() > right.len() {
        (left, right)
    } else {
        (right, left)
    };
    for (slot, value) in long.iter_mut().zip(short) {
        *slot += value;
    }
    trim_high(long)
}

/// Maps an analog transfer function to a digital one at sampling rate `fs`. The
/// input is in descending powers of `s` and the output in descending powers of
/// `z`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `fs` is not
/// positive and finite, or when either polynomial is empty or all zeros.
pub fn bilinear(numerator: &[f64], denominator: &[f64], fs: f64) -> Result<(Vec<f64>, Vec<f64>)> {
    check_rate(fs)?;
    let trim = |values: &[f64]| -> Vec<f64> {
        let first = values
            .iter()
            .position(|value| *value != 0.0)
            .unwrap_or(values.len());
        values[first..].to_vec()
    };
    let (b, a) = (trim(numerator), trim(denominator));
    check_polynomials(&b, &a)?;
    // Splitting the factor `2 fs` between `z + 1` and `z - 1` reduces the
    // chance of overflow.
    let factor = (fs * 2.0).sqrt();
    let plus = [1.0 / factor, 1.0 / factor];
    let minus = [-factor, factor];
    let order = a.len().max(b.len()) - 1;
    let map = |values: &[f64]| -> Vec<f64> {
        let mut total = vec![0.0];
        for (q, value) in values.iter().rev().enumerate() {
            let scaled = trim_high(power(&plus, order - q).iter().map(|c| c * value).collect());
            let term = trim_high(convolve(&scaled, &power(&minus, q)));
            total = add(total, term);
        }
        total.reverse();
        total
    };
    normalize(&map(&b), &map(&a))
}
