// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The Lomb-Scargle periodogram of unevenly spaced samples. It matches SciPy's `lombscargle`.

use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::Result;
use dsplib_core::invalid;

type C = Complex<f64>;

/// How [`lombscargle`] scales its output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum LombScargleNormalize {
    /// Unnormalized power. The default.
    #[default]
    Power,
    /// Power divided by the weighted signal energy.
    Normalize,
    /// The complex amplitude of the fitted sinusoid.
    Amplitude,
}

/// The settings of [`lombscargle`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LombScargleOptions {
    /// Subtract the unweighted mean of `y` first. The default is false.
    #[serde(default)]
    pub precenter: bool,
    /// The output scaling.
    #[serde(default)]
    pub normalize: LombScargleNormalize,
    /// One non-negative weight per sample. `None` weighs all equally.
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
    /// Fit an offset at each frequency. The default is false.
    #[serde(default)]
    pub floating_mean: bool,
}

/// Computes the Lomb-Scargle periodogram at the angular frequencies `freqs`.
///
/// `x` holds the sample times and `y` the values. `freqs` is in radians per unit of `x`. Power
/// outputs leave the imaginary part of each value zero.
///
/// # Examples
///
/// Compare two candidate frequencies for a tone sampled at uneven times.
/// Convert hertz to radians per second and read power in the same order.
///
/// ```
/// use dsplib_spectrum::{LombScargleOptions, lombscargle};
/// use std::f64::consts::TAU;
///
/// let times = [0.0, 0.12, 0.25, 0.41, 0.5, 0.71, 0.86, 0.98];
/// let samples = times.map(|t| (TAU * 2.0 * t).cos());
/// let omega = [1.0, 2.0].map(|hz| TAU * hz);
/// let power = lombscargle(&times, &samples, &omega, &LombScargleOptions::default())?;
/// assert!(power[1].re > power[0].re);
/// # Ok::<(), dsplib_spectrum::DspError>(())
/// ```
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] if any array is empty, or if the times, values and
/// weights differ in length. Weights must be finite and nonnegative, with
/// at least one positive weight.
/// The number of frequencies can differ from the number of samples.
pub fn lombscargle(
    x: &[f64],
    y: &[f64],
    freqs: &[f64],
    options: &LombScargleOptions,
) -> Result<Vec<C>> {
    let n = x.len();
    let ones;
    let given = match &options.weights {
        Some(weights) => weights.as_slice(),
        None => {
            ones = vec![1.0; y.len()];
            &ones
        }
    };
    if n == 0 || y.len() != n || given.len() != n {
        return Err(invalid(
            "the times, values and weights need one equal, non-zero length",
        ));
    }
    if freqs.is_empty() {
        return Err(invalid("at least one frequency is needed"));
    }
    let total: f64 = given.iter().sum();
    if !given
        .iter()
        .all(|weight| weight.is_finite() && *weight >= 0.0)
        || total == 0.0
    {
        return Err(invalid(
            "the weights must be finite and nonnegative with a positive sum",
        ));
    }
    let weights: Vec<f64> = if total.is_finite() && total.recip().is_finite() {
        given.iter().map(|weight| weight * total.recip()).collect()
    } else {
        // A common scale cancels. Remove it if the sum or its reciprocal overflows.
        let scale = given.iter().copied().fold(0.0, f64::max);
        let scaled_sum: f64 = given.iter().map(|weight| weight / scale).sum();
        given
            .iter()
            .map(|weight| (weight / scale) / scaled_sum)
            .collect()
    };
    let y: Vec<f64> = if options.precenter {
        let mean = y.iter().sum::<f64>() / n as f64;
        y.iter().map(|value| value - mean).collect()
    } else {
        y.to_vec()
    };
    let weights_y: Vec<f64> = weights.iter().zip(&y).map(|(w, y)| w * y).collect();
    let dot = |a: &[f64], f: &dyn Fn(usize) -> f64| -> f64 {
        a.iter().enumerate().map(|(i, w)| w * f(i)).sum()
    };
    let y_mean: f64 = weights_y.iter().sum();
    let epsneg = f64::EPSILON / 2.0;
    let mut out = Vec::with_capacity(freqs.len());
    for &freq in freqs {
        let phase: Vec<f64> = x.iter().map(|x| freq * x).collect();
        let mut cc = dot(&weights, &|i| phase[i].cos() * phase[i].cos());
        let mut ss = 1.0 - cc;
        let mut cs = dot(&weights, &|i| phase[i].cos() * phase[i].sin());
        if options.floating_mean {
            let c = dot(&weights, &|i| phase[i].cos());
            let s = dot(&weights, &|i| phase[i].sin());
            cc -= c * c;
            ss -= s * s;
            cs -= c * s;
        }
        // Rotate the sine and cosine so their weighted inner product is zero.
        let tau = 0.5 * (2.0 * cs).atan2(cc - ss);
        let mut yc = dot(&weights_y, &|i| (phase[i] - tau).cos());
        let mut ys = dot(&weights_y, &|i| (phase[i] - tau).sin());
        let mut cc = dot(&weights, &|i| {
            (phase[i] - tau).cos() * (phase[i] - tau).cos()
        });
        let mut ss = 1.0 - cc;
        if options.floating_mean {
            let c = dot(&weights, &|i| (phase[i] - tau).cos());
            let s = dot(&weights, &|i| (phase[i] - tau).sin());
            yc -= y_mean * c;
            ys -= y_mean * s;
            cc -= c * c;
            ss -= s * s;
        }
        cc = cc.max(epsneg);
        ss = ss.max(epsneg);
        let (a, b) = (yc / cc, ys / ss);
        let pgram = 2.0 * (a * yc + b * ys);
        out.push(match options.normalize {
            LombScargleNormalize::Power => Complex::new(pgram * (n as f64 / 4.0), 0.0),
            LombScargleNormalize::Normalize => {
                let mut yy = dot(&weights_y, &|i| y[i]);
                if options.floating_mean {
                    yy -= y_mean * y_mean;
                }
                Complex::new(pgram * (0.5 / yy), 0.0)
            }
            LombScargleNormalize::Amplitude => Complex::new(a, b) * Complex::from_polar(1.0, tau),
        });
    }
    Ok(out)
}
