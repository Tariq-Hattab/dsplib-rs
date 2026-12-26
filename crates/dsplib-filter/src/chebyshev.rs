// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Chebyshev filters: type I with ripple in the passband, type II with ripple in the stopband.
//!
//! The functions match SciPy's `cheby1`, `cheby2`, `cheb1ap` and `cheb2ap`.

use num_complex::Complex64;

use crate::Result;
use crate::primitives::design::arithmetic::{div, prod};
use crate::primitives::design::iir::iir_design::Family;
use crate::primitives::design::iir::iirfilter::{
    BandType, Domain, IirCoefficients, IirOutput, iirfilter,
};
use crate::primitives::design::iir::prototype::{check_order, odd_indices};
use crate::primitives::design::representation::Zpk;
use dsplib_core::invalid;

/// Designs a Chebyshev type I [`iirfilter`] with `ripple_db` of passband ripple.
///
/// # Errors
///
/// Returns the errors of [`iirfilter`].
pub fn cheby1(
    order: usize,
    ripple_db: f64,
    wn: &[f64],
    band: BandType,
    domain: Domain,
    output: IirOutput,
) -> Result<IirCoefficients> {
    iirfilter(
        order,
        wn,
        Family::ChebyshevI { ripple_db },
        band,
        domain,
        output,
    )
}

/// Designs a Chebyshev type II [`iirfilter`] with `stop_db` of stopband
/// attenuation.
///
/// # Errors
///
/// Returns the errors of [`iirfilter`].
pub fn cheby2(
    order: usize,
    stop_db: f64,
    wn: &[f64],
    band: BandType,
    domain: Domain,
    output: IirOutput,
) -> Result<IirCoefficients> {
    iirfilter(
        order,
        wn,
        Family::ChebyshevII { stop_db },
        band,
        domain,
        output,
    )
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-SnippetCopyrightText: 2003 SciPy Developers
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
/// Returns the Chebyshev type I prototype, with `ripple_db` of peak-to-peak
/// passband ripple. Matches SciPy's `cheb1ap`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `order` is zero
/// or `ripple_db` is not positive and finite.
pub fn chebyshev_i_prototype(order: usize, ripple_db: f64) -> Result<Zpk> {
    check_order(order)?;
    if !(ripple_db.is_finite() && ripple_db > 0.0) {
        return Err(invalid(
            "Chebyshev passband ripple must be positive decibels",
        ));
    }
    let epsilon = (10.0_f64.powf(0.1 * ripple_db) - 1.0).sqrt();
    let mu = 1.0 / order as f64 * (1.0 / epsilon).asinh();
    let poles: Vec<Complex64> = odd_indices(order)
        .into_iter()
        .map(|m| {
            let theta = std::f64::consts::PI * m / (2.0 * order as f64);
            -Complex64::new(mu, theta).sinh()
        })
        .collect();
    let mut gain = prod(poles.iter().map(|pole| -pole)).re;
    if order.is_multiple_of(2) {
        gain /= (1.0 + epsilon * epsilon).sqrt();
    }
    Ok(Zpk {
        zeros: Vec::new(),
        poles,
        gain,
    })
}

/// Returns the Chebyshev type II prototype, with a flat passband and `stop_db`
/// of attenuation from 1 rad/s on. Matches SciPy's `cheb2ap`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `order` is zero
/// or `stop_db` is not positive and finite.
pub fn chebyshev_ii_prototype(order: usize, stop_db: f64) -> Result<Zpk> {
    check_order(order)?;
    if !(stop_db.is_finite() && stop_db > 0.0) {
        return Err(invalid(
            "Chebyshev stopband attenuation must be positive decibels",
        ));
    }
    let delta = 1.0 / (10.0_f64.powf(0.1 * stop_db) - 1.0).sqrt();
    let mu = (1.0 / delta).asinh() / order as f64;
    // An odd order omits the zero at infinity.
    let zeros: Vec<Complex64> = odd_indices(order)
        .into_iter()
        .filter(|m| *m != 0.0)
        .map(|m| {
            let sine = (m * std::f64::consts::PI / (2.0 * order as f64)).sin();
            div(Complex64::new(0.0, 1.0), Complex64::new(sine, 0.0))
        })
        .collect();
    let poles: Vec<Complex64> = odd_indices(order)
        .into_iter()
        .map(|m| {
            let theta = std::f64::consts::PI * m / (2.0 * order as f64);
            div(Complex64::new(-1.0, 0.0), Complex64::new(mu, theta).sinh())
        })
        .collect();
    let gain = div(
        prod(poles.iter().map(|pole| -pole)),
        prod(zeros.iter().map(|zero| -zero)),
    )
    .re;
    Ok(Zpk { zeros, poles, gain })
}
// SPDX-SnippetEnd
