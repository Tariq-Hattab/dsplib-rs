// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Classic infinite impulse response (IIR) designs on analog or digital frequencies.
//!
//! [`iirfilter`] takes any family and matches SciPy's `iirfilter`.

use crate::Result;
use crate::bessel::bessel_prototype;
use crate::butterworth::butterworth_prototype;
use crate::chebyshev::{chebyshev_i_prototype, chebyshev_ii_prototype};
use crate::elliptic::elliptic_prototype;
use crate::primitives::design::iir::iir_design::Family;
use crate::primitives::design::iir::transform::{
    bilinear_zpk, lp2bp_zpk, lp2bs_zpk, lp2hp_zpk, lp2lp_zpk, prewarp,
};
use crate::primitives::design::representation::Zpk;
use crate::primitives::design::representation::polynomial::zpk2tf;
use crate::primitives::design::representation::sos::{Pairing, zpk2sos};
use dsplib_core::invalid;

/// Which part of the spectrum an [`iirfilter`] keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BandType {
    /// Keeps frequencies below the one critical frequency.
    Lowpass,
    /// Keeps frequencies above the one critical frequency.
    Highpass,
    /// Keeps frequencies between the two critical frequencies.
    Bandpass,
    /// Removes frequencies between the two critical frequencies.
    Bandstop,
}

/// Whether an [`iirfilter`] is analog or digital, and the unit of its
/// critical frequencies.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Domain {
    /// An analog filter, with frequencies in radians per second.
    Analog,
    /// A digital filter, with frequencies as fractions of Nyquist.
    Digital,
    /// A digital filter, with frequencies in hertz at this sampling rate.
    Sampled {
        /// The sampling rate in hertz.
        sample_rate_hz: f64,
    },
}

/// The form an [`iirfilter`] returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum IirOutput {
    /// Numerator and denominator polynomials.
    Ba,
    /// Zeros, poles and gain.
    Zpk,
    /// Second-order sections.
    Sos,
}

/// The coefficients an [`iirfilter`] returns, in the requested [`IirOutput`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum IirCoefficients {
    /// Numerator and denominator, in descending powers of `s` or `z`.
    Ba {
        /// The numerator.
        numerator: Vec<f64>,
        /// The denominator.
        denominator: Vec<f64>,
    },
    /// Zeros, poles and gain.
    Zpk(Zpk),
    /// Second-order sections, with [`Pairing::Nearest`] for a digital filter and
    /// [`Pairing::Minimal`] for an analog one.
    Sos(Vec<[f64; 6]>),
}

/// Returns the analog low-pass prototype of a family.
fn prototype(order: usize, family: Family) -> Result<Zpk> {
    match family {
        Family::Butterworth => butterworth_prototype(order),
        Family::ChebyshevI { ripple_db } => chebyshev_i_prototype(order, ripple_db),
        Family::ChebyshevII { stop_db } => chebyshev_ii_prototype(order, stop_db),
        Family::Elliptic { ripple_db, stop_db } => elliptic_prototype(order, ripple_db, stop_db),
        Family::Bessel { norm } => bessel_prototype(order, norm),
    }
}

/// Moves the prototype to the band, then maps a digital filter to `z` at a rate of two.
///
/// The caller checks `edges` before the conversion. Digital edges are fractions of Nyquist.
/// Analog edges are in radians per second.
pub(crate) fn design_zpk(
    order: usize,
    family: Family,
    band: BandType,
    edges: &[f64],
    analog: bool,
) -> Result<Zpk> {
    let analog_prototype = prototype(order, family)?;
    let warped: Vec<f64> = if analog {
        edges.to_vec()
    } else {
        edges
            .iter()
            .map(|edge| prewarp(*edge))
            .collect::<Result<_>>()?
    };
    let shifted = match band {
        BandType::Lowpass => lp2lp_zpk(&analog_prototype, warped[0])?,
        BandType::Highpass => lp2hp_zpk(&analog_prototype, warped[0])?,
        BandType::Bandpass | BandType::Bandstop => {
            let width = warped[1] - warped[0];
            let center = (warped[0] * warped[1]).sqrt();
            if band == BandType::Bandpass {
                lp2bp_zpk(&analog_prototype, center, width)?
            } else {
                lp2bs_zpk(&analog_prototype, center, width)?
            }
        }
    };
    if analog {
        Ok(shifted)
    } else {
        bilinear_zpk(&shifted, 2.0)
    }
}

/// Designs a filter of `order` from a [`Family`] on the critical frequencies
/// `wn`.
///
/// `wn` holds one frequency, or two rising ones for a band-pass or band-stop.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
///
/// * `wn` has the wrong length, or its two frequencies do not rise.
/// * A frequency is not positive and finite, or a digital one is not below
///   Nyquist.
/// * The sampling rate is not positive and finite.
/// * The prototype rejects the order, a ripple or an attenuation.
/// * The roots do not come in the conjugate pairs that the output form needs.
pub fn iirfilter(
    order: usize,
    wn: &[f64],
    family: Family,
    band: BandType,
    domain: Domain,
    output: IirOutput,
) -> Result<IirCoefficients> {
    let edges: Vec<f64> = match domain {
        Domain::Sampled { sample_rate_hz } => {
            if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
                return Err(invalid("the sampling rate must be positive and finite"));
            }
            wn.iter()
                .map(|edge| edge / (sample_rate_hz / 2.0))
                .collect()
        }
        Domain::Analog | Domain::Digital => wn.to_vec(),
    };
    let expected = match band {
        BandType::Lowpass | BandType::Highpass => 1,
        BandType::Bandpass | BandType::Bandstop => 2,
    };
    if edges.len() != expected {
        return Err(invalid(
            "a low-pass or high-pass takes one critical frequency, a band-pass or band-stop two",
        ));
    }
    if edges.iter().any(|edge| !(edge.is_finite() && *edge > 0.0)) {
        return Err(invalid(
            "filter critical frequencies must be positive and finite",
        ));
    }
    if expected == 2 && edges[0] >= edges[1] {
        return Err(invalid(
            "the first critical frequency must be below the second",
        ));
    }
    let analog = matches!(domain, Domain::Analog);
    let zpk = design_zpk(order, family, band, &edges, analog)?;
    Ok(match output {
        IirOutput::Zpk => IirCoefficients::Zpk(zpk),
        IirOutput::Ba => {
            let (numerator, denominator) = zpk2tf(&zpk)?;
            IirCoefficients::Ba {
                numerator,
                denominator,
            }
        }
        IirOutput::Sos => {
            let pairing = if analog {
                Pairing::Minimal
            } else {
                Pairing::Nearest
            };
            IirCoefficients::Sos(zpk2sos(&zpk, pairing, analog)?)
        }
    })
}
