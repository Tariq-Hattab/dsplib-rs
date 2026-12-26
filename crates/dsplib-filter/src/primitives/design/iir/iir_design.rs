// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The description of one filter by family, band in hertz and order, and its design as
//! second-order sections.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::bessel::BesselNorm;
use crate::primitives::design::iir::iirfilter::{BandType, design_zpk};
use crate::primitives::design::representation::sos;
use dsplib_core::invalid;

/// The approximation family: what the filter trades for its transition width.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", tag = "family")]
#[non_exhaustive]
pub enum Family {
    /// Maximally flat, with no ripple in either band. The transition is wider
    /// than for the Chebyshev and elliptic families of the same order.
    Butterworth,
    /// Equal ripple in the passband and a monotonic stopband. The transition is
    /// narrower than for a Butterworth filter of the same order.
    ChebyshevI {
        /// Passband ripple in decibels. It must be positive and finite.
        ripple_db: f64,
    },
    /// A flat passband and equal ripple in the stopband, at least `stop_db`
    /// down. The transition is narrower than for a Butterworth filter of the
    /// same order.
    #[serde(rename = "chebyshev_ii")]
    ChebyshevII {
        /// Stopband attenuation in decibels. It must be positive and finite.
        stop_db: f64,
    },
    /// Equal ripple in both bands. The transition is the narrowest of the five
    /// families at the same order.
    Elliptic {
        /// Passband ripple in decibels. It must be positive and finite.
        ripple_db: f64,
        /// Stopband attenuation in decibels. It must be finite and above
        /// `ripple_db`.
        stop_db: f64,
    },
    /// The flattest group delay, which gives a step response with little
    /// overshoot. The transition is the widest of the five families.
    Bessel {
        /// What the cutoff frequency means for this design. The default is
        /// [`BesselNorm::Magnitude`].
        #[serde(default)]
        norm: BesselNorm,
    },
}

/// Which part of the spectrum the filter keeps.
///
/// Give the edges in hertz, strictly between zero and Nyquist. The design rejects both endpoints.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", tag = "band")]
#[non_exhaustive]
pub enum Band {
    /// Keeps frequencies below the cutoff.
    Lowpass {
        /// The cutoff in hertz. The [`Family`] sets which response level it marks.
        cutoff_hz: f64,
    },
    /// Keeps frequencies above the cutoff.
    Highpass {
        /// The cutoff in hertz. The [`Family`] sets which response level it marks.
        cutoff_hz: f64,
    },
    /// Keeps frequencies between the two edges.
    Bandpass {
        /// The lower edge in hertz.
        low_hz: f64,
        /// The upper edge in hertz. It must be above `low_hz`.
        high_hz: f64,
    },
    /// Removes frequencies between the two edges.
    Bandstop {
        /// The lower edge in hertz.
        low_hz: f64,
        /// The upper edge in hertz. It must be above `low_hz`.
        high_hz: f64,
    },
}

/// A complete, reproducible description of one filter at any sampling rate.
///
/// `order` is that of the low-pass prototype. A band-pass or band-stop design has twice as
/// many poles. A forward and a backward pass square the magnitude response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IirDesign {
    /// The approximation family and its parameters.
    pub family: Family,
    /// The part of the spectrum to keep, with its edges in hertz.
    pub band: Band,
    /// The prototype order, one or more.
    pub order: usize,
}

impl IirDesign {
    /// Designs the cascade at `sample_rate_hz` as normalized second-order
    /// sections.
    ///
    /// The returned rows fit [`crate::FilterSpec::sections`].
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
    ///
    /// * The sampling rate is not positive and finite, or `order` is zero.
    /// * A band edge is not finite or not strictly between zero and Nyquist.
    /// * The lower band edge is not below the upper one.
    /// * A ripple or attenuation is not positive and finite.
    /// * An elliptic `stop_db` is not above `ripple_db`.
    /// * The prototype has no solution at this order, or a Bessel design does
    ///   not converge.
    /// * A section is not finite or not strictly stable.
    pub fn sections(&self, sample_rate_hz: f64) -> Result<Vec<[f64; 6]>> {
        if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
            return Err(invalid("sampling rate must be a positive frequency"));
        }
        if self.order == 0 {
            return Err(invalid("filter order must be at least one"));
        }
        let nyquist = sample_rate_hz / 2.0;
        let normalize = |frequency: f64| -> Result<f64> {
            if !(frequency.is_finite() && frequency > 0.0 && frequency < nyquist) {
                return Err(invalid(
                    "every band edge must be finite and lie strictly between zero and the Nyquist frequency",
                ));
            }
            Ok(frequency / nyquist)
        };
        let pair = |low_hz: f64, high_hz: f64| -> Result<Vec<f64>> {
            let (low, high) = (normalize(low_hz)?, normalize(high_hz)?);
            if low >= high {
                return Err(invalid("the lower band edge must be below the upper one"));
            }
            Ok(vec![low, high])
        };
        let (band, edges) = match self.band {
            Band::Lowpass { cutoff_hz } => (BandType::Lowpass, vec![normalize(cutoff_hz)?]),
            Band::Highpass { cutoff_hz } => (BandType::Highpass, vec![normalize(cutoff_hz)?]),
            Band::Bandpass { low_hz, high_hz } => (BandType::Bandpass, pair(low_hz, high_hz)?),
            Band::Bandstop { low_hz, high_hz } => (BandType::Bandstop, pair(low_hz, high_hz)?),
        };
        sos::from_zpk(&design_zpk(self.order, self.family, band, &edges, false)?)
    }

    /// Designs the cascade at `sample_rate_hz` as a [`crate::FilterSpec`] that runs
    /// forward, then backward, from the steady state.
    ///
    /// `pad_samples` extends each end. [`crate::FilterSpec::detrend`] is `None`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`IirDesign::sections`].
    pub fn spec(
        &self,
        sample_rate_hz: f64,
        padding: crate::Padding,
        pad_samples: usize,
    ) -> Result<crate::FilterSpec> {
        Ok(crate::FilterSpec {
            sections: self.sections(sample_rate_hz)?,
            padding,
            pad_samples,
            detrend: crate::Detrend::None,
            initial_conditions: crate::InitialConditions::SteadyState,
            direction: crate::Direction::ForwardBackward,
        })
    }
}
