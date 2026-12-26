// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Equiripple design of finite impulse response (FIR) filters by the Parks-McClellan method, which
//! minimizes the largest weighted error across bands. The options are those of SciPy's `remez`.
//! The `pm-remez` crate runs the exchange.

use pm_remez::{
    BandSetting, ParametersBuilder, Symmetry, constant, function, pm_parameters, pm_remez,
};
use serde::{Deserialize, Serialize};

use crate::primitives::design::fir::window::FirBand;
use crate::{DspError, Result};
use dsplib_core::invalid;

/// One band the design is optimized over, in hertz.
///
/// A frequency range outside every band is a transition. The design leaves it
/// unconstrained. A narrower transition gives more ripple in the bands.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RippleBand {
    /// Lower edge in hertz. Zero is allowed and means DC.
    pub low_hz: f64,
    /// Upper edge in hertz. Nyquist is allowed.
    pub high_hz: f64,
    /// Desired gain across the band. One for a passband, zero for a stopband.
    /// Anything in between designs a shelf.
    pub gain: f64,
    /// How much this band's error counts relative to the others. Equal weights
    /// give equal absolute ripple. [`weights_for`] derives the ratio from decibels.
    pub weight: f64,
}

/// What an [`EquirippleDesign`] approximates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EquirippleKind {
    /// A symmetric filter with each band's gain.
    #[default]
    Bandpass,
    /// An antisymmetric filter whose gain rises with frequency: a band's `gain`
    /// is the slope, in gain per cycle per sample. A slope of at least 1e-4 divides the
    /// band's weight by the frequency, so the error is relative.
    Differentiator,
    /// An antisymmetric filter with each band's gain and a quarter turn of
    /// phase, as a Hilbert transformer needs.
    Hilbert,
}

/// The settings of an equiripple filter. The exchange algorithm searches for
/// the largest weighted errors in each passband and stopband.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EquirippleDesign {
    /// Number of taps. An even-length symmetric filter is zero at Nyquist, and its delay
    /// is not a whole number of samples. An antisymmetric one is zero at zero hertz.
    /// [`EquirippleDesign::for_band`] raises an even count by one.
    pub taps: usize,
    /// The bands, in increasing frequency, non-overlapping.
    pub bands: Vec<RippleBand>,
    /// Sampling rate in hertz. The band edges are stated against it.
    pub sample_rate_hz: f64,
    /// What the design approximates.
    #[serde(default)]
    pub kind: EquirippleKind,
    /// Limits how many times the exchange algorithm runs. `None` uses the algorithm's own limit.
    #[serde(default)]
    pub max_iterations: Option<usize>,
    /// Limits the number of taps. A stored design that omits this field uses
    /// [`crate::DEFAULT_FIR_TAP_LIMIT`].
    #[serde(default = "crate::primitives::design::fir::window::default_fir_tap_limit")]
    pub max_taps: usize,
}

/// Converts a passband ripple and a stopband rejection, both in decibels, to band
/// weights.
///
/// The result is `(passband, stopband)`, with the passband weight fixed at one.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when either figure is not positive and
/// finite, or when a linear deviation it converts to is zero or not finite.
pub fn weights_for(passband_ripple_db: f64, stopband_rejection_db: f64) -> Result<(f64, f64)> {
    if !(passband_ripple_db.is_finite() && passband_ripple_db > 0.0) {
        return Err(invalid("the passband ripple must be positive decibels"));
    }
    if !(stopband_rejection_db.is_finite() && stopband_rejection_db > 0.0) {
        return Err(invalid("the stopband rejection must be positive decibels"));
    }
    // A passband ripple of +/- r dB is a linear deviation either side of one.
    // A stopband rejection of a dB is a linear deviation from zero.
    let passband = 10.0_f64.powf(passband_ripple_db / 20.0) - 1.0;
    let stopband = 10.0_f64.powf(-stopband_rejection_db / 20.0);
    if !(passband.is_finite() && passband > 0.0 && stopband.is_finite() && stopband > 0.0) {
        return Err(invalid(
            "those decibel figures do not describe a reachable specification",
        ));
    }
    Ok((1.0, passband / stopband))
}

/// Estimates the odd tap count an equiripple filter needs, by Bellanger's empirical
/// formula.
///
/// Check the sized design with [`EquirippleDesign::ripple_db`].
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `sample_rate_hz` is not positive and
/// finite, when `transition_hz` is not positive, finite and below Nyquist, when
/// [`weights_for`] rejects the decibel figures, when the estimate is not a
/// positive finite length, or when it is above `max_taps`.
pub fn equiripple_length(
    transition_hz: f64,
    passband_ripple_db: f64,
    stopband_rejection_db: f64,
    sample_rate_hz: f64,
    max_taps: usize,
) -> Result<usize> {
    equiripple_length_at_least(
        transition_hz,
        passband_ripple_db,
        stopband_rejection_db,
        sample_rate_hz,
        3,
        max_taps,
    )
}

/// Estimates the tap count of [`equiripple_length`] with `least_taps` as the smallest
/// length.
///
/// # Errors
///
/// Returns the errors of [`equiripple_length`].
pub fn equiripple_length_at_least(
    transition_hz: f64,
    passband_ripple_db: f64,
    stopband_rejection_db: f64,
    sample_rate_hz: f64,
    least_taps: usize,
    max_taps: usize,
) -> Result<usize> {
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    if !(transition_hz.is_finite() && transition_hz > 0.0 && transition_hz < sample_rate_hz / 2.0) {
        return Err(invalid(
            "the transition width must be finite and narrower than the Nyquist frequency",
        ));
    }
    // The passband deviation comes from the conversion that sets the weights.
    let (_, ratio) = weights_for(passband_ripple_db, stopband_rejection_db)?;
    let stopband = 10.0_f64.powf(-stopband_rejection_db / 20.0);
    let passband = ratio * stopband;
    // Bellanger estimates the tap count N from the linear passband and stopband errors dp
    // and ds, the sampling rate fs and the transition width df, both in hertz.
    // N = (2/3) log10(1 / (10 dp ds)) (fs / df).
    let length = (2.0 / 3.0)
        * (1.0 / (10.0 * passband * stopband)).log10()
        * (sample_rate_hz / transition_hz);
    if !length.is_finite() || length <= 0.0 {
        return Err(invalid(
            "those figures do not describe a reachable specification",
        ));
    }
    let mut taps = length.ceil() as usize;
    if taps.is_multiple_of(2) {
        taps += 1;
    }
    let taps = taps.max(least_taps);
    if taps > max_taps {
        return Err(invalid(
            "the requested transition and deviations need more taps than max_taps",
        ));
    }
    Ok(taps)
}

impl EquirippleDesign {
    /// Builds the design of one `band` with the same transition width at every edge.
    ///
    /// [`weights_for`] gives `weights`, and [`equiripple_length`] estimates `taps`. An
    /// even count becomes the next odd one.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `sample_rate_hz` is not positive
    /// and finite, when `transition_hz` is not positive, finite and below
    /// Nyquist, when a weight is not positive and finite, or when the built
    /// design fails the checks of [`EquirippleDesign::coefficients_and_error`].
    /// That includes a transition too wide for the band edges, which leaves a
    /// band with no width.
    pub fn for_band(
        band: FirBand,
        taps: usize,
        transition_hz: f64,
        sample_rate_hz: f64,
        weights: (f64, f64),
        max_taps: usize,
    ) -> Result<Self> {
        if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
            return Err(invalid("sampling rate must be a positive frequency"));
        }
        let nyquist = sample_rate_hz / 2.0;
        if !(transition_hz.is_finite() && transition_hz > 0.0 && transition_hz < nyquist) {
            return Err(invalid(
                "the transition width must be finite and narrower than the Nyquist frequency",
            ));
        }
        let (pass, stop) = weights;
        if !(pass.is_finite() && pass > 0.0 && stop.is_finite() && stop > 0.0) {
            return Err(invalid("band weights must be positive and finite"));
        }
        let half = transition_hz / 2.0;
        let bands = match band {
            FirBand::Lowpass { cutoff_hz } => vec![
                RippleBand {
                    low_hz: 0.0,
                    high_hz: cutoff_hz - half,
                    gain: 1.0,
                    weight: pass,
                },
                RippleBand {
                    low_hz: cutoff_hz + half,
                    high_hz: nyquist,
                    gain: 0.0,
                    weight: stop,
                },
            ],
            FirBand::Highpass { cutoff_hz } => vec![
                RippleBand {
                    low_hz: 0.0,
                    high_hz: cutoff_hz - half,
                    gain: 0.0,
                    weight: stop,
                },
                RippleBand {
                    low_hz: cutoff_hz + half,
                    high_hz: nyquist,
                    gain: 1.0,
                    weight: pass,
                },
            ],
            FirBand::Bandpass { low_hz, high_hz } => vec![
                RippleBand {
                    low_hz: 0.0,
                    high_hz: low_hz - half,
                    gain: 0.0,
                    weight: stop,
                },
                RippleBand {
                    low_hz: low_hz + half,
                    high_hz: high_hz - half,
                    gain: 1.0,
                    weight: pass,
                },
                RippleBand {
                    low_hz: high_hz + half,
                    high_hz: nyquist,
                    gain: 0.0,
                    weight: stop,
                },
            ],
            FirBand::Bandstop { low_hz, high_hz } => vec![
                RippleBand {
                    low_hz: 0.0,
                    high_hz: low_hz - half,
                    gain: 1.0,
                    weight: pass,
                },
                RippleBand {
                    low_hz: low_hz + half,
                    high_hz: high_hz - half,
                    gain: 0.0,
                    weight: stop,
                },
                RippleBand {
                    low_hz: high_hz + half,
                    high_hz: nyquist,
                    gain: 1.0,
                    weight: pass,
                },
            ],
        };
        let design = Self {
            taps: if taps.is_multiple_of(2) {
                taps + 1
            } else {
                taps
            },
            bands,
            sample_rate_hz,
            kind: EquirippleKind::Bandpass,
            max_iterations: None,
            max_taps,
        };
        design.validate()?;
        Ok(design)
    }

    fn validate(&self) -> Result<()> {
        if !(self.sample_rate_hz.is_finite() && self.sample_rate_hz > 0.0) {
            return Err(invalid("sampling rate must be a positive frequency"));
        }
        if self.taps == 0 {
            return Err(invalid("an equiripple filter needs at least one tap"));
        }
        if self.max_iterations == Some(0) {
            return Err(invalid("the exchange needs at least one iteration"));
        }
        if self.taps > self.max_taps {
            return Err(invalid("that tap count is above the design's max_taps"));
        }
        dsplib_core::execution::bytes(self.taps, size_of::<f64>())?;
        if self.bands.is_empty() {
            return Err(invalid("an equiripple design needs at least one band"));
        }
        let nyquist = self.sample_rate_hz / 2.0;
        let mut previous = f64::NEG_INFINITY;
        for band in &self.bands {
            if !(band.low_hz.is_finite() && band.high_hz.is_finite()) {
                return Err(invalid("band edges must be finite frequencies"));
            }
            if band.low_hz < 0.0 || band.high_hz > nyquist {
                return Err(invalid(format!(
                    "the band {} to {} Hz falls outside 0 to {nyquist} Hz",
                    band.low_hz, band.high_hz
                )));
            }
            if band.high_hz <= band.low_hz {
                return Err(invalid(format!(
                    "the band {} to {} Hz has no width. The transition may be too wide \
                     for the band edges",
                    band.low_hz, band.high_hz
                )));
            }
            if band.low_hz <= previous {
                return Err(invalid(
                    "bands must be given in increasing order and must not overlap",
                ));
            }
            previous = band.high_hz;
            if !(band.gain.is_finite() && band.gain >= 0.0) {
                return Err(invalid("a band's gain must be finite and not negative"));
            }
            if !(band.weight.is_finite() && band.weight > 0.0) {
                return Err(invalid("a band's weight must be positive and finite"));
            }
        }
        Ok(())
    }

    /// Computes the filter's coefficients and the largest weighted deviation of the
    /// design. Check that deviation: no length rule predicts it reliably.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the sampling rate is not positive
    /// and finite, when `taps` is zero or above `max_taps`, when the tap buffer size overflows,
    /// when `max_iterations` is zero, when there is no band, or when a band has a
    /// non-finite edge, lies outside zero to Nyquist, has no width, overlaps or
    /// precedes the band before it, has a negative or non-finite gain, or has a weight
    /// that is not positive and finite. It also returns [`DspError::Invalid`] when
    /// `pm-remez` rejects a band or the parameters. Returns
    /// [`DspError::Kernel`] when the exchange does not converge or returns a
    /// different tap count. Returns [`DspError::NonFinite`] when a
    /// coefficient or the deviation is NaN or infinite.
    pub fn coefficients_and_error(&self) -> Result<(Vec<f64>, f64)> {
        self.validate()?;
        // pm-remez works in cycles per sample over [0, 0.5].
        let settings: Vec<BandSetting<f64>> = self
            .bands
            .iter()
            .map(|band| {
                let (gain, weight) = (band.gain, band.weight);
                // A differentiator's band targets `gain * f`, in cycles per
                // sample, and weighs its error relative to that.
                let (desired, weighting) = match self.kind {
                    EquirippleKind::Differentiator if gain >= 1e-4 => (
                        function(Box::new(move |frequency: f64| gain * frequency)),
                        function(Box::new(move |frequency: f64| weight / frequency)),
                    ),
                    EquirippleKind::Differentiator => (
                        function(Box::new(move |frequency: f64| gain * frequency)),
                        constant(weight),
                    ),
                    _ => (constant(gain), constant(weight)),
                };
                BandSetting::with_weight(
                    band.low_hz / self.sample_rate_hz,
                    band.high_hz / self.sample_rate_hz,
                    desired,
                    weighting,
                )
                .map_err(|error| invalid(format!("that band is not usable: {error}")))
            })
            .collect::<Result<_>>()?;

        let mut parameters = pm_parameters(self.taps, &settings)
            .map_err(|error| invalid(format!("that specification is not usable: {error}")))?;
        parameters.set_symmetry(match self.kind {
            EquirippleKind::Bandpass => Symmetry::Even,
            _ => Symmetry::Odd,
        });
        if let Some(iterations) = self.max_iterations {
            parameters.set_max_iterations(iterations);
        }

        let design = pm_remez(&parameters).map_err(|error| {
            DspError::Kernel(format!("the Remez exchange did not converge: {error}"))
        })?;
        if design.impulse_response.len() != self.taps {
            return Err(DspError::Kernel(format!(
                "the exchange returned {} taps against {} requested",
                design.impulse_response.len(),
                self.taps
            )));
        }
        if !design
            .impulse_response
            .iter()
            .all(|value| value.is_finite())
            || !design.weighted_error.is_finite()
        {
            return Err(DspError::NonFinite("equiripple design"));
        }
        Ok((design.impulse_response, design.weighted_error.abs()))
    }

    /// Computes the filter's coefficients.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`EquirippleDesign::coefficients_and_error`].
    pub fn coefficients(&self) -> Result<Vec<f64>> {
        Ok(self.coefficients_and_error()?.0)
    }

    /// Computes the largest weighted deviation of the design, in decibels below unity gain.
    ///
    /// Divide the linear deviation by a band's weight for that band's deviation. A zero deviation
    /// gives positive infinity.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`EquirippleDesign::coefficients_and_error`].
    pub fn ripple_db(&self) -> Result<f64> {
        let (_, error) = self.coefficients_and_error()?;
        if error <= 0.0 {
            return Ok(f64::INFINITY);
        }
        Ok(-20.0 * error.log10())
    }

    /// The filter's constant group delay, in samples.
    pub fn group_delay_samples(&self) -> f64 {
        (self.taps as f64 - 1.0) / 2.0
    }
}
