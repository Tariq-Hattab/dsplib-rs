// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2003-2022 Robert Oostenveld, Arjen Stolk
// SPDX-FileCopyrightText: 2003-2022 Andreas Widmann and Jan-Mathijs Schoffelen
// SPDX-FileCopyrightText: 2005-2014 Andreas Widmann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: GPL-3.0-or-later

//! Windowed-sinc finite impulse response (FIR) filters with half-amplitude cutoffs.
//! [`WindowedSincRequest`] follows the `firws` filter type of FieldTrip 20251218.
//! [`CutoffScaledSincRequest`] follows its `fir` type, which is MATLAB's `fir1`.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::primitives::design::fir::window::{FirBand, FirDesign};
use dsplib_core::invalid;
use dsplib_tapers::Window;

/// The taper of a [`WindowedSincRequest`], with FieldTrip's length rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", tag = "taper")]
#[non_exhaustive]
pub enum WindowedSincTaper {
    /// Uses order `3.3 * rate / transition`. This is FieldTrip's default.
    Hamming,
    /// Uses order `3.1 * rate / transition`. The taper is zero at both ends.
    Hann,
    /// Uses order `5.5 * rate / transition`.
    Blackman,
    /// Kaiser's window and order for a peak passband and stopband deviation.
    Kaiser {
        /// The largest deviation from the ideal response, as a fraction.
        /// FieldTrip's default is 0.001, which is 60 dB.
        deviation: f64,
    },
}

/// A band to design as a windowed sinc, with an optional transition width or order.
/// Follows FieldTrip's `firws`.
///
/// # Examples
///
/// ```
/// use dsplib_filter::{DEFAULT_FIR_TAP_LIMIT, FirBand, WindowedSincRequest, WindowedSincTaper};
///
/// let recipe = WindowedSincRequest {
///     sample_rate_hz: 500.0,
///     band: FirBand::Lowpass { cutoff_hz: 40.0 },
///     taper: WindowedSincTaper::Hamming,
///     transition_hz: None,
///     order: None,
///     max_taps: DEFAULT_FIR_TAP_LIMIT,
/// }
/// .resolve()?;
/// // A 10 Hz transition: order 3.3 * 500 / 10 = 165, rounded up to 166.
/// assert_eq!(recipe.transition_hz, Some(10.0));
/// assert_eq!(recipe.coefficients()?.len(), 167);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WindowedSincRequest {
    /// Sampling rate in hertz. Nyquist is half of it.
    pub sample_rate_hz: f64,
    /// The band, with its cutoffs in hertz.
    pub band: FirBand,
    /// The taper and its length rule.
    pub taper: WindowedSincTaper,
    /// Transition width in hertz. `None` applies FieldTrip's default,
    /// [`Self::default_transition_hz`].
    pub transition_hz: Option<f64>,
    /// Filter order, the tap count less one. `None` derives it from the
    /// transition width. It must be even.
    pub order: Option<usize>,
    /// The largest tap count this request resolves to. A stored request
    /// without it takes [`crate::DEFAULT_FIR_TAP_LIMIT`].
    #[serde(default = "crate::primitives::design::fir::window::default_fir_tap_limit")]
    pub max_taps: usize,
}

/// A resolved [`WindowedSincRequest`]: the filter and the numbers it used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WindowedSincRecipe {
    /// Number of taps, odd.
    pub taps: usize,
    /// The band, with its cutoffs in hertz.
    pub band: FirBand,
    /// The taper, with the Kaiser shape parameter resolved.
    pub window: Window,
    /// The transition width the order came from. `None` when the order was
    /// given.
    pub transition_hz: Option<f64>,
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// The largest `taps` this recipe builds, from its request. A stored
    /// recipe without it takes [`crate::DEFAULT_FIR_TAP_LIMIT`].
    #[serde(default = "crate::primitives::design::fir::window::default_fir_tap_limit")]
    pub max_taps: usize,
}

/// The two cutoffs of a band, the lower one `None` for a low-pass and the
/// upper one `None` for a high-pass, after checking them.
fn cutoffs(band: FirBand, sample_rate_hz: f64) -> Result<(Option<f64>, Option<f64>)> {
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    let nyquist = sample_rate_hz / 2.0;
    let edges = match band {
        FirBand::Lowpass { cutoff_hz } => (None, Some(cutoff_hz)),
        FirBand::Highpass { cutoff_hz } => (Some(cutoff_hz), None),
        FirBand::Bandpass { low_hz, high_hz } | FirBand::Bandstop { low_hz, high_hz } => {
            if low_hz >= high_hz {
                return Err(invalid(format!(
                    "the lower cutoff frequency {low_hz} Hz is not below the upper cutoff frequency {high_hz} Hz"
                )));
            }
            (Some(low_hz), Some(high_hz))
        }
    };
    for edge in [edges.0, edges.1].into_iter().flatten() {
        if !(edge.is_finite() && edge > 0.0 && edge < nyquist) {
            return Err(invalid(format!(
                "a cutoff frequency must lie strictly between zero and the Nyquist frequency ({nyquist} Hz), not {edge}"
            )));
        }
    }
    Ok(edges)
}

/// The tap count for an order, rejecting one above `max_taps`.
fn taps_for(order: f64, max_taps: usize) -> Result<usize> {
    if !(order.is_finite() && order >= 0.0 && order < max_taps as f64) {
        return Err(invalid(format!(
            "an order of {order} needs more taps than the max_taps of {max_taps}"
        )));
    }
    Ok(order as usize + 1)
}

impl WindowedSincRequest {
    /// Computes the default transition width for this band, by FieldTrip's rule.
    ///
    /// The width is a quarter of the lower cutoff, or 2 Hz if that is larger. Twice the lower
    /// cutoff, twice the room above the upper cutoff and the band's width each limit it.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the
    /// sampling rate is not positive and finite, or when a cutoff is not
    /// strictly between zero and Nyquist or the cutoffs are out of order.
    pub fn default_transition_hz(&self) -> Result<f64> {
        let (low, high) = cutoffs(self.band, self.sample_rate_hz)?;
        let nyquist = self.sample_rate_hz / 2.0;
        let lower = low.or(high).unwrap_or(nyquist);
        let mut width = (0.25 * lower).max(2.0);
        if let Some(low) = low {
            width = width.min(2.0 * low);
        }
        if let Some(high) = high {
            width = width.min(2.0 * (nyquist - high));
        }
        match (low, high) {
            (Some(low), Some(high)) => width = width.min(high - low),
            // A single cutoff is both the lower and the upper edge.
            (None, Some(edge)) => width = width.min(2.0 * edge),
            (Some(edge), None) => width = width.min(2.0 * (nyquist - edge)),
            (None, None) => {}
        }
        Ok(width)
    }

    /// Resolves every default and reports the filter that results.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the
    /// sampling rate is not positive and finite, when a cutoff is not strictly
    /// between zero and Nyquist or the cutoffs are out of order, when the
    /// transition width is not positive and finite, when a Kaiser deviation is
    /// not strictly between zero and one, when a given order is odd, or when the
    /// tap count is above `max_taps`.
    pub fn resolve(&self) -> Result<WindowedSincRecipe> {
        cutoffs(self.band, self.sample_rate_hz)?;
        let window = match self.taper {
            WindowedSincTaper::Hamming => Window::Hamming,
            WindowedSincTaper::Hann => Window::Hann,
            WindowedSincTaper::Blackman => Window::Blackman,
            WindowedSincTaper::Kaiser { deviation } => {
                if !(deviation.is_finite() && deviation > 0.0 && deviation < 1.0) {
                    return Err(invalid(format!(
                        "a Kaiser deviation lies strictly between zero and one, not {deviation}"
                    )));
                }
                Window::kaiser_for(-20.0 * deviation.log10())?
            }
        };
        let (taps, transition_hz) = match self.order {
            Some(order) => {
                if !order.is_multiple_of(2) {
                    return Err(invalid(format!(
                        "a windowed-sinc order must be even, not {order}"
                    )));
                }
                (taps_for(order as f64, self.max_taps)?, None)
            }
            None => {
                let width = match self.transition_hz {
                    Some(width) => width,
                    None => self.default_transition_hz()?,
                };
                if !(width.is_finite() && width > 0.0) {
                    return Err(invalid(format!(
                        "a transition width must be positive and finite, not {width}"
                    )));
                }
                let raw = match self.taper {
                    WindowedSincTaper::Hamming => 3.3 * self.sample_rate_hz / width,
                    WindowedSincTaper::Hann => 3.1 * self.sample_rate_hz / width,
                    WindowedSincTaper::Blackman => 5.5 * self.sample_rate_hz / width,
                    // Kaiser's order for the attenuation the deviation sets.
                    WindowedSincTaper::Kaiser { deviation } => {
                        (-20.0 * deviation.log10() - 7.95)
                            / (2.285 * 2.0 * std::f64::consts::PI * width / self.sample_rate_hz)
                    }
                };
                // Rounded up to the next even order.
                let order = raw.ceil();
                let order = order + order.rem_euclid(2.0);
                (taps_for(order.max(2.0), self.max_taps)?, Some(width))
            }
        };
        Ok(WindowedSincRecipe {
            taps,
            band: self.band,
            window,
            transition_hz,
            sample_rate_hz: self.sample_rate_hz,
            max_taps: self.max_taps,
        })
    }
}

impl WindowedSincRecipe {
    /// Computes the filter's coefficients.
    ///
    /// A low-pass uses windowed sinc coefficients that sum to one. Subtract a low-pass from a
    /// centered impulse for a high-pass, or subtract a band-pass for a band-stop.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `taps` is
    /// even, and the errors of [`FirDesign::coefficients`] for each low-pass.
    pub fn coefficients(&self) -> Result<Vec<f64>> {
        if self.taps.is_multiple_of(2) {
            return Err(invalid("a windowed-sinc band needs an odd tap count"));
        }
        let lowpass = |cutoff_hz: f64| {
            FirDesign {
                taps: self.taps,
                band: FirBand::Lowpass { cutoff_hz },
                window: self.window,
                sample_rate_hz: self.sample_rate_hz,
                max_taps: self.max_taps,
            }
            .coefficients()
        };
        let center = self.taps / 2;
        let mut taps = match self.band {
            FirBand::Lowpass { cutoff_hz } => lowpass(cutoff_hz)?,
            FirBand::Highpass { cutoff_hz } => lowpass(cutoff_hz)?.iter().map(|v| -v).collect(),
            FirBand::Bandpass { low_hz, high_hz } | FirBand::Bandstop { low_hz, high_hz } => {
                let low = lowpass(low_hz)?;
                let sign = if matches!(self.band, FirBand::Bandstop { .. }) {
                    -1.0
                } else {
                    1.0
                };
                lowpass(high_hz)?
                    .iter()
                    .zip(&low)
                    .map(|(high, low)| sign * (high - low))
                    .collect()
            }
        };
        if matches!(
            self.band,
            FirBand::Highpass { .. } | FirBand::Bandstop { .. }
        ) {
            taps[center] += 1.0;
        }
        Ok(taps)
    }

    /// The filter's constant group delay, in samples.
    #[must_use]
    pub fn group_delay_samples(&self) -> f64 {
        (self.taps as f64 - 1.0) / 2.0
    }
}

/// A band to design as a Hamming-windowed sinc, with a default order that scales with
/// the cutoff. Follows FieldTrip's `fir` type, which is MATLAB's `fir1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CutoffScaledSincRequest {
    /// Sampling rate in hertz. Nyquist is half of it.
    pub sample_rate_hz: f64,
    /// The band, with its cutoffs in hertz.
    pub band: FirBand,
    /// Filter order, the tap count less one. `None` applies FieldTrip's rule: three
    /// times the whole part of `rate / lower cutoff`, raised to even for a high-pass or
    /// band-stop.
    pub order: Option<usize>,
    /// The largest tap count this request resolves to. A stored request
    /// without it takes [`crate::DEFAULT_FIR_TAP_LIMIT`].
    #[serde(default = "crate::primitives::design::fir::window::default_fir_tap_limit")]
    pub max_taps: usize,
}

/// A resolved [`CutoffScaledSincRequest`]: the filter and the order it used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CutoffScaledSincRecipe {
    /// Number of taps. Odd for a high-pass or band-stop.
    pub taps: usize,
    /// The band, with its cutoffs in hertz.
    pub band: FirBand,
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// The largest `taps` this recipe builds, from its request. A stored
    /// recipe without it takes [`crate::DEFAULT_FIR_TAP_LIMIT`].
    #[serde(default = "crate::primitives::design::fir::window::default_fir_tap_limit")]
    pub max_taps: usize,
}

impl CutoffScaledSincRequest {
    /// Resolves the order and reports the filter that results.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the
    /// sampling rate is not positive and finite, when a cutoff is not strictly
    /// between zero and Nyquist or the cutoffs are out of order, when a given
    /// order is odd for a high-pass or band-stop, or when the tap count is above
    /// `max_taps`.
    pub fn resolve(&self) -> Result<CutoffScaledSincRecipe> {
        let (low, high) = cutoffs(self.band, self.sample_rate_hz)?;
        let needs_even = matches!(
            self.band,
            FirBand::Highpass { .. } | FirBand::Bandstop { .. }
        );
        let order = match self.order {
            Some(order) if needs_even && !order.is_multiple_of(2) => {
                return Err(invalid(format!(
                    "a high-pass or band-stop needs an even order, not {order}"
                )));
            }
            Some(order) => order as f64,
            None => {
                let lower = low.or(high).unwrap_or(self.sample_rate_hz);
                let order = 3.0 * (self.sample_rate_hz / lower).trunc();
                if needs_even {
                    order + order.rem_euclid(2.0)
                } else {
                    order
                }
            }
        };
        Ok(CutoffScaledSincRecipe {
            taps: taps_for(order, self.max_taps)?,
            band: self.band,
            sample_rate_hz: self.sample_rate_hz,
            max_taps: self.max_taps,
        })
    }
}

impl CutoffScaledSincRecipe {
    /// Computes the filter's coefficients.
    ///
    /// They are the Hamming-windowed ideal response. The gain is one at zero frequency, at Nyquist
    /// for a high-pass, or at the arithmetic center of a band-pass, as in SciPy's `firwin`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`FirDesign::coefficients`].
    pub fn coefficients(&self) -> Result<Vec<f64>> {
        FirDesign {
            taps: self.taps,
            band: self.band,
            window: Window::Hamming,
            sample_rate_hz: self.sample_rate_hz,
            max_taps: self.max_taps,
        }
        .coefficients()
    }

    /// The filter's constant group delay, in samples.
    #[must_use]
    pub fn group_delay_samples(&self) -> f64 {
        (self.taps as f64 - 1.0) / 2.0
    }
}
