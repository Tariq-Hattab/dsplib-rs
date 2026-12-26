// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Builds a zero-or-one gain curve by adding or subtracting one centered low-pass filter per
//! transition. The sum starts from a gain of one everywhere when the gain at Nyquist is one.
//! Matches the `firwin` design of MNE's `create_filter`.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::primitives::apply::fir::recipe::length_factor;
use crate::primitives::design::fir::window::{FirBand, FirDesign};
use dsplib_core::invalid;
use dsplib_tapers::Window;

/// A zero-or-one gain curve and the windowed-sinc filter that follows it. `taps` must cover
/// the narrowest transition. Matches the `firwin` design of MNE's `create_filter`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MultibandWindowedSinc {
    /// Sets the number of taps. It must be odd.
    pub taps: usize,
    /// Frequencies in hertz, non-decreasing, from zero to Nyquist.
    pub frequencies_hz: Vec<f64>,
    /// The gain at each frequency: zero or one. A change between two
    /// neighboring points is a transition.
    pub gains: Vec<f64>,
    /// The taper of every low-pass. Hann, Hamming and Blackman size each
    /// low-pass by [`length_factor`]. Any other taper gives every low-pass the full
    /// `taps`.
    pub window: Window,
    /// Sampling rate in hertz. Nyquist is half of it.
    pub sample_rate_hz: f64,
    /// The largest `taps` this design builds. A stored design without it
    /// takes [`crate::DEFAULT_FIR_TAP_LIMIT`].
    #[serde(default = "crate::primitives::design::fir::window::default_fir_tap_limit")]
    pub max_taps: usize,
}

impl MultibandWindowedSinc {
    fn validate(&self) -> Result<()> {
        if !(self.sample_rate_hz.is_finite() && self.sample_rate_hz > 0.0) {
            return Err(invalid("sampling rate must be a positive frequency"));
        }
        dsplib_core::execution::bytes(self.taps, size_of::<f64>())?;
        if self.taps.is_multiple_of(2) || self.taps > self.max_taps {
            return Err(invalid(format!(
                "this design needs an odd tap count up to its max_taps of {}, not {}",
                self.max_taps, self.taps
            )));
        }
        if self.frequencies_hz.len() != self.gains.len() || self.frequencies_hz.len() < 2 {
            return Err(invalid(
                "give one gain per frequency, and at least two of each",
            ));
        }
        let nyquist = self.sample_rate_hz / 2.0;
        if self.frequencies_hz[0] != 0.0
            || self.frequencies_hz[self.frequencies_hz.len() - 1] != nyquist
        {
            return Err(invalid(format!(
                "the gain curve must run from zero to the Nyquist frequency ({nyquist} Hz)"
            )));
        }
        if self
            .frequencies_hz
            .windows(2)
            .any(|pair| !(pair[0].is_finite() && pair[1] >= pair[0]))
        {
            return Err(invalid("the frequencies must be finite and not decrease"));
        }
        if self.gains.iter().any(|gain| *gain != 0.0 && *gain != 1.0) {
            return Err(invalid("every gain in this design is zero or one"));
        }
        Ok(())
    }

    /// Computes the filter's coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the
    /// sampling rate is not positive and finite, when `taps` is even or above
    /// `max_taps`, when the tap buffer size overflows, when the frequency and gain lists
    /// differ in length or have fewer than two points, when the frequencies do not run from zero to
    /// Nyquist without decreasing, when a gain is not zero or one, when a
    /// transition needs more taps than `taps`, or when a low-pass fails
    /// [`FirDesign::coefficients`].
    pub fn coefficients(&self) -> Result<Vec<f64>> {
        self.validate()?;
        let taps = self.taps;
        let factor = length_factor(&self.window);
        let mut filter = vec![0.0; taps];
        let last = self.gains.len() - 1;
        if self.gains[last] == 1.0 {
            filter[taps / 2] = 1.0;
        }
        let (mut previous_frequency, mut previous_gain) =
            (self.frequencies_hz[last], self.gains[last]);
        for (&frequency, &gain) in self.frequencies_hz.iter().zip(&self.gains).rev().skip(1) {
            if gain != previous_gain {
                // Half the transition width over Nyquist. The order of operations
                // decides the rounding: 3.1 / 0.04 becomes 77.
                let nyquist = self.sample_rate_hz / 2.0;
                let transition = (previous_frequency / nyquist - frequency / nyquist) / 2.0;
                let own = match factor {
                    // Halves round to the even neighbor.
                    Some(factor) => {
                        let rounded = (factor / transition).round_ties_even();
                        if !(rounded.is_finite() && rounded <= self.max_taps as f64) {
                            return Err(invalid(format!(
                                "a {} Hz transition is too narrow to build",
                                previous_frequency - frequency
                            )));
                        }
                        // Round an even length up without overflowing at usize::MAX.
                        (rounded as usize) | 1
                    }
                    None => taps,
                };
                if own > taps {
                    return Err(invalid(format!(
                        "{taps} taps are too few for the {} Hz transition, which needs {own}",
                        previous_frequency - frequency
                    )));
                }
                let lowpass = FirDesign {
                    taps: own,
                    band: FirBand::Lowpass {
                        cutoff_hz: (previous_frequency + frequency) / 2.0,
                    },
                    window: self.window,
                    sample_rate_hz: self.sample_rate_hz,
                    max_taps: self.max_taps,
                }
                .coefficients()?;
                let offset = (taps - own) / 2;
                let sign = if gain == 0.0 { -1.0 } else { 1.0 };
                for (slot, value) in filter[offset..offset + own].iter_mut().zip(&lowpass) {
                    *slot += sign * value;
                }
            }
            (previous_frequency, previous_gain) = (frequency, gain);
        }
        Ok(filter)
    }

    /// The filter's constant group delay, in samples.
    #[must_use]
    pub fn group_delay_samples(&self) -> f64 {
        (self.taps as f64 - 1.0) / 2.0
    }
}
