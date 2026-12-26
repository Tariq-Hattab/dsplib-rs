// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Frequency-sampling design of finite impulse response (FIR) filters: the gain curve is
//! interpolated on a uniform grid with linear phase, and the inverse transform is cut to
//! length and tapered. Matches SciPy's `firwin2`.

use realfft::RealFftPlanner;
use rustfft::num_complex::Complex64 as Complex;
use serde::{Deserialize, Serialize};

use crate::{DspError, Result};
use dsplib_core::invalid;
use dsplib_tapers::{Sampling, Window};

/// A response curve and the filter to fit to it. Abrupt gain changes can cause ringing.
/// Matches SciPy's `firwin2`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FrequencySamplingDesign {
    /// Number of taps, one or more. An even count makes a type II filter, or type IV when
    /// antisymmetric, and the delay is not a whole number of samples. A type II filter is zero at
    /// Nyquist, so its gain there must be zero.
    pub taps: usize,
    /// Frequencies in hertz, non-decreasing, starting at zero and ending at
    /// Nyquist. Repeating a frequency requests a step there.
    pub frequencies_hz: Vec<f64>,
    /// The gain wanted at each frequency. Same length as `frequencies_hz`.
    pub gains: Vec<f64>,
    /// The taper, sampled [`Sampling::Symmetric`] so the impulse response's two
    /// ends match.
    pub window: Window,
    /// Sampling rate in hertz. Nyquist is half of it.
    pub sample_rate_hz: f64,
    /// An antisymmetric filter with a quarter turn of phase. It is type III for an odd
    /// tap count, with zero gain at zero and Nyquist, and type IV for an even one, with
    /// zero gain at zero.
    #[serde(default)]
    pub antisymmetric: bool,
    /// The number of grid points from zero to Nyquist, SciPy's `nfreqs`. It must exceed
    /// `taps`. Unset is the power of two at or above `taps`, plus one.
    #[serde(default)]
    pub grid_size: Option<usize>,
    /// The largest `taps` this design builds. A stored design without it
    /// takes [`crate::DEFAULT_FIR_TAP_LIMIT`].
    #[serde(default = "crate::primitives::design::fir::window::default_fir_tap_limit")]
    pub max_taps: usize,
}

impl FrequencySamplingDesign {
    /// Returns [`FrequencySamplingDesign::grid_size`] or the default number of frequency points.
    /// An unrepresentable default gives `usize::MAX`. The design rejects such a grid.
    #[must_use]
    pub fn grid_points(&self) -> usize {
        self.grid_size.unwrap_or_else(|| {
            self.taps
                .checked_next_power_of_two()
                .map_or(usize::MAX, |power| power + 1)
        })
    }

    fn validate(&self) -> Result<()> {
        if !(self.sample_rate_hz.is_finite() && self.sample_rate_hz > 0.0) {
            return Err(invalid("sampling rate must be a positive frequency"));
        }
        if self.taps == 0 || self.taps > self.max_taps {
            return Err(invalid(format!(
                "{} taps is outside one to the max_taps of {}",
                self.taps, self.max_taps
            )));
        }
        if self.grid_size.is_some_and(|points| points <= self.taps) {
            return Err(invalid(
                "the grid must have more points than the filter has taps",
            ));
        }
        if self.frequencies_hz.len() != self.gains.len() {
            return Err(invalid(format!(
                "{} frequencies against {} gains",
                self.frequencies_hz.len(),
                self.gains.len()
            )));
        }
        if self.frequencies_hz.len() < 2 {
            return Err(invalid("a response needs at least two points"));
        }
        if !self.frequencies_hz.iter().all(|value| value.is_finite())
            || !self.gains.iter().all(|value| value.is_finite())
        {
            return Err(invalid("every frequency and gain must be finite"));
        }
        let nyquist = self.sample_rate_hz / 2.0;
        if self.frequencies_hz[0] != 0.0 {
            return Err(invalid(format!(
                "the response must start at zero hertz, not {}",
                self.frequencies_hz[0]
            )));
        }
        if self.frequencies_hz[self.frequencies_hz.len() - 1] != nyquist {
            return Err(invalid(format!(
                "the response must end at the Nyquist frequency, {nyquist} Hz, not {}",
                self.frequencies_hz[self.frequencies_hz.len() - 1]
            )));
        }
        for pair in self.frequencies_hz.windows(2) {
            if pair[1] < pair[0] {
                return Err(invalid("the response's frequencies must not decrease"));
            }
        }
        // Three points at one frequency do not define a step.
        for triple in self.frequencies_hz.windows(3) {
            if triple[0] == triple[2] {
                return Err(invalid(format!(
                    "three points share {} Hz, and a step needs exactly two",
                    triple[0]
                )));
            }
        }
        // A step at either end has no side beyond it.
        let points = self.frequencies_hz.len();
        if self.frequencies_hz[1] == 0.0 || self.frequencies_hz[points - 2] == nyquist {
            return Err(invalid(
                "zero hertz and the Nyquist frequency must each appear once",
            ));
        }
        let even = self.taps.is_multiple_of(2);
        let (at_zero, at_nyquist) = (self.gains[0], self.gains[points - 1]);
        match (self.antisymmetric, even) {
            (false, true) if at_nyquist != 0.0 => Err(invalid(
                "an even-length symmetric filter is zero at the Nyquist frequency, so its gain there must be zero",
            )),
            (true, false) if at_zero != 0.0 || at_nyquist != 0.0 => Err(invalid(
                "an odd-length antisymmetric filter is zero at zero and the Nyquist frequency, \
                 so its gains there must be zero",
            )),
            (true, true) if at_zero != 0.0 => Err(invalid(
                "an antisymmetric filter is zero at zero hertz, so its gain there must be zero",
            )),
            _ => Ok(()),
        }
    }

    /// Computes the filter's coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the sampling rate is not positive
    /// and finite, when `taps` is zero or above `max_taps`, when the grid or transform size
    /// overflows, when the grid has at most `taps` points, when the frequency and gain lists
    /// differ in length or have fewer than two points, when a frequency or gain is not finite, when
    /// the frequencies do not start at zero, end at Nyquist and never decrease,
    /// when three points share one frequency, when a step is too close to its
    /// neighbor to separate, when the filter type forces a zero where the gain
    /// is not zero, or when [`Window::values`] rejects the taper. Returns
    /// [`DspError::Kernel`] when the inverse FFT fails. Returns
    /// [`DspError::NonFinite`] when a coefficient is NaN or infinite.
    pub fn coefficients(&self) -> Result<Vec<f64>> {
        self.validate()?;
        let nyquist = self.sample_rate_hz / 2.0;
        let points = self.grid_points();
        dsplib_core::execution::bytes(points, size_of::<Complex>())?;
        let length = 2 * (points - 1);

        // A repeated frequency requests a step. Move the two knots apart by one machine epsilon
        // times Nyquist on each side to give the interpolator a positive interval.
        let mut knots = self.frequencies_hz.clone();
        let epsilon = f64::EPSILON * nyquist;
        for index in 0..knots.len() - 1 {
            if knots[index] == knots[index + 1] {
                knots[index] -= epsilon;
                knots[index + 1] += epsilon;
            }
        }
        if knots.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(invalid(
                "a frequency is too close to a step to separate from it",
            ));
        }

        let mut planner = RealFftPlanner::<f64>::new();
        let inverse = planner.plan_fft_inverse(length);
        let mut spectrum = inverse.make_input_vec();
        let mut series = inverse.make_output_vec();

        // The linear phase that centers the impulse response. Without it the
        // response would be split between the start and the end of the
        // transform and truncation would keep half of each.
        let delay = (self.taps as f64 - 1.0) / 2.0;
        // One whole step per point, and Nyquist exactly last.
        let step = nyquist / (points as f64 - 1.0);
        let last = spectrum.len() - 1;
        for (index, bin) in spectrum.iter_mut().enumerate() {
            let frequency = if index == last {
                nyquist
            } else {
                index as f64 * step
            };
            let gain = interpolate(&knots, &self.gains, frequency);
            let angle = -delay * std::f64::consts::PI * frequency / nyquist;
            let (sine, cosine) = angle.sin_cos();
            // An antisymmetric filter takes a further quarter turn.
            *bin = if self.antisymmetric {
                Complex::new(-gain * sine, gain * cosine)
            } else {
                Complex::new(gain * cosine, gain * sine)
            };
        }
        // The inverse transform reads only the real parts of the DC and Nyquist bins.
        spectrum[0].im = 0.0;
        spectrum[last].im = 0.0;

        inverse
            .process(&mut spectrum, &mut series)
            .map_err(|error| DspError::Kernel(format!("inverse FFT failed: {error}")))?;

        let taper = self.window.values(self.taps, Sampling::Symmetric)?;
        let scale = 1.0 / length as f64;
        let mut coefficients: Vec<f64> = series[..self.taps]
            .iter()
            .zip(&taper)
            .map(|(value, weight)| value * scale * weight)
            .collect();
        // The center of a type III filter is zero by symmetry.
        if self.antisymmetric && !self.taps.is_multiple_of(2) {
            coefficients[self.taps / 2] = 0.0;
        }
        if !coefficients.iter().all(|value| value.is_finite()) {
            return Err(DspError::NonFinite("response design"));
        }
        Ok(coefficients)
    }

    /// The filter's constant group delay, in samples.
    #[must_use]
    pub fn group_delay_samples(&self) -> f64 {
        (self.taps as f64 - 1.0) / 2.0
    }
}

/// Linear interpolation of `gains` over `knots` at `frequency`.
///
/// Outside the range the end value is held. This covers rounding that puts the last
/// grid point a fraction past the last knot.
fn interpolate(knots: &[f64], gains: &[f64], frequency: f64) -> f64 {
    if frequency <= knots[0] {
        return gains[0];
    }
    let last = knots.len() - 1;
    if frequency >= knots[last] {
        return gains[last];
    }
    let upper = knots.partition_point(|knot| *knot <= frequency);
    let lower = upper - 1;
    let span = knots[upper] - knots[lower];
    if span <= 0.0 {
        return gains[upper];
    }
    let fraction = (frequency - knots[lower]) / span;
    gains[lower] + fraction * (gains[upper] - gains[lower])
}
