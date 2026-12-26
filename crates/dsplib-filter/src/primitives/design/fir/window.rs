// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Windowed-sinc design of finite impulse response (FIR) filters, as SciPy's `firwin`. The taper
//! controls rejection, and the tap count controls transition width. [`kaiser_length`] estimates
//! the length from both requirements.

use crate::Result;
use dsplib_core::invalid;
use dsplib_tapers::{Sampling, Window};

/// The default `max_taps` of every FIR design and request: about 17 minutes of
/// taps at a 1 kHz sampling rate. A design rejects a tap count above its `max_taps`.
pub const DEFAULT_FIR_TAP_LIMIT: usize = 1 << 20;

/// [`DEFAULT_FIR_TAP_LIMIT`], for a stored design without a `max_taps`.
#[doc(hidden)]
pub fn default_fir_tap_limit() -> usize {
    DEFAULT_FIR_TAP_LIMIT
}

/// Which part of the spectrum a windowed-sinc filter keeps.
///
/// Edges are in hertz, strictly inside `(0, Nyquist)`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", tag = "band")]
#[non_exhaustive]
pub enum FirBand {
    /// Keeps frequencies below the cutoff.
    Lowpass {
        /// The -6 dB point in hertz.
        cutoff_hz: f64,
    },
    /// Keeps frequencies above the cutoff.
    Highpass {
        /// The -6 dB point in hertz.
        cutoff_hz: f64,
    },
    /// Keeps frequencies between the two edges.
    Bandpass {
        /// The lower -6 dB point in hertz.
        low_hz: f64,
        /// The upper -6 dB point in hertz. It must be above `low_hz`.
        high_hz: f64,
    },
    /// Removes frequencies between the two edges.
    Bandstop {
        /// The lower -6 dB point in hertz.
        low_hz: f64,
        /// The upper -6 dB point in hertz. It must be above `low_hz`.
        high_hz: f64,
    },
}

/// The settings of a windowed-sinc filter with one band. A cutoff marks half amplitude, about
/// -6 dB per pass. Matches SciPy's `firwin`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FirDesign {
    /// Number of taps. A high-pass or band-stop needs an odd count: an even-length
    /// linear-phase filter is zero at Nyquist, where those two need gain.
    pub taps: usize,
    /// The band to keep or remove, with its edges in hertz.
    pub band: FirBand,
    /// The taper applied to the ideal sinc, sampled symmetric.
    pub window: Window,
    /// Sampling rate in hertz. Nyquist is half of it.
    pub sample_rate_hz: f64,
    /// The largest `taps` this design builds. [`DEFAULT_FIR_TAP_LIMIT`] when
    /// a stored design leaves it out.
    #[serde(default = "default_fir_tap_limit")]
    pub max_taps: usize,
}

/// Returns `sin(pi x) / (pi x)` for nonzero `x` and its limiting value of one at zero.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let scaled = std::f64::consts::PI * x;
        scaled.sin() / scaled
    }
}

/// A windowed-sinc filter with any number of band edges.
///
/// Zero frequency passes when `pass_zero` is true, and each edge switches between
/// passing and stopping. [`FirDesign`] is the one-band form.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MultiEdgeFirDesign {
    /// Number of taps. It must be odd when Nyquist passes: an even-length
    /// linear-phase filter is zero there.
    pub taps: usize,
    /// The band edges in hertz, the -6 dB points, strictly increasing and
    /// strictly between zero and Nyquist.
    pub cutoffs_hz: Vec<f64>,
    /// Whether zero frequency is in a passband.
    pub pass_zero: bool,
    /// The taper applied to the ideal sinc, sampled symmetric.
    pub window: Window,
    /// A transition width in hertz, SciPy's `width`. When given, the Kaiser taper that
    /// [`kaiser_atten`] and [`Window::kaiser_for`] give for this width replaces
    /// `window`.
    #[serde(default)]
    pub width_hz: Option<f64>,
    /// Whether to scale to unit gain in the first passband: at zero frequency when it
    /// passes, at Nyquist when the first passband ends there, and at the band center
    /// otherwise.
    pub scale: bool,
    /// Sampling rate in hertz. Nyquist is half of it.
    pub sample_rate_hz: f64,
    /// The largest `taps` this design builds. [`DEFAULT_FIR_TAP_LIMIT`] when
    /// a stored design leaves it out.
    #[serde(default = "default_fir_tap_limit")]
    pub max_taps: usize,
}

impl MultiEdgeFirDesign {
    /// Computes the filter's coefficients.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `taps` is
    /// zero or above `max_taps`, when the tap buffer size overflows, when the sampling rate
    /// is not positive and finite, when there is no edge, when an edge is not strictly between
    /// zero and Nyquist, when the edges do not strictly increase, when Nyquist
    /// passes with an even tap count, when [`kaiser_atten`] or
    /// [`Window::values`] rejects the taper, when the gain at the scaling
    /// frequency is zero or not finite, or when a coefficient is not finite.
    pub fn coefficients(&self) -> Result<Vec<f64>> {
        dsplib_core::execution::bytes(self.taps, size_of::<f64>())?;
        if self.taps == 0 || self.taps > self.max_taps {
            return Err(invalid(
                "the tap count must be positive and within the design's max_taps",
            ));
        }
        if !(self.sample_rate_hz.is_finite() && self.sample_rate_hz > 0.0) {
            return Err(invalid("sampling rate must be a positive frequency"));
        }
        if self.cutoffs_hz.is_empty() {
            return Err(invalid("give at least one band edge"));
        }
        let nyquist = self.sample_rate_hz / 2.0;
        if self
            .cutoffs_hz
            .iter()
            .any(|edge| !(*edge > 0.0 && *edge < nyquist))
        {
            return Err(invalid(
                "every band edge must be finite and lie strictly between zero and the Nyquist frequency",
            ));
        }
        if self.cutoffs_hz.windows(2).any(|pair| pair[1] <= pair[0]) {
            return Err(invalid("the band edges must strictly increase"));
        }
        let pass_nyquist = self.cutoffs_hz.len().is_multiple_of(2) == self.pass_zero;
        if pass_nyquist && self.taps.is_multiple_of(2) {
            return Err(invalid(
                "a filter that passes the Nyquist frequency needs an odd tap count: \
                 an even-length linear-phase filter is forced to zero at the Nyquist frequency",
            ));
        }
        let window = match self.width_hz {
            Some(width) => {
                Window::kaiser_for(kaiser_atten(self.taps, width, self.sample_rate_hz)?)?
            }
            None => self.window,
        };
        // Each pair of edges, as fractions of Nyquist, is one passband.
        let mut edges = Vec::with_capacity(self.cutoffs_hz.len() + 2);
        if self.pass_zero {
            edges.push(0.0);
        }
        edges.extend(self.cutoffs_hz.iter().map(|edge| edge / nyquist));
        if pass_nyquist {
            edges.push(1.0);
        }
        let center = (self.taps as f64 - 1.0) / 2.0;
        // The ideal low-pass of edge `e` has impulse response `e * sinc(e n)`.
        // A passband is the difference of two.
        let mut coefficients = vec![0.0; self.taps];
        for &[left, right] in edges.as_chunks::<2>().0 {
            for (index, value) in coefficients.iter_mut().enumerate() {
                let offset = index as f64 - center;
                *value += right * sinc(right * offset);
                *value -= left * sinc(left * offset);
            }
        }
        let taper = window.values(self.taps, Sampling::Symmetric)?;
        for (value, weight) in coefficients.iter_mut().zip(&taper) {
            *value *= weight;
        }
        if self.scale {
            let reference = match (edges[0], edges[1]) {
                (0.0, _) => 0.0,
                (_, 1.0) => 1.0,
                (left, right) => 0.5 * (left + right),
            };
            // The zero-phase response at the reference frequency, with its sign.
            let gain: f64 = coefficients
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    value * (std::f64::consts::PI * (index as f64 - center) * reference).cos()
                })
                .sum();
            if !(gain.is_finite() && gain != 0.0) {
                return Err(invalid(
                    "the windowed design has no passband gain to scale by. The tap count \
                     is too low for these edges",
                ));
            }
            for value in &mut coefficients {
                *value /= gain;
            }
        }
        if !coefficients.iter().all(|value| value.is_finite()) {
            return Err(invalid("the FIR design produced a non-finite coefficient"));
        }
        Ok(coefficients)
    }
}

impl FirDesign {
    /// Computes the filter's coefficients.
    ///
    /// They are the windowed ideal sinc with unit gain at one frequency: zero for a low-pass or
    /// band-stop, Nyquist for a high-pass, and the band's center for a band-pass.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `taps` is zero or above `max_taps`, when the sampling rate is not positive
    /// and finite, when a high-pass or band-stop has an even tap count, when a
    /// band edge is not finite or not strictly between zero and Nyquist, when the
    /// lower edge is not below the upper one, when [`Window::values`] rejects the
    /// taper, when the gain at the reference frequency is zero or not finite, or
    /// when a coefficient is not finite.
    pub fn coefficients(&self) -> Result<Vec<f64>> {
        self.multi_edge()?.coefficients()
    }

    /// The same filter as a [`MultiEdgeFirDesign`].
    fn multi_edge(&self) -> Result<MultiEdgeFirDesign> {
        if self.taps.is_multiple_of(2)
            && matches!(
                self.band,
                FirBand::Highpass { .. } | FirBand::Bandstop { .. }
            )
        {
            return Err(invalid(
                "a high-pass or band-stop windowed-sinc filter needs an odd tap count: \
                 an even-length linear-phase filter is forced to zero at the Nyquist frequency",
            ));
        }
        let (cutoffs_hz, pass_zero) = match self.band {
            FirBand::Lowpass { cutoff_hz } => (vec![cutoff_hz], true),
            FirBand::Highpass { cutoff_hz } => (vec![cutoff_hz], false),
            FirBand::Bandpass { low_hz, high_hz } | FirBand::Bandstop { low_hz, high_hz } => {
                if low_hz.is_finite() && high_hz.is_finite() && low_hz >= high_hz {
                    return Err(invalid("the lower band edge must be below the upper one"));
                }
                (
                    vec![low_hz, high_hz],
                    matches!(self.band, FirBand::Bandstop { .. }),
                )
            }
        };
        Ok(MultiEdgeFirDesign {
            taps: self.taps,
            cutoffs_hz,
            pass_zero,
            window: self.window,
            width_hz: None,
            scale: true,
            sample_rate_hz: self.sample_rate_hz,
            max_taps: self.max_taps,
        })
    }

    /// The filter's constant group delay, in samples.
    ///
    /// `(N - 1) / 2` for `N` taps. An even tap count gives a half-integer delay,
    /// which shifting whole samples cannot compensate.
    pub fn group_delay_samples(&self) -> f64 {
        (self.taps as f64 - 1.0) / 2.0
    }
}

/// Computes the length and the Kaiser window that reach `attenuation_db` of rejection
/// across `transition_hz`. Matches SciPy's `kaiserord`.
///
/// # Length
///
/// The length is `ceil((|A| - 7.95) / (2.285 pi w) + 1)`, where `A` is the attenuation
/// and `w` the transition width as a fraction of Nyquist. It may be even. The window is
/// that of [`Window::kaiser_for`].
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `sample_rate_hz` is nonpositive
/// or nonfinite, `transition_hz` is nonfinite or outside the open interval from zero to Nyquist,
/// the absolute attenuation is below 8 dB or nonfinite, or the length exceeds `max_taps`.
pub fn kaiserord(
    transition_hz: f64,
    attenuation_db: f64,
    sample_rate_hz: f64,
    max_taps: usize,
) -> Result<(usize, Window)> {
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    if !(transition_hz.is_finite() && transition_hz > 0.0 && transition_hz < sample_rate_hz / 2.0) {
        return Err(invalid(
            "the transition width must be finite and narrower than the Nyquist frequency",
        ));
    }
    let attenuation_db = attenuation_db.abs();
    if !(attenuation_db.is_finite() && attenuation_db >= 8.0) {
        return Err(invalid(
            "the attenuation must be at least 8 dB for the Kaiser formula",
        ));
    }
    let window = Window::kaiser_for(attenuation_db)?;
    let width = transition_hz / (sample_rate_hz / 2.0);
    let length = (attenuation_db - 7.95) / 2.285 / (std::f64::consts::PI * width) + 1.0;
    // Checked before the cast, which saturates.
    if length > max_taps as f64 {
        return Err(invalid(
            "the requested transition and attenuation need more taps than max_taps",
        ));
    }
    Ok((length.ceil() as usize, window))
}

/// Computes the rejection in decibels that Kaiser's rule predicts for `taps` taps
/// across a transition `transition_hz` wide. Matches SciPy's `kaiser_atten`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
/// `sample_rate_hz` is not positive and finite or `transition_hz` is not
/// finite.
pub fn kaiser_atten(taps: usize, transition_hz: f64, sample_rate_hz: f64) -> Result<f64> {
    if !sample_rate_hz.is_finite() || sample_rate_hz <= 0.0 || !transition_hz.is_finite() {
        return Err(invalid(
            "the sampling rate must be positive and the transition finite",
        ));
    }
    let width = transition_hz / (sample_rate_hz / 2.0);
    Ok(2.285 * (taps as f64 - 1.0) * std::f64::consts::PI * width + 7.95)
}

/// Computes the length of [`kaiserord`] rounded up to an odd count of at least three,
/// and its window.
///
/// With an odd count every band type works and the delay is a whole number of samples.
///
/// # Errors
///
/// Returns the errors of [`kaiserord`].
pub fn kaiser_length(
    transition_hz: f64,
    attenuation_db: f64,
    sample_rate_hz: f64,
    max_taps: usize,
) -> Result<(usize, Window)> {
    kaiser_length_at_least(transition_hz, attenuation_db, sample_rate_hz, 3, max_taps)
}

/// Computes the length and window of [`kaiser_length`] with `least_taps` as the smallest
/// length.
///
/// # Errors
///
/// Returns the errors of [`kaiserord`].
pub fn kaiser_length_at_least(
    transition_hz: f64,
    attenuation_db: f64,
    sample_rate_hz: f64,
    least_taps: usize,
    max_taps: usize,
) -> Result<(usize, Window)> {
    let (taps, window) = kaiserord(transition_hz, attenuation_db, sample_rate_hz, max_taps)?;
    let taps = (taps | 1).max(least_taps);
    if taps > max_taps {
        return Err(invalid(
            "the requested transition and attenuation need more taps than max_taps",
        ));
    }
    Ok((taps, window))
}
