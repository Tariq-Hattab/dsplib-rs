// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The taper shapes with their settings, and the two samplings.

use dsplib_core::invalid;

use crate::Result;
use crate::cosine_sums::{CosineTerms, cosine_sum, general_cosine};
use crate::dpss::{DpssNorm, slepian};
use crate::gaussian::{exponential, gaussian, general_gaussian};
use crate::kaiser::{kaiser, kaiser_bessel_derived, kaiser_beta};
use crate::shapes::{bartlett, bartlett_hann, bohman, cosine, lanczos, parzen, triangular, tukey};
use crate::sidelobe_level::{chebyshev, taylor};

/// Which of the two samplings of a taper to produce.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Sampling {
    /// Uses both endpoints of the window. Choose this sampling for filter design.
    Symmetric,
    /// The first `N` of a length-`N+1` symmetric window. Use for spectra.
    Periodic,
}

/// A taper shape.
///
/// A window with lower sidelobes has a wider main lobe. `Rectangular` has the
/// narrowest main lobe and the highest sidelobes.
///
/// # Equivalent functions
///
/// The values match SciPy's `scipy.signal.windows`. Its `triang`, `barthann`
/// and `chebwin` are `Triangular`, `BartlettHann` and `Chebyshev` here.
/// `HannWithoutZeroEnds` matches MATLAB's `hanning`.
///
/// # Serialized form
///
/// A window without settings serializes as its name, such as `"hamming"`. A
/// window with settings is its name as the one key, with the settings under
/// it, such as `{"kaiser": {"beta": 5.0}}`.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub enum Window {
    /// No taper. -13 dB first sidelobe.
    Rectangular,
    /// Triangular, reaching zero at both ends.
    Bartlett,
    /// Raised cosine. -31 dB first sidelobe, and the usual default for spectra.
    Hann,
    /// The symmetric Hann window of length `N + 2` without its two zero end
    /// points. It has one form, so the sampling does not change it.
    HannWithoutZeroEnds,
    /// The raised cosine adjusted to cancel the first sidelobe. -43 dB largest
    /// sidelobe.
    Hamming,
    /// -58 dB first sidelobe.
    Blackman,
    /// Four-term. -92 dB first sidelobe.
    BlackmanHarris,
    /// Four-term, with coefficients close to Blackman-Harris. -98 dB largest sidelobe.
    Nuttall,
    /// A wide main lobe with a flat top, for measuring the amplitude of a tone
    /// between two bin centers.
    FlatTop,
    /// A family set by one parameter. `beta = 0` is rectangular. A larger
    /// `beta` lowers the sidelobes and widens the main lobe.
    Kaiser {
        /// The shape parameter. Finite and at least zero.
        beta: f64,
    },
    /// A rectangle with cosine-tapered ends covering `alpha` of the length.
    /// `alpha = 0` is rectangular, `alpha = 1` is Hann.
    Tukey {
        /// The fraction of the length in the cosine ends, in `[0, 1]`. The
        /// default is 0.5.
        #[serde(default = "default_tukey_alpha")]
        alpha: f64,
    },
    /// Triangular without zero end points.
    Triangular,
    /// Parzen's piecewise cubic, a de la Vallée Poussin window.
    Parzen,
    /// Bohman's window: a triangle convolved with a half-cycle cosine.
    Bohman,
    /// The modified Bartlett-Hann window.
    BartlettHann,
    /// A half cycle of sine, the sine window.
    Cosine,
    /// A two-sided decaying exponential, the Poisson window.
    Exponential {
        /// The decay constant in samples. Finite and positive.
        tau: f64,
        /// Peak position in samples. `None` places the peak in the middle. A custom position
        /// requires periodic sampling.
        #[serde(default)]
        center: Option<f64>,
    },
    /// A Gaussian bell.
    Gaussian {
        /// The standard deviation in samples. Finite and positive.
        #[serde(rename = "standardDeviation")]
        standard_deviation: f64,
    },
    /// A generalized Gaussian: `exp(-0.5 |n / sigma|^(2 power))`. `power = 1`
    /// is the Gaussian window, and a large power tends to a rectangle.
    GeneralGaussian {
        /// The shape power. Finite.
        power: f64,
        /// The width in samples. Finite and positive.
        sigma: f64,
    },
    /// A cosine sum: `sum_k a_k cos(k x)` with `x` from `-pi` to `pi`.
    /// `[0.5, 0.5]` is Hann.
    GeneralCosine {
        /// The coefficients `a_k`, at most [`CosineTerms::CAPACITY`] of them.
        terms: CosineTerms,
    },
    /// The two-term cosine sum `alpha - (1 - alpha) cos(x)` with `x` from 0 to
    /// `2 pi`. `alpha = 0.5` is Hann and `alpha = 0.54` is Hamming.
    GeneralHamming {
        /// The constant term. Finite.
        alpha: f64,
    },
    /// The Lanczos window: the central lobe of a sinc.
    Lanczos,
    /// The Dolph-Chebyshev window: every sidelobe at the same level, with the
    /// narrowest main lobe for that level.
    Chebyshev {
        /// The sidelobe attenuation in decibels. Finite. The sign is ignored.
        #[serde(rename = "sidelobeAttenuation")]
        attenuation_db: f64,
    },
    /// Taylor's window, from radar: the first sidelobes near one level and the
    /// later ones falling away.
    Taylor {
        /// The number of nearly equal sidelobes next to the main lobe. At
        /// least one. The default is 4.
        #[serde(default = "default_near_sidelobes", rename = "nearSidelobes")]
        sidelobes: usize,
        /// The level of those sidelobes, in decibels below the main lobe.
        /// Finite. The default is 30.
        #[serde(default = "default_sidelobe_level", rename = "sidelobeLevel")]
        sidelobe_db: f64,
        /// Scale so that the middle of an odd window is one. The default is
        /// true.
        #[serde(default = "default_normalize")]
        normalize: bool,
    },
    /// The Kaiser-Bessel derived window of the modified discrete cosine
    /// transform in audio coding. It exists only in symmetric form with an
    /// even length.
    KaiserBesselDerived {
        /// The Kaiser shape parameter. Finite and at least zero.
        beta: f64,
    },
    /// The first discrete prolate spheroidal sequence (DPSS), the Slepian
    /// window: the taper of `length` samples with the most energy inside the
    /// band.
    Dpss {
        /// The time-half-bandwidth product. Positive and below half the
        /// length.
        #[serde(rename = "timeHalfBandwidth")]
        time_bandwidth: f64,
        /// How the taper is scaled. The default is [`DpssNorm::Approximate`].
        #[serde(default)]
        norm: DpssNorm,
    },
}

const fn default_tukey_alpha() -> f64 {
    0.5
}

const fn default_near_sidelobes() -> usize {
    4
}

const fn default_sidelobe_level() -> f64 {
    30.0
}

const fn default_normalize() -> bool {
    true
}

impl Window {
    /// Returns the window's `length` values.
    ///
    /// For a valid single-sample window the value is `1.0`. This avoids division by zero in the
    /// symmetric formulas.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `length` is zero, when an array size overflows, when a setting is outside its range,
    /// when the window does not exist for this length or sampling, or when a
    /// value is not finite.
    ///
    /// # Examples
    ///
    /// A periodic taper drops the repeated endpoint of the longer symmetric one.
    ///
    /// ```
    /// use dsplib_tapers::{Sampling, Window};
    ///
    /// let periodic = Window::Hann.values(4, Sampling::Periodic)?;
    /// let symmetric = Window::Hann.values(5, Sampling::Symmetric)?;
    /// assert_eq!(periodic, symmetric[..4]);
    /// # Ok::<(), dsplib_tapers::DspError>(())
    /// ```
    pub fn values(&self, length: usize, sampling: Sampling) -> Result<Vec<f64>> {
        if length == 0 {
            return Err(invalid("a window must have a positive length"));
        }
        match self {
            Window::Kaiser { beta } if !beta.is_finite() || *beta < 0.0 => {
                return Err(invalid(
                    "the Kaiser shape parameter must be finite and >= 0",
                ));
            }
            Window::Tukey { alpha } if !alpha.is_finite() || !(0.0..=1.0).contains(alpha) => {
                return Err(invalid("the Tukey taper fraction must lie in [0, 1]"));
            }
            _ => {}
        }
        self.check_shape_parameters(length, sampling)?;
        if length == 1 {
            return Ok(vec![1.0]);
        }
        let full_length = length
            .checked_add(usize::from(sampling == Sampling::Periodic))
            .ok_or_else(|| invalid("the periodic window length overflows"))?;
        dsplib_core::execution::bytes(full_length, size_of::<f64>())?;
        if let Window::Taylor { sidelobes, .. } = self {
            dsplib_core::execution::bytes(sidelobes - 1, size_of::<f64>())?;
        }
        if let Some(mut values) = self.symmetric_shape(full_length)? {
            values.truncate(length);
            if !values.iter().all(|value| value.is_finite()) {
                return Err(invalid("the window produced a non-finite value"));
            }
            return Ok(values);
        }
        // By definition, the periodic form is the symmetric form of one greater
        // length with its last value dropped.
        let (span, offset) = match (self, sampling) {
            (Window::HannWithoutZeroEnds, _) => (length + 1, 1),
            (_, Sampling::Symmetric) => (length - 1, 0),
            (_, Sampling::Periodic) => (length, 0),
        };
        let span = span as f64;
        let values = (0..length)
            .map(|index| {
                let position = (index + offset) as f64;
                match self {
                    Window::Rectangular => 1.0,
                    Window::Bartlett => bartlett(position, span),
                    Window::Kaiser { beta } => kaiser(*beta, position, span),
                    Window::Tukey { alpha } => tukey(*alpha, position, span),
                    other => cosine_sum(other, position, span),
                }
            })
            .collect::<Vec<f64>>();
        if !values.iter().all(|value| value.is_finite()) {
            return Err(invalid("the window produced a non-finite value"));
        }
        Ok(values)
    }

    /// Rejects settings outside their range, and a length or sampling the
    /// window does not have.
    fn check_shape_parameters(&self, length: usize, sampling: Sampling) -> Result<()> {
        let positive = |value: f64| value.is_finite() && value > 0.0;
        let refused = match self {
            Window::Exponential { tau, center } => {
                if center.is_some() && sampling == Sampling::Symmetric {
                    Some("an exponential window takes a center only in the periodic sampling")
                } else if !positive(*tau) || center.is_some_and(|c| !c.is_finite()) {
                    Some("the exponential decay must be positive and its center finite")
                } else {
                    None
                }
            }
            Window::Gaussian { standard_deviation } if !positive(*standard_deviation) => {
                Some("the Gaussian standard deviation must be positive")
            }
            Window::GeneralGaussian { power, sigma } if !power.is_finite() || !positive(*sigma) => {
                Some("the general Gaussian power must be finite and its width positive")
            }
            Window::GeneralHamming { alpha } if !alpha.is_finite() => {
                Some("the general Hamming constant must be finite")
            }
            Window::Chebyshev { attenuation_db } if !attenuation_db.is_finite() => {
                Some("the Chebyshev attenuation must be finite")
            }
            Window::Taylor {
                sidelobes,
                sidelobe_db,
                ..
            } if *sidelobes == 0 || !sidelobe_db.is_finite() => {
                Some("a Taylor window needs at least one sidelobe and a finite level")
            }
            Window::KaiserBesselDerived { beta } => {
                if !beta.is_finite() || *beta < 0.0 {
                    Some("the Kaiser shape parameter must be finite and >= 0")
                } else if sampling == Sampling::Periodic || length % 2 == 1 {
                    Some("a Kaiser-Bessel derived window exists only symmetric and of even length")
                } else {
                    None
                }
            }
            Window::Dpss { time_bandwidth, .. }
                if length > 1
                    && (!positive(*time_bandwidth) || *time_bandwidth >= length as f64 / 2.0) =>
            {
                Some("the DPSS time-half-bandwidth must be positive and below half the length")
            }
            _ => None,
        };
        refused.map_or(Ok(()), |message| Err(invalid(message)))
    }

    /// The symmetric form of length `m`, two or more. `None` for the shapes
    /// that `values` evaluates itself. The order of operations matches SciPy.
    fn symmetric_shape(&self, m: usize) -> Result<Option<Vec<f64>>> {
        let values = match self {
            Window::Triangular => triangular(m),
            Window::Parzen => parzen(m),
            Window::Bohman => bohman(m),
            Window::BartlettHann => bartlett_hann(m),
            Window::Cosine => cosine(m),
            Window::Exponential { tau, center } => exponential(m, *tau, *center),
            Window::Gaussian { standard_deviation } => gaussian(m, *standard_deviation),
            Window::GeneralGaussian { power, sigma } => general_gaussian(m, *power, *sigma),
            Window::GeneralCosine { terms } => general_cosine(m, terms),
            Window::Lanczos => lanczos(m),
            Window::Chebyshev { attenuation_db } => chebyshev(m, attenuation_db.abs())?,
            Window::Taylor {
                sidelobes,
                sidelobe_db,
                normalize,
            } => taylor(m, *sidelobes, *sidelobe_db, *normalize),
            Window::KaiserBesselDerived { beta } => kaiser_bessel_derived(m, *beta)?,
            Window::Dpss {
                time_bandwidth,
                norm,
            } => slepian(m, *time_bandwidth, *norm)?,
            _ => return Ok(None),
        };
        Ok(Some(values))
    }

    /// Returns the Kaiser window that reaches `attenuation_db` of stopband
    /// suppression, by Kaiser's empirical rule.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `attenuation_db` is not positive and finite.
    pub fn kaiser_for(attenuation_db: f64) -> Result<Self> {
        kaiser_beta(attenuation_db).map(|beta| Window::Kaiser { beta })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cosine_sums::cosine_terms;

    const ALL: [Window; 11] = [
        Window::Rectangular,
        Window::Bartlett,
        Window::Hann,
        Window::HannWithoutZeroEnds,
        Window::Hamming,
        Window::Blackman,
        Window::BlackmanHarris,
        Window::Nuttall,
        Window::FlatTop,
        Window::Kaiser { beta: 8.6 },
        Window::Tukey { alpha: 0.5 },
    ];

    #[test]
    fn the_tapered_windows_start_and_end_where_their_definitions_say() {
        let length = 33;
        let at = |window: Window| window.values(length, Sampling::Symmetric).unwrap();
        // Hann and Bartlett reach exactly zero at both ends.
        for window in [Window::Hann, Window::Bartlett] {
            let values = at(window);
            assert!(values[0].abs() < 1e-12, "{window:?} start");
            assert!(values[length - 1].abs() < 1e-12, "{window:?} end");
        }
        // The Hamming window ends at 0.08. The nonzero ends cancel its first
        // sidelobe.
        let hamming = at(Window::Hamming);
        assert!(
            (hamming[0] - 0.08).abs() < 1e-12,
            "Hamming start {}",
            hamming[0]
        );
        // Every window peaks at one in the middle of an odd length, to 1e-8.
        // The published flat-top coefficients sum to 1.000000003, checked below.
        for window in ALL {
            let values = at(window);
            let peak = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert!((peak - 1.0).abs() < 1e-8, "{window:?} peaks at {peak}");
            assert!(
                (values[length / 2] - 1.0).abs() < 1e-8,
                "{window:?} center is {}",
                values[length / 2]
            );
        }
        // MATLAB's `hanning(3)` is [0.5, 1, 0.5] in either sampling.
        for sampling in [Sampling::Symmetric, Sampling::Periodic] {
            let hanning = Window::HannWithoutZeroEnds.values(3, sampling).unwrap();
            assert!(
                hanning
                    .iter()
                    .zip([0.5, 1.0, 0.5])
                    .all(|(value, expected)| (value - expected).abs() < 1e-15),
                "{hanning:?}"
            );
        }
        let flat_top: f64 = cosine_terms(&Window::FlatTop).unwrap().iter().sum();
        assert_eq!(
            flat_top, 1.000_000_003,
            "the flat-top coefficients are a published fit and must not be renormalized"
        );
    }

    #[test]
    fn the_cosine_sum_coefficients_add_to_the_endpoint_and_the_peak() {
        // Two independent checks on the coefficient table: at the ends the
        // alternating sum is the endpoint value, and at the center of an odd
        // window the terms sum to one.
        for window in [
            Window::Hann,
            Window::Hamming,
            Window::Blackman,
            Window::BlackmanHarris,
            Window::Nuttall,
            Window::FlatTop,
        ] {
            let terms = cosine_terms(&window).unwrap();
            let endpoint = terms[0] - terms[1] + terms[2] - terms[3] + terms[4];
            let center = terms[0] + terms[1] + terms[2] + terms[3] + terms[4];
            let values = window.values(65, Sampling::Symmetric).unwrap();
            assert!(
                (values[0] - endpoint).abs() < 1e-12,
                "{window:?} endpoint {} vs {endpoint}",
                values[0]
            );
            assert!(
                (values[32] - center).abs() < 1e-9,
                "{window:?} center {} vs {center}",
                values[32]
            );
        }
    }
}
