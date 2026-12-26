// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Finite impulse response (FIR) design from passband edges, with the transition and tap-count
//! rules of MNE's `create_filter`. [`BandRequest`] takes the edges, [`BandRecipe`] reports the
//! half-amplitude cutoffs, and [`fir_filter_length`] turns a [`FilterLength`] into a tap count.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::primitives::apply::fir::phase::PhaseMode;
use crate::primitives::design::fir::frequency_sampling::FrequencySamplingDesign;
use crate::primitives::design::fir::multiband::MultibandWindowedSinc;
use crate::primitives::design::fir::window::{DEFAULT_FIR_TAP_LIMIT, FirBand};
use dsplib_core::invalid;
use dsplib_tapers::Window;

/// Returns MNE's length factor, the filter length in seconds times the transition width in hertz.
///
/// Only Hann, Hamming and Blackman have one. For [`Window::Kaiser`],
/// [`kaiser_length`](crate::kaiser_length) sizes the filter from an attenuation.
#[must_use]
pub fn length_factor(window: &Window) -> Option<f64> {
    match window {
        Window::Hann => Some(3.1),
        Window::Hamming => Some(3.3),
        Window::Blackman => Some(5.0),
        _ => None,
    }
}

/// The length of a filter. Corresponds to MNE's `filter_length` argument.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FilterLength {
    /// The taper's [`length_factor`] over the narrowest transition, in seconds.
    Auto {
        /// The taper. Only Hann, Hamming and Blackman have a factor.
        window: Window,
        /// The narrowest transition width in hertz.
        narrowest_transition_hz: f64,
    },
    /// A duration in seconds, rounded up to whole samples.
    Seconds(f64),
    /// Specifies the tap count before any adjustment to make it odd.
    Taps(usize),
}

/// The intended use determines whether to double the length or round it up to an odd count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LengthTarget {
    /// A processing window, such as that of a spectrum fit. Seconds are rounded up to
    /// at least one sample, and the length may be even.
    Window,
    /// A windowed-sinc design applied with this phase.
    WindowedSinc(PhaseMode),
    /// A frequency-sampling design applied with this phase. The automatic length
    /// doubles.
    FrequencySampling(PhaseMode),
}

/// How a band becomes taps. The variants match MNE's `fir_design` values `"firwin"` and
/// `"firwin2"`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FirDesignMethod {
    /// A windowed sinc per edge.
    #[default]
    WindowedSinc,
    /// A windowed frequency-sampled gain curve. The automatic length doubles.
    FrequencySampling,
}

/// Computes the length in samples of a filter or a processing window.
///
/// # Rounding
///
/// Seconds become `max(ceil(seconds * rate), 1)` samples, made odd for a windowed-sinc design.
/// For [`PhaseMode::ZeroDouble`] they then rise to a power of two. A windowed-sinc design and
/// [`PhaseMode::Zero`] raise an even result by one.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the sampling
/// rate is not positive and finite, when a duration or transition is not
/// positive and finite, when the automatic length is requested for a processing
/// window or a taper with no factor, or when the result is zero taps or too
/// large to count.
///
/// # Examples
///
/// ```
/// use dsplib_filter::{FilterLength, LengthTarget, PhaseMode, Window, fir_filter_length};
///
/// // 3.3 / 0.5 Hz = 6.6 s at 1000 Hz, made odd.
/// let length = FilterLength::Auto { window: Window::Hamming, narrowest_transition_hz: 0.5 };
/// let taps = fir_filter_length(length, 1000.0, LengthTarget::WindowedSinc(PhaseMode::Zero))?;
/// assert_eq!(taps, 6601);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn fir_filter_length(
    length: FilterLength,
    sample_rate_hz: f64,
    target: LengthTarget,
) -> Result<usize> {
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    let (windowed_sinc, phase, doubling) = match target {
        LengthTarget::Window => (false, None, 1.0),
        LengthTarget::WindowedSinc(phase) => (true, Some(phase), 1.0),
        LengthTarget::FrequencySampling(phase) => (false, Some(phase), 2.0),
    };
    let make_odd = |count: usize| count | 1;
    let to_samples = |seconds: f64| -> Result<usize> {
        if !(seconds.is_finite() && seconds > 0.0) {
            return Err(invalid(format!(
                "a filter length must be a positive duration, not {seconds} s"
            )));
        }
        let samples = (seconds * sample_rate_hz).ceil();
        if samples >= usize::MAX as f64 {
            return Err(invalid(format!("{seconds} s is too many samples to count")));
        }
        let samples = (samples as usize).max(1);
        Ok(if windowed_sinc {
            make_odd(samples)
        } else {
            samples
        })
    };
    let (mut taps, next_power_of_two) = match length {
        FilterLength::Auto {
            window,
            narrowest_transition_hz,
        } => {
            if target == LengthTarget::Window {
                return Err(invalid(
                    "the automatic length is for filters, and a processing window needs seconds",
                ));
            }
            let factor = length_factor(&window).ok_or_else(|| {
                invalid(format!(
                    "there is no length rule for {window:?}. Only Hann, Hamming and \
                     Blackman have one. State a tap count, or use kaiser_length for a \
                     Kaiser taper"
                ))
            })?;
            if !(narrowest_transition_hz.is_finite() && narrowest_transition_hz > 0.0) {
                return Err(invalid(format!(
                    "a transition width must be positive and finite, not {narrowest_transition_hz}"
                )));
            }
            (
                to_samples(factor * doubling / narrowest_transition_hz)?,
                false,
            )
        }
        FilterLength::Seconds(seconds) => {
            (to_samples(seconds)?, phase == Some(PhaseMode::ZeroDouble))
        }
        FilterLength::Taps(count) => (count, false),
    };
    if windowed_sinc || phase == Some(PhaseMode::Zero) {
        taps = make_odd(taps);
    }
    if taps == 0 {
        return Err(invalid("a filter needs at least one tap"));
    }
    if next_power_of_two {
        taps = taps
            .checked_next_power_of_two()
            .ok_or_else(|| invalid("that length is too large to count"))?;
        if windowed_sinc {
            taps = make_odd(taps);
        }
    }
    Ok(taps)
}

/// A passband, with optional transition widths, taper and tap count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BandRequest {
    /// Lower passband edge in hertz (the high-pass side). `None` means the
    /// passband reaches DC.
    pub low_hz: Option<f64>,
    /// Upper passband edge in hertz (the low-pass side). `None` means the
    /// passband reaches Nyquist.
    pub high_hz: Option<f64>,
    /// When both edges are given, whether the band between them is kept or
    /// removed. A band-stop's edges are still passband edges: the stopband is
    /// what lies between them.
    pub stop_band: bool,
    /// Transition width at the lower edge. `None` takes a quarter of the edge, at least
    /// 2 Hz and at most the edge itself.
    pub low_transition_hz: Option<f64>,
    /// Transition width at the upper edge. `None` takes a quarter of the edge, at least
    /// 2 Hz and at most the room to Nyquist.
    pub high_transition_hz: Option<f64>,
    /// The taper. Hann, Hamming and Blackman can have their tap count derived.
    /// Any other taper needs `taps` or `length_seconds`.
    pub window: Window,
    /// Number of taps. `None` takes the length from `length_seconds`, or from the taper
    /// and the narrowest transition. An even count is raised by one for a windowed-sinc
    /// design and for [`PhaseMode::Zero`].
    pub taps: Option<usize>,
    /// The length as a duration in seconds, rounded up to whole samples, then made odd
    /// for a windowed-sinc design. Set at most one of this and `taps`.
    #[serde(default)]
    pub length_seconds: Option<f64>,
    /// More bands to remove, only with `stop_band`. The length follows the narrowest
    /// transition of every band.
    #[serde(default)]
    pub more_stop_bands: Vec<StopBand>,
    /// The largest tap count this request resolves to. A stored request
    /// without it takes [`DEFAULT_FIR_TAP_LIMIT`].
    #[serde(default = "crate::primitives::design::fir::window::default_fir_tap_limit")]
    pub max_taps: usize,
}

/// One more band for a band-stop [`BandRequest`] to remove.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StopBand {
    /// Lower passband edge in hertz. The stopband starts above it.
    pub low_hz: f64,
    /// Upper passband edge in hertz. The stopband ends below it.
    pub high_hz: f64,
    /// Transition width at the lower edge. `None` takes a quarter of the edge, at least
    /// 2 Hz and at most the edge itself.
    #[serde(default)]
    pub low_transition_hz: Option<f64>,
    /// Transition width at the upper edge. `None` takes a quarter of the edge, at least
    /// 2 Hz and at most the room to Nyquist.
    #[serde(default)]
    pub high_transition_hz: Option<f64>,
}

/// A [`StopBand`] with its transitions and stop edges resolved.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedStopBand {
    /// Lower passband edge in hertz.
    pub low_hz: f64,
    /// Upper passband edge in hertz.
    pub high_hz: f64,
    /// Transition width used at the lower edge.
    pub low_transition_hz: f64,
    /// Transition width used at the upper edge.
    pub high_transition_hz: f64,
    /// Where the lower transition ends: the lower stop edge.
    pub low_stop_hz: f64,
    /// Where the upper transition ends: the upper stop edge.
    pub high_stop_hz: f64,
}

impl StopBand {
    /// Checks the band against Nyquist and resolves its transition widths.
    fn resolve(&self, nyquist: f64) -> Result<ResolvedStopBand> {
        let (low, high) = (self.low_hz, self.high_hz);
        for edge in [low, high] {
            if !(edge.is_finite() && edge > 0.0 && edge < nyquist) {
                return Err(invalid(format!(
                    "a passband edge must lie strictly between zero and the Nyquist frequency \
                     ({nyquist} Hz), not {edge}"
                )));
            }
        }
        if low >= high {
            return Err(invalid(format!(
                "the lower edge {low} Hz of a stop band is not below its upper edge {high} Hz"
            )));
        }
        let low_transition = self
            .low_transition_hz
            .unwrap_or_else(|| (0.25 * low).max(2.0).min(low));
        let high_transition = self
            .high_transition_hz
            .unwrap_or_else(|| (0.25 * high).max(2.0).min(nyquist - high));
        for width in [low_transition, high_transition] {
            if !(width.is_finite() && width > 0.0) {
                return Err(invalid(format!(
                    "a transition width must be positive and finite, not {width}"
                )));
            }
        }
        let (low_stop, high_stop) = (low + low_transition, high - high_transition);
        for edge in [low_stop, high_stop] {
            if edge < 0.0 || edge > nyquist {
                return Err(invalid(format!(
                    "the transition reaches {edge} Hz, outside zero to {nyquist} Hz. \
                     Narrow it or move the passband edge"
                )));
            }
        }
        Ok(ResolvedStopBand {
            low_hz: low,
            high_hz: high,
            low_transition_hz: low_transition,
            high_transition_hz: high_transition,
            low_stop_hz: low_stop,
            high_stop_hz: high_stop,
        })
    }
}

impl BandRequest {
    /// Requests a band-pass between two passband edges, with a Hamming taper and every
    /// other field at its default. `max_taps` is [`DEFAULT_FIR_TAP_LIMIT`].
    #[must_use]
    pub fn bandpass(low_hz: f64, high_hz: f64) -> Self {
        Self {
            low_hz: Some(low_hz),
            high_hz: Some(high_hz),
            stop_band: false,
            low_transition_hz: None,
            high_transition_hz: None,
            window: Window::Hamming,
            taps: None,
            length_seconds: None,
            more_stop_bands: Vec::new(),
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        }
    }

    /// Requests a high-pass that keeps everything from `low_hz` upward.
    #[must_use]
    pub fn highpass(low_hz: f64) -> Self {
        Self {
            high_hz: None,
            ..Self::bandpass(low_hz, low_hz)
        }
    }

    /// Requests a low-pass that keeps everything up to `high_hz`.
    #[must_use]
    pub fn lowpass(high_hz: f64) -> Self {
        Self {
            low_hz: None,
            ..Self::bandpass(high_hz, high_hz)
        }
    }

    /// Requests a band-stop that removes the band between the two passband edges.
    #[must_use]
    pub fn bandstop(low_hz: f64, high_hz: f64) -> Self {
        Self {
            stop_band: true,
            ..Self::bandpass(low_hz, high_hz)
        }
    }

    /// Resolves every default at `sample_rate_hz` and reports the filter that results.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the
    /// sampling rate is not positive and finite, when an edge is not finite or
    /// not strictly between zero and Nyquist, when neither edge is given, when a
    /// band-stop lacks an edge, when the lower edge is not below the upper one,
    /// when a transition width is not positive and finite, when a transition
    /// reaches below zero or above Nyquist, when a band-stop's stop edge passes
    /// another band's edge, or when `more_stop_bands` is set without `stop_band` or
    /// holds a band that fails these checks. It also returns that error when both
    /// `taps` and `length_seconds` are set, when `length_seconds` is not a positive
    /// duration, when neither is set and the taper is not Hann, Hamming or Blackman,
    /// when the length rule gives no positive finite length, or when the tap count is
    /// above `max_taps`.
    pub fn resolve(&self, sample_rate_hz: f64) -> Result<BandRecipe> {
        self.resolve_for(sample_rate_hz, PhaseMode::Zero)
    }

    /// Resolves every default as [`Self::resolve`] does, with the length rules of a
    /// filter applied with `phase`.
    ///
    /// A duration in seconds for [`PhaseMode::ZeroDouble`] rises to a power of two.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::resolve`].
    pub fn resolve_for(&self, sample_rate_hz: f64, phase: PhaseMode) -> Result<BandRecipe> {
        let nyquist = sample_rate_hz / 2.0;
        if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
            return Err(invalid("sampling rate must be a positive frequency"));
        }
        for edge in [self.low_hz, self.high_hz].into_iter().flatten() {
            if !(edge.is_finite() && edge > 0.0 && edge < nyquist) {
                return Err(invalid(format!(
                    "a passband edge must lie strictly between zero and the Nyquist frequency \
                     ({nyquist} Hz), not {edge}"
                )));
            }
        }
        if self.low_hz.is_none() && self.high_hz.is_none() {
            return Err(invalid("a band needs at least one edge"));
        }
        if self.stop_band && (self.low_hz.is_none() || self.high_hz.is_none()) {
            return Err(invalid("a band-stop needs both edges"));
        }
        if let (Some(low), Some(high)) = (self.low_hz, self.high_hz)
            && low >= high
        {
            return Err(invalid(format!(
                "the lower edge {low} Hz must be below the upper edge {high} Hz. For a \
                 band-stop, set stop_band to true"
            )));
        }
        if !self.stop_band && !self.more_stop_bands.is_empty() {
            return Err(invalid("more stop bands need stop_band"));
        }

        // A transition is a quarter of the edge, at least 2 Hz. It is at most the edge
        // on the low side and the room to Nyquist on the high side. A band-stop uses
        // the same rule.
        let low_transition = match (self.low_transition_hz, self.low_hz) {
            (Some(width), _) => Some(width),
            (None, Some(edge)) => Some((0.25 * edge).max(2.0).min(edge)),
            (None, None) => None,
        };
        let high_transition = match (self.high_transition_hz, self.high_hz) {
            (Some(width), _) => Some(width),
            (None, Some(edge)) => Some((0.25 * edge).max(2.0).min(nyquist - edge)),
            (None, None) => None,
        };
        for width in [low_transition, high_transition].into_iter().flatten() {
            if !(width.is_finite() && width > 0.0) {
                return Err(invalid(format!(
                    "a transition width must be positive and finite, not {width}"
                )));
            }
        }

        // Where the transitions reach, and where the six-decibel point lands.
        // A transition always runs from the passband edge into the stopband, so
        // a band-stop's transitions point inward and a band-pass's outward.
        let inward = if self.stop_band { 1.0 } else { -1.0 };
        let low_stop = match (self.low_hz, low_transition) {
            (Some(edge), Some(width)) => Some(edge + inward * width),
            _ => None,
        };
        let high_stop = match (self.high_hz, high_transition) {
            (Some(edge), Some(width)) => Some(edge - inward * width),
            _ => None,
        };
        let low_cutoff = match (self.low_hz, low_transition) {
            (Some(edge), Some(width)) => Some(edge + inward * width / 2.0),
            _ => None,
        };
        let high_cutoff = match (self.high_hz, high_transition) {
            (Some(edge), Some(width)) => Some(edge - inward * width / 2.0),
            _ => None,
        };
        for edge in [low_stop, high_stop].into_iter().flatten() {
            if edge < 0.0 || edge > nyquist {
                return Err(invalid(format!(
                    "the transition reaches {edge} Hz, outside zero to {nyquist} Hz. \
                     Narrow it or move the passband edge"
                )));
            }
        }
        let more_stop_bands = self
            .more_stop_bands
            .iter()
            .map(|band| band.resolve(nyquist))
            .collect::<Result<Vec<_>>>()?;
        let narrowest = [low_transition, high_transition]
            .into_iter()
            .flatten()
            .chain(
                more_stop_bands
                    .iter()
                    .flat_map(|band| [band.low_transition_hz, band.high_transition_hz]),
            )
            .fold(f64::INFINITY, f64::min);
        let taps =
            self.resolve_taps(sample_rate_hz, narrowest, LengthTarget::WindowedSinc(phase))?;

        let band = match (low_cutoff, high_cutoff) {
            (Some(low), Some(high)) if self.stop_band => FirBand::Bandstop {
                low_hz: low,
                high_hz: high,
            },
            (Some(low), Some(high)) => FirBand::Bandpass {
                low_hz: low,
                high_hz: high,
            },
            (Some(low), None) => FirBand::Highpass { cutoff_hz: low },
            (None, Some(high)) => FirBand::Lowpass { cutoff_hz: high },
            (None, None) => unreachable!("`resolve_for` rejects a band without edges"),
        };

        let mut recipe = BandRecipe {
            design: MultibandWindowedSinc {
                taps,
                frequencies_hz: Vec::new(),
                gains: Vec::new(),
                window: self.window,
                sample_rate_hz,
                max_taps: self.max_taps,
            },
            band,
            low_transition_hz: low_transition,
            high_transition_hz: high_transition,
            low_stop_hz: low_stop,
            high_stop_hz: high_stop,
            more_stop_bands,
        };
        (recipe.design.frequencies_hz, recipe.design.gains) = self.gain_curve(nyquist, &recipe);
        // A stop edge past another band's edge makes the sorted gain curve jump by more
        // than one.
        if self.stop_band
            && recipe
                .design
                .gains
                .windows(3)
                .any(|gain| (gain[2] - 2.0 * gain[1] + gain[0]).abs() > 1.0)
        {
            return Err(invalid(
                "a stop edge passes another band's edge. Narrow the transitions, widen \
                 the bands or move them apart",
            ));
        }
        Ok(recipe)
    }

    /// Resolves the band at `sample_rate_hz` as a gain curve for
    /// [`FrequencySamplingDesign`], with the length rules of
    /// [`LengthTarget::FrequencySampling`] for `phase`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`BandRequest::resolve`]. Also returns
    /// [`DspError::Invalid`](crate::DspError::Invalid) when the doubled
    /// tap count is above `max_taps`.
    pub fn frequency_sampling_design(
        &self,
        sample_rate_hz: f64,
        phase: PhaseMode,
    ) -> Result<FrequencySamplingDesign> {
        let recipe = self.resolve(sample_rate_hz)?;
        let narrowest = [recipe.low_transition_hz, recipe.high_transition_hz]
            .into_iter()
            .flatten()
            .chain(
                recipe
                    .more_stop_bands
                    .iter()
                    .flat_map(|band| [band.low_transition_hz, band.high_transition_hz]),
            )
            .fold(f64::INFINITY, f64::min);
        let mut taps = self.resolve_taps(
            sample_rate_hz,
            narrowest,
            LengthTarget::FrequencySampling(phase),
        )?;
        if phase == PhaseMode::ZeroDouble
            && taps.is_multiple_of(2)
            && recipe.design.gains.last() == Some(&1.0)
        {
            taps = checked_taps(taps + 1, self.max_taps)?;
        }
        Ok(FrequencySamplingDesign {
            taps,
            frequencies_hz: recipe.design.frequencies_hz,
            gains: recipe.design.gains,
            window: self.window,
            sample_rate_hz,
            antisymmetric: false,
            grid_size: None,
            max_taps: self.max_taps,
        })
    }

    /// Computes the taps at `sample_rate_hz` for `design` with `phase`, before any minimum-phase
    /// conversion. Matches MNE's `create_filter`.
    ///
    /// For [`PhaseMode::MinimumHalf`] there are `2N - 1` taps, where `N` is the resolved length.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::resolve_for`], [`Self::frequency_sampling_design`],
    /// [`MultibandWindowedSinc::coefficients`] and [`FrequencySamplingDesign::coefficients`],
    /// which rejects an even tap count with gain at Nyquist.
    pub fn design_taps(
        &self,
        sample_rate_hz: f64,
        design: FirDesignMethod,
        phase: PhaseMode,
    ) -> Result<Vec<f64>> {
        match design {
            FirDesignMethod::WindowedSinc => self
                .resolve_for(sample_rate_hz, phase)?
                .coefficients_for(phase),
            FirDesignMethod::FrequencySampling => {
                let mut curve = self.frequency_sampling_design(sample_rate_hz, phase)?;
                if phase == PhaseMode::MinimumHalf {
                    curve.taps = minimum_half_taps(curve.taps, self.max_taps)?;
                }
                curve.coefficients()
            }
        }
    }

    /// The gain curve up to `nyquist`: one across the passband, zero across the
    /// stopband, and a straight line across each transition.
    fn gain_curve(&self, nyquist: f64, recipe: &BandRecipe) -> (Vec<f64>, Vec<f64>) {
        let mut points: Vec<(f64, f64)> = match (
            self.low_hz.zip(recipe.low_stop_hz),
            self.high_hz.zip(recipe.high_stop_hz),
        ) {
            (Some((pass, stop)), Some((high_pass, high_stop))) if self.stop_band => {
                let mut points = vec![(pass, 1.0), (stop, 0.0), (high_stop, 0.0), (high_pass, 1.0)];
                for band in &recipe.more_stop_bands {
                    points.extend([
                        (band.low_hz, 1.0),
                        (band.low_stop_hz, 0.0),
                        (band.high_stop_hz, 0.0),
                        (band.high_hz, 1.0),
                    ]);
                }
                points.sort_by(|a, b| a.0.total_cmp(&b.0));
                points
            }
            (Some((pass, stop)), Some((high_pass, high_stop))) => {
                vec![(stop, 0.0), (pass, 1.0), (high_pass, 1.0), (high_stop, 0.0)]
            }
            (Some((pass, stop)), None) => vec![(stop, 0.0), (pass, 1.0), (nyquist, 1.0)],
            (None, Some((pass, stop))) => vec![(0.0, 1.0), (pass, 1.0), (stop, 0.0)],
            (None, None) => unreachable!("`resolve_for` rejects a band without edges"),
        };
        // A band-stop curve always opens at 0 Hz and closes at Nyquist with gain one, so
        // crossed stop edges show as a jump of two.
        if self.stop_band {
            points.insert(0, (0.0, 1.0));
            points.push((nyquist, 1.0));
            return points.into_iter().unzip();
        }
        if points[0].0 != 0.0 {
            points.insert(0, (0.0, points[0].1));
        }
        let last = points[points.len() - 1];
        if last.0 != nyquist {
            points.push((nyquist, last.1));
        }
        points.into_iter().unzip()
    }

    /// Tap count at `sample_rate_hz`, from the request or from the taper's own
    /// factor, by [`fir_filter_length`] for `target`.
    fn resolve_taps(
        &self,
        sample_rate_hz: f64,
        narrowest_transition: f64,
        target: LengthTarget,
    ) -> Result<usize> {
        let length = match (self.taps, self.length_seconds) {
            (Some(_), Some(_)) => {
                return Err(invalid(
                    "state the filter length as taps or as seconds, not both",
                ));
            }
            (Some(count), None) => FilterLength::Taps(count),
            (None, Some(seconds)) => FilterLength::Seconds(seconds),
            (None, None) => FilterLength::Auto {
                window: self.window,
                narrowest_transition_hz: narrowest_transition,
            },
        };
        checked_taps(
            fir_filter_length(length, sample_rate_hz, target)?,
            self.max_taps,
        )
    }
}

fn minimum_half_taps(taps: usize, max_taps: usize) -> Result<usize> {
    let design = taps
        .checked_mul(2)
        .and_then(|count| count.checked_sub(1))
        .ok_or_else(|| invalid("the minimum-half design length is zero or overflows"))?;
    checked_taps(design, max_taps)
}

/// Returns `taps` or an error if the count exceeds `max_taps`.
fn checked_taps(taps: usize, max_taps: usize) -> Result<usize> {
    if taps > max_taps {
        return Err(invalid(format!(
            "that filter needs {taps} taps, more than the max_taps of {max_taps}"
        )));
    }
    Ok(taps)
}

/// A resolved band: the filter, and every number that went into it.
#[derive(Debug, Clone, PartialEq)]
pub struct BandRecipe {
    /// The filter to build. It holds every setting the design needs.
    pub design: MultibandWindowedSinc,
    /// The band with its -6 dB cutoffs, the middle of each transition.
    pub band: FirBand,
    /// Transition width used at the lower edge, if there is one.
    pub low_transition_hz: Option<f64>,
    /// Transition width used at the upper edge, if there is one.
    pub high_transition_hz: Option<f64>,
    /// Where the lower transition ends: the stopband edge.
    pub low_stop_hz: Option<f64>,
    /// Where the upper transition ends: the stopband edge.
    pub high_stop_hz: Option<f64>,
    /// The request's further stop bands, resolved.
    pub more_stop_bands: Vec<ResolvedStopBand>,
}

impl BandRecipe {
    /// Computes the filter's coefficients.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`MultibandWindowedSinc::coefficients`].
    pub fn coefficients(&self) -> Result<Vec<f64>> {
        self.design.coefficients()
    }

    /// Computes the coefficients to apply with `phase`: `2N - 1` taps for
    /// [`PhaseMode::MinimumHalf`], else `N`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`MultibandWindowedSinc::coefficients`], and
    /// [`DspError::Invalid`](crate::DspError::Invalid) when the doubled design
    /// is above the design's `max_taps`.
    pub fn coefficients_for(&self, phase: PhaseMode) -> Result<Vec<f64>> {
        if phase != PhaseMode::MinimumHalf {
            return self.coefficients();
        }
        let taps = minimum_half_taps(self.design.taps, self.design.max_taps)?;
        MultibandWindowedSinc {
            taps,
            ..self.design.clone()
        }
        .coefficients()
    }

    /// Measures the stop-band attenuation of `applied`, the taps applied with `phase`.
    ///
    /// It comes from the largest amplitude at the design's frequency points whose gain
    /// is not one.
    pub fn stop_attenuation(&self, applied: &[f64], phase: PhaseMode) -> StopAttenuation {
        let nyquist = self.design.sample_rate_hz / 2.0;
        let (mut peak, mut frequency_hz) = (f64::NEG_INFINITY, 0.0);
        for (&frequency, &gain) in self.design.frequencies_hz.iter().zip(&self.design.gains) {
            let amplitude = if gain == 1.0 {
                0.0
            } else {
                let angle = std::f64::consts::PI * frequency / nyquist;
                let (re, im) = applied
                    .iter()
                    .enumerate()
                    .fold((0.0, 0.0), |(re, im), (n, tap)| {
                        let (sine, cosine) = (angle * n as f64).sin_cos();
                        (re + tap * cosine, im - tap * sine)
                    });
                re.hypot(im)
            };
            // The first of equal largest values.
            if amplitude > peak {
                (peak, frequency_hz) = (amplitude, frequency);
            }
        }
        let mut db = -20.0 * peak.max(1e-20).log10();
        if phase == PhaseMode::ZeroDouble {
            db += 6.0;
        }
        let minimum_db = if phase == PhaseMode::MinimumHalf {
            12.0
        } else {
            20.0
        };
        StopAttenuation {
            db,
            frequency_hz,
            minimum_db,
        }
    }
}

/// The stop-band attenuation of a designed filter, by the check that MNE makes after a
/// design.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StopAttenuation {
    /// The weakest attenuation over the stop band, in decibels, with 6 dB added for a
    /// forward-backward filter.
    pub db: f64,
    /// The design frequency where it is weakest, in hertz.
    pub frequency_hz: f64,
    /// The least attenuation to accept, in decibels: 12 for [`PhaseMode::MinimumHalf`],
    /// else 20. A longer filter raises the attenuation.
    pub minimum_db: f64,
}

impl StopAttenuation {
    /// Returns whether the measured attenuation falls below the required minimum.
    pub fn below_minimum(&self) -> bool {
        self.db < self.minimum_db
    }
}
