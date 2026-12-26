// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The filter request: the filter type with its band edges, the method, and
//! the settings that run the filter.

use serde::{Deserialize, Serialize};

use super::methods::{
    BesselMethod, ButterworthMethod, Chebyshev1Method, Chebyshev2Method, CoefficientsMethod,
    EllipticMethod, EquirippleMethod, FrequencySamplingMethod, LeastSquaresMethod,
    WindowBasedMethod,
};
use crate::primitives::apply::iir::plan::InitialConditions;
use dsplib_tapers::Window;

/// The settings of the `filter` step. The `type` key states the filter type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum Filter {
    /// Keeps the frequencies below the edge.
    Lowpass(EdgeFilter),
    /// Keeps the frequencies above the edge.
    Highpass(EdgeFilter),
    /// Keeps the frequencies between the two edges.
    Bandpass(BandFilter),
    /// Removes the frequencies between the two edges.
    Bandstop(BandFilter),
    /// Follows a gain curve.
    Multiband(MultibandFilter),
}

/// The names of the filter types, as the catalog lists them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum FilterType {
    /// [`Filter::Lowpass`].
    Lowpass,
    /// [`Filter::Highpass`].
    Highpass,
    /// [`Filter::Bandpass`].
    Bandpass,
    /// [`Filter::Bandstop`].
    Bandstop,
    /// [`Filter::Multiband`].
    Multiband,
}

impl FilterType {
    /// Every filter type, in catalog order.
    pub const ALL: [FilterType; 5] = [
        FilterType::Lowpass,
        FilterType::Highpass,
        FilterType::Bandpass,
        FilterType::Bandstop,
        FilterType::Multiband,
    ];

    /// What the filter type keeps or removes.
    #[must_use]
    pub const fn summary(self) -> &'static str {
        match self {
            FilterType::Lowpass => "Keeps the frequencies below an edge.",
            FilterType::Highpass => "Keeps the frequencies above an edge.",
            FilterType::Bandpass => "Keeps the frequencies between two edges.",
            FilterType::Bandstop => "Removes the frequencies between two edges.",
            FilterType::Multiband => "Follows a gain curve given at a list of frequencies.",
        }
    }

    /// The whole default setup of the filter type, method included.
    ///
    /// The defaults match MNE's `filter_data`. A multiband filter takes the
    /// frequency sampling method, MNE's `fir_design="firwin2"`.
    #[must_use]
    pub fn defaults(self) -> FilterDefaults {
        let method = match self {
            FilterType::Lowpass
            | FilterType::Highpass
            | FilterType::Bandpass
            | FilterType::Bandstop => FilterMethod::WindowBased(WindowBasedMethod {
                window: Window::Hamming,
                filter_length: FilterLength::Auto,
            }),
            FilterType::Multiband => FilterMethod::FrequencySampling(FrequencySamplingMethod {
                window: Window::Hamming,
                filter_length: FilterLength::Auto,
                antisymmetric: false,
                grid_points: None,
            }),
        };
        FilterDefaults {
            method,
            phase: Phase::Zero,
            padding: Padding::ReflectLimited,
        }
    }

    /// Returns the JSON Schema for the fields that accompany `type` in the request.
    #[cfg(feature = "schemars")]
    pub(super) fn request_schema(
        self,
    ) -> fn(&mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
        use schemars::JsonSchema;
        match self {
            FilterType::Lowpass | FilterType::Highpass => EdgeFilter::json_schema,
            FilterType::Bandpass | FilterType::Bandstop => BandFilter::json_schema,
            FilterType::Multiband => MultibandFilter::json_schema,
        }
    }
}

/// The settings a filter type takes when a request leaves them out.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct FilterDefaults {
    /// How the coefficients are computed.
    pub method: FilterMethod,
    /// Where the output sits in time relative to the input.
    pub phase: Phase,
    /// How the signal is extended past each end.
    pub padding: Padding,
}

/// A low-pass or high-pass filter: one edge.
///
/// State `passbandEdge`, optionally with `stopbandEdge`, or
/// `halfPowerFrequency`. A window design takes `transitionBandwidth`.
///
/// # Equivalent names
///
/// `passbandEdge`, `stopbandEdge`, `passbandRipple` and `stopbandAttenuation` are the
/// `wp`, `ws`, `gpass` and `gstop` of SciPy's `iirdesign`. In MATLAB the edges are
/// `PassbandFrequency`, `StopbandFrequency` and `HalfPowerFrequency`.
/// `transitionBandwidth` is MNE's `l_trans_bandwidth` or `h_trans_bandwidth`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct EdgeFilter {
    /// The edge of the pass band, in hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passband_edge: Option<f64>,
    /// The edge of the stop band, in hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopband_edge: Option<f64>,
    /// The -3 dB frequency, in hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_power_frequency: Option<f64>,
    /// Sets the transition width in hertz for a window design. With `None`,
    /// [`BandRequest`](crate::BandRequest) derives it from the edge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_bandwidth: Option<f64>,
    /// The largest loss in the pass band, in decibels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passband_ripple: Option<f64>,
    /// The smallest loss in the stop band, in decibels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopband_attenuation: Option<f64>,
    /// Selects how to compute the coefficients. `None` uses the filter type's default method.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<FilterMethod>,
    /// Sets the timing of the output relative to the input. `None` uses the filter type's default
    /// phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<Phase>,
    /// Extends the signal past each end. `None` uses the filter type's default padding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding: Option<Padding>,
    /// The filter state at the start of each pass, for an infinite filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_conditions: Option<InitialConditions>,
}

/// A band-pass or band-stop filter: a lower and an upper edge.
///
/// Each pair is the lower edge, then the upper edge. The settings have the meaning of
/// those of [`EdgeFilter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct BandFilter {
    /// The edges of the pass band, in hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passband_edges: Option<[f64; 2]>,
    /// The edges of the stop band, in hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopband_edges: Option<[f64; 2]>,
    /// The -3 dB frequencies, in hertz.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub half_power_frequencies: Option<[f64; 2]>,
    /// Sets both transition widths in hertz for a window design. With `None`,
    /// [`BandRequest`](crate::BandRequest) derives them from the edges.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transition_bandwidths: Option<[f64; 2]>,
    /// The largest loss in the pass band, in decibels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passband_ripple: Option<f64>,
    /// The smallest loss in the stop band, in decibels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopband_attenuation: Option<f64>,
    /// Selects how to compute the coefficients. `None` uses the filter type's default method.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<FilterMethod>,
    /// Sets the timing of the output relative to the input. `None` uses the filter type's default
    /// phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<Phase>,
    /// Extends the signal past each end. `None` uses the filter type's default padding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding: Option<Padding>,
    /// The filter state at the start of each pass, for an infinite filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_conditions: Option<InitialConditions>,
}

/// A gain curve, as SciPy's `firwin2` and `remez` take it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct MultibandFilter {
    /// The frequencies of the curve, rising from zero to the Nyquist
    /// frequency.
    pub frequencies: Vec<f64>,
    /// The gain at each frequency.
    pub amplitudes: Vec<f64>,
    /// The largest loss in the pass band, in decibels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub passband_ripple: Option<f64>,
    /// The smallest loss in the stop band, in decibels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stopband_attenuation: Option<f64>,
    /// Selects how to compute the coefficients. `None` uses the filter type's default method.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<FilterMethod>,
    /// Sets the timing of the output relative to the input. `None` uses the filter type's default
    /// phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<Phase>,
    /// Extends the signal past each end. `None` uses the filter type's default padding.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding: Option<Padding>,
    /// The filter state at the start of each pass, for an infinite filter.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_conditions: Option<InitialConditions>,
}

/// How a filter's coefficients are computed: the method's name as the one
/// key, with the method's settings under it, such as
/// `{"butterworth": {"filterOrder": 4}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum FilterMethod {
    /// [`WindowBasedMethod`].
    WindowBased(WindowBasedMethod),
    /// [`FrequencySamplingMethod`].
    FrequencySampling(FrequencySamplingMethod),
    /// [`EquirippleMethod`].
    Equiripple(EquirippleMethod),
    /// [`LeastSquaresMethod`].
    LeastSquares(LeastSquaresMethod),
    /// [`ButterworthMethod`].
    Butterworth(ButterworthMethod),
    /// [`Chebyshev1Method`].
    Chebyshev1(Chebyshev1Method),
    /// [`Chebyshev2Method`].
    Chebyshev2(Chebyshev2Method),
    /// [`EllipticMethod`].
    Elliptic(EllipticMethod),
    /// [`BesselMethod`].
    Bessel(BesselMethod),
    /// [`CoefficientsMethod`].
    Coefficients(CoefficientsMethod),
}

/// The length of a finite filter design. Matches the `filter_length` argument of MNE's
/// `filter_data`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub enum FilterLength {
    /// From the narrowest transition band and the window.
    #[default]
    Auto,
    /// This number of taps, the filter order plus one.
    Taps(usize),
    /// This duration in seconds, rounded up to whole samples.
    Seconds(f64),
}

/// Where a filter's output sits in time relative to its input.
///
/// # Equivalent names
///
/// The first four variants match MNE's `zero`, `zero-double`, `minimum` and
/// `minimum-half`. [`Self::ZeroDouble`] is also SciPy's `filtfilt`, and
/// [`Self::Causal`] its `lfilter` and `sosfilt`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum Phase {
    /// Linear phase with the delay removed, in one pass. It needs a symmetric
    /// finite filter with an odd number of taps.
    Zero,
    /// Forward, then backward: zero phase and the magnitude squared.
    ZeroDouble,
    /// Minimum phase with the same magnitude.
    Minimum,
    /// Minimum phase from a design of `2n - 1` taps, with the square root of
    /// its magnitude.
    MinimumHalf,
    /// One forward pass, with the delay kept.
    Causal,
}

/// How the signal is extended past each end before a filter runs.
///
/// # Equivalent names
///
/// `None`, `Odd` and `Even` match the `padtype` values of SciPy's `filtfilt`, and `Edge`
/// its `constant`. `ReflectLimited` matches MNE's `reflect_limited`. `Interpolate`
/// matches the `interp` mode of SciPy's `savgol_filter`.
///
/// `Symmetric`, `Edge`, `Constant`, `LinearRamp`, `Wrap`, `Mean`, `Median`, `Minimum` and
/// `Maximum` match the modes of NumPy's `pad`. Its `reflect` is `Even`, or `Odd` with
/// `reflect_type="odd"`. In `scipy.ndimage`, `Even`, `Symmetric` and `Edge` are `mirror`,
/// `reflect` and `nearest`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
#[non_exhaustive]
pub enum Padding {
    /// No extension.
    None,
    /// Point reflection through the end sample, `2 * x[0] - x[k]`, for at
    /// most one sample less than the signal, then zeros.
    ReflectLimited,
    /// Point reflection through the end sample.
    Odd,
    /// The signal mirrored about the end sample without repeating it.
    Even,
    /// The signal mirrored about each end, repeating the end sample.
    Symmetric,
    /// The end sample repeated.
    Edge,
    /// One value.
    Constant {
        /// The value.
        value: f64,
    },
    /// A straight line from zero at the far end to the end sample.
    LinearRamp,
    /// The other end of the signal.
    Wrap,
    /// The mean of the signal.
    Mean,
    /// The median of the signal.
    Median,
    /// The smallest sample of the signal.
    Minimum,
    /// The largest sample of the signal.
    Maximum,
    /// The polynomial fit to the first and last whole windows, evaluated at
    /// the end samples.
    Interpolate,
    /// The window shrinks to the samples inside the signal.
    Shrink,
    /// The mean of the samples at that end.
    LocalMean,
}
