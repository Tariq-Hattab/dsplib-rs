// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The settings types of the `filter` and `smooth` methods, each with its
//! catalog facts.

use serde::{Deserialize, Serialize};

use super::request::{FilterLength, FilterType, Phase};
use super::{
    Cascade, CatalogMethod, Fact, ImpulseResponse, ImpulseResponseLength, MethodFacts, Step,
    Structure,
};
use crate::bessel::BesselNorm;
use crate::median::MedianMiddle;
use dsplib_tapers::Window;

/// Every phase: the phases of a finite filter.
const EVERY_PHASE: &[Phase] = &[
    Phase::Zero,
    Phase::ZeroDouble,
    Phase::Minimum,
    Phase::MinimumHalf,
    Phase::Causal,
];
/// The phases of second-order sections: forward then backward, or forward.
const SECTION_PHASES: &[Phase] = &[Phase::ZeroDouble, Phase::Causal];
/// The phase of a centered smoother.
const CENTERED: &[Phase] = &[Phase::Zero];

/// Every filter type.
const EVERY_TYPE: &[FilterType] = &[
    FilterType::Lowpass,
    FilterType::Highpass,
    FilterType::Bandpass,
    FilterType::Bandstop,
    FilterType::Multiband,
];
/// The filter types with band edges.
const EDGE_TYPES: &[FilterType] = &[
    FilterType::Lowpass,
    FilterType::Highpass,
    FilterType::Bandpass,
    FilterType::Bandstop,
];

const fn hamming() -> Window {
    Window::Hamming
}

/// Designs a linear-phase finite filter by windowing the ideal response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct WindowBasedMethod {
    /// The window. The default is Hamming.
    #[serde(default = "hamming")]
    pub window: Window,
    /// The length of the filter.
    #[serde(default)]
    pub filter_length: FilterLength,
}

impl CatalogMethod for WindowBasedMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "windowBased",
        summary: "Designs a finite filter by cutting the ideal response to a set length and \
                  shaping the cut with a window.",
        citation: "SciPy firwin (window method); MATLAB fir1 (window-based FIR filter design); \
                   MNE filter_data with fir_design='firwin'; FieldTrip firws",
        impulse_response: Fact::Value(ImpulseResponse::Finite),
        structure: Fact::Value(Structure::DirectForm),
        cascade: Fact::Value(Cascade::ConvolveCoefficients),
        impulse_response_length: Fact::Value(ImpulseResponseLength::FilterOrder),
        linear: true,
        time_invariant: true,
        filter_types: EDGE_TYPES,
        phases: EVERY_PHASE,
        streams: true,
        checks: &[],
    };
}

/// Designs a linear-phase finite filter by windowing a sampled gain curve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct FrequencySamplingMethod {
    /// The window. The default is Hamming.
    #[serde(default = "hamming")]
    pub window: Window,
    /// The length of the filter.
    #[serde(default)]
    pub filter_length: FilterLength,
    /// An antisymmetric filter with a quarter turn of phase.
    #[serde(default)]
    pub antisymmetric: bool,
    /// Sets the number of grid points from zero to the Nyquist frequency. With `None`, round the
    /// tap count up to a power of two and add one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grid_points: Option<usize>,
}

impl CatalogMethod for FrequencySamplingMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "frequencySampling",
        summary: "Designs a finite filter from a gain curve sampled on a frequency grid and \
                  shaped with a window.",
        citation: "SciPy firwin2; MATLAB fir2 (frequency sampling-based FIR filter design); \
                   MNE filter_data with fir_design='firwin2'",
        impulse_response: Fact::Value(ImpulseResponse::Finite),
        structure: Fact::Value(Structure::DirectForm),
        cascade: Fact::Value(Cascade::ConvolveCoefficients),
        impulse_response_length: Fact::Value(ImpulseResponseLength::FilterOrder),
        linear: true,
        time_invariant: true,
        filter_types: EVERY_TYPE,
        phases: EVERY_PHASE,
        streams: true,
        checks: &[],
    };
}

/// Designs the finite filter with the smallest maximum error in each band, by
/// the Parks-McClellan exchange.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct EquirippleMethod {
    /// The order is one less than the tap count. With `None`, estimate it from the passband
    /// ripple and stopband attenuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_order: Option<usize>,
    /// Weights each band's error in band order. With `None`, derive the weights from the passband
    /// ripple and stopband attenuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f64>>,
}

impl CatalogMethod for EquirippleMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "equiripple",
        summary: "Designs the finite filter with the smallest maximum error in each band.",
        citation: "SciPy remez (Parks-McClellan); MATLAB firpm",
        impulse_response: Fact::Value(ImpulseResponse::Finite),
        structure: Fact::Value(Structure::DirectForm),
        cascade: Fact::Value(Cascade::ConvolveCoefficients),
        impulse_response_length: Fact::Value(ImpulseResponseLength::FilterOrder),
        linear: true,
        time_invariant: true,
        filter_types: EVERY_TYPE,
        phases: EVERY_PHASE,
        streams: true,
        checks: &[],
    };
}

/// Designs the finite filter with the smallest weighted squared error over the
/// bands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct LeastSquaresMethod {
    /// The filter order, the number of taps less one. It must be even.
    pub filter_order: usize,
    /// Weights each band's error in band order. With `None`, each band has weight one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f64>>,
}

impl CatalogMethod for LeastSquaresMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "leastSquares",
        summary: "Designs the finite filter with the smallest weighted squared error over the \
                  bands.",
        citation: "SciPy firls; MATLAB firls",
        impulse_response: Fact::Value(ImpulseResponse::Finite),
        structure: Fact::Value(Structure::DirectForm),
        cascade: Fact::Value(Cascade::ConvolveCoefficients),
        impulse_response_length: Fact::Value(ImpulseResponseLength::FilterOrder),
        linear: true,
        time_invariant: true,
        filter_types: EVERY_TYPE,
        phases: EVERY_PHASE,
        streams: true,
        checks: &[],
    };
}

/// Designs a Butterworth infinite filter: flat in both bands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ButterworthMethod {
    /// The order is the highest power in the transfer function. Band-pass and band-stop filters
    /// have twice the prototype order. With `None`, choose the lowest order that meets the band
    /// edges, ripple and attenuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_order: Option<usize>,
}

impl CatalogMethod for ButterworthMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "butterworth",
        summary: "Designs an infinite filter that is flat in both bands.",
        citation: "SciPy butter; MATLAB butter",
        impulse_response: Fact::Value(ImpulseResponse::Infinite),
        structure: Fact::Value(Structure::CascadeForm),
        cascade: Fact::Value(Cascade::AppendSections),
        impulse_response_length: Fact::Value(ImpulseResponseLength::Effective),
        linear: true,
        time_invariant: true,
        filter_types: EDGE_TYPES,
        phases: SECTION_PHASES,
        streams: true,
        checks: &[],
    };
}

/// Designs a Chebyshev type I infinite filter: ripple in the pass band, flat
/// in the stop band.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Chebyshev1Method {
    /// The order is the highest power in the transfer function. Band-pass and band-stop filters
    /// have twice the prototype order. With `None`, choose the lowest order that meets the band
    /// edges, ripple and attenuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_order: Option<usize>,
}

impl CatalogMethod for Chebyshev1Method {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "chebyshev1",
        summary: "Designs an infinite filter with ripple in the pass band and a flat stop band.",
        citation: "SciPy cheby1; MATLAB cheby1",
        impulse_response: Fact::Value(ImpulseResponse::Infinite),
        structure: Fact::Value(Structure::CascadeForm),
        cascade: Fact::Value(Cascade::AppendSections),
        impulse_response_length: Fact::Value(ImpulseResponseLength::Effective),
        linear: true,
        time_invariant: true,
        filter_types: EDGE_TYPES,
        phases: SECTION_PHASES,
        streams: true,
        checks: &[],
    };
}

/// Designs a Chebyshev type II infinite filter: flat in the pass band, ripple
/// in the stop band.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Chebyshev2Method {
    /// The order is the highest power in the transfer function. Band-pass and band-stop filters
    /// have twice the prototype order. With `None`, choose the lowest order that meets the band
    /// edges, ripple and attenuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_order: Option<usize>,
}

impl CatalogMethod for Chebyshev2Method {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "chebyshev2",
        summary: "Designs an infinite filter with a flat pass band and ripple in the stop band.",
        citation: "SciPy cheby2; MATLAB cheby2",
        impulse_response: Fact::Value(ImpulseResponse::Infinite),
        structure: Fact::Value(Structure::CascadeForm),
        cascade: Fact::Value(Cascade::AppendSections),
        impulse_response_length: Fact::Value(ImpulseResponseLength::Effective),
        linear: true,
        time_invariant: true,
        filter_types: EDGE_TYPES,
        phases: SECTION_PHASES,
        streams: true,
        checks: &[],
    };
}

/// Designs an elliptic infinite filter: ripple in both bands and the
/// narrowest transition band for its order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct EllipticMethod {
    /// The order is the highest power in the transfer function. Band-pass and band-stop filters
    /// have twice the prototype order. With `None`, choose the lowest order that meets the band
    /// edges, ripple and attenuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_order: Option<usize>,
}

impl CatalogMethod for EllipticMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "elliptic",
        summary: "Designs an infinite filter with ripple in both bands and the narrowest \
                  transition band for its order.",
        citation: "SciPy ellip; MATLAB ellip",
        impulse_response: Fact::Value(ImpulseResponse::Infinite),
        structure: Fact::Value(Structure::CascadeForm),
        cascade: Fact::Value(Cascade::AppendSections),
        impulse_response_length: Fact::Value(ImpulseResponseLength::Effective),
        linear: true,
        time_invariant: true,
        filter_types: EDGE_TYPES,
        phases: SECTION_PHASES,
        streams: true,
        checks: &[],
    };
}

/// Designs a Bessel infinite filter: the flattest group delay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct BesselMethod {
    /// The order is the highest power in the transfer function. Band-pass and band-stop filters
    /// have twice the prototype order. With `None`, choose the lowest order that meets the band
    /// edges, ripple and attenuation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_order: Option<usize>,
    /// What the edge frequency marks.
    #[serde(default)]
    pub norm: BesselNorm,
}

impl CatalogMethod for BesselMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "bessel",
        summary: "Designs an infinite filter with the flattest group delay.",
        citation: "SciPy bessel",
        impulse_response: Fact::Value(ImpulseResponse::Infinite),
        structure: Fact::Value(Structure::CascadeForm),
        cascade: Fact::Value(Cascade::AppendSections),
        impulse_response_length: Fact::Value(ImpulseResponseLength::Effective),
        linear: true,
        time_invariant: true,
        filter_types: EDGE_TYPES,
        phases: SECTION_PHASES,
        streams: true,
        checks: &[],
    };
}

/// Runs coefficients designed elsewhere: a numerator and a denominator, or
/// second-order sections. A numerator and a denominator run as the sections
/// of SciPy's `tf2sos`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct CoefficientsMethod {
    /// The numerator in powers of `z^-1`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerator: Option<Vec<f64>>,
    /// Gives the denominator in powers of `z^-1`. With `None`, the denominator is one and the
    /// impulse response is finite.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub denominator: Option<Vec<f64>>,
    /// One `[b0, b1, b2, a0, a1, a2]` row per section.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sections: Option<Vec<[f64; 6]>>,
    /// The sampling frequency the coefficients were designed for, in hertz.
    /// It must match the recording's.
    pub sampling_frequency: f64,
}

impl CatalogMethod for CoefficientsMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Filter,
        method: "coefficients",
        summary: "Runs coefficients designed elsewhere, as second-order sections.",
        citation: "SciPy sosfilt and tf2sos; MNE iir_params with b and a, or sos",
        impulse_response: Fact::Value(ImpulseResponse::Infinite),
        structure: Fact::Value(Structure::CascadeForm),
        cascade: Fact::Value(Cascade::AppendSections),
        impulse_response_length: Fact::Value(ImpulseResponseLength::Effective),
        linear: true,
        time_invariant: true,
        filter_types: EVERY_TYPE,
        phases: SECTION_PHASES,
        streams: true,
        checks: &[],
    };
}

/// Averages each centered run of samples, with a fractional width split over
/// the end taps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct MovingAverageMethod {
    /// The width in samples, three or more. It may be fractional.
    pub length: f64,
}

impl CatalogMethod for MovingAverageMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Smooth,
        method: "movingAverage",
        summary: "Averages each centered run of samples.",
        citation: "meegkit smooth",
        impulse_response: Fact::Value(ImpulseResponse::Finite),
        structure: Fact::Value(Structure::DirectForm),
        cascade: Fact::Value(Cascade::ConvolveCoefficients),
        impulse_response_length: Fact::Value(ImpulseResponseLength::FilterOrder),
        linear: true,
        time_invariant: true,
        filter_types: &[],
        phases: CENTERED,
        streams: true,
        checks: &[],
    };
}

/// Fits a polynomial to each centered run of samples and keeps its value at
/// the center.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct SavitzkyGolayMethod {
    /// The width in samples.
    pub length: usize,
    /// The degree of the polynomial, below `length`.
    pub polynomial_order: usize,
}

impl CatalogMethod for SavitzkyGolayMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Smooth,
        method: "savitzkyGolay",
        summary: "Fits a polynomial to each centered run of samples and keeps its value at the \
                  center.",
        citation: "SciPy savgol_filter; MATLAB sgolayfilt",
        impulse_response: Fact::Value(ImpulseResponse::Finite),
        structure: Fact::Value(Structure::DirectForm),
        cascade: Fact::Value(Cascade::ConvolveCoefficients),
        impulse_response_length: Fact::Value(ImpulseResponseLength::FilterOrder),
        linear: true,
        time_invariant: true,
        filter_types: &[],
        phases: CENTERED,
        streams: true,
        checks: &[],
    };
}

/// Takes the median of each centered run of samples.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct MedianMethod {
    /// The width in samples.
    pub length: usize,
    /// The value an even width takes from its two middle values.
    #[serde(default)]
    pub middle: MedianMiddle,
}

impl CatalogMethod for MedianMethod {
    const FACTS: MethodFacts = MethodFacts {
        step: Step::Smooth,
        method: "median",
        summary: "Takes the median of each centered run of samples.",
        citation: "SciPy medfilt and ndimage.median_filter; MATLAB medfilt1",
        impulse_response: Fact::Value(ImpulseResponse::None),
        structure: Fact::Value(Structure::None),
        cascade: Fact::Value(Cascade::None),
        impulse_response_length: Fact::Value(ImpulseResponseLength::HalfLength),
        linear: false,
        time_invariant: true,
        filter_types: &[],
        phases: CENTERED,
        streams: false,
        checks: &[],
    };
}
