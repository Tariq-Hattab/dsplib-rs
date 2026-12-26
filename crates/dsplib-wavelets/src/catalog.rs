// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Every wavelet of dsplib by name, with its family, type and properties.
//!
//! The names of discrete wavelets and of [`SampledWavelet`] are those of PyWavelets. The other
//! names come from [`CwtWavelet::name`].

use std::sync::LazyLock;

use crate::{CwtWavelet, DwtWavelet, Gabor, SampledWavelet, WaveletFamily};

/// The largest departure from zero that counts as rounding, relative to the terms of a sum. The
/// stored filters have about 11 correct digits or more.
const ROUNDING: f64 = 1e-9;

/// The properties of one wavelet, or of one formula with parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveletProperties {
    /// The name, unique in the table.
    pub name: String,
    /// The family.
    pub family: &'static str,
    /// Discrete or continuous, with the type that holds the wavelet.
    pub wavelet_type: WaveletType,
    /// The parameters that the caller sets. The order of a wavelet with a number in its name is
    /// fixed.
    pub parameters: &'static [WaveletParameter],
    /// Whether the filters are orthogonal or biorthogonal. `None` for a continuous wavelet, and
    /// for `dmey`, whose filters are orthogonal only to about 2e-3.
    pub orthogonality: Option<Orthogonality>,
    /// The symmetry of a real-valued wavelet about its center. `None` for a complex wavelet and
    /// where it depends on the order.
    pub symmetry: Option<WaveletSymmetry>,
    /// The number `p` of vanishing moments: the integral of `t^k psi(t)` is zero for
    /// `k = 0, ..., p - 1`. For a discrete wavelet, `psi` is the decomposition wavelet.
    /// `None` where it depends on a parameter, and for `dmey`, whose moments are only near zero.
    pub vanishing_moments: Option<usize>,
    /// The number of coefficients of each filter of a discrete wavelet. It includes the zeros
    /// that pad the shorter filter of a biorthogonal pair.
    pub filter_length: Option<usize>,
    /// Whether the wavelet is complex.
    pub complex: bool,
    /// The absolute angular frequency where the magnitude of a continuous wavelet's Fourier
    /// transform peaks, in radians per unit of wavelet time. For a flat peak, use its center.
    pub center_frequency: Option<CenterFrequency>,
}

/// The type of a wavelet in the [catalog](wavelet_catalog).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveletType {
    /// Filter coefficients, for the discrete wavelet transforms.
    Discrete(DwtWavelet),
    /// A formula, for a continuous wavelet transform.
    Continuous(ContinuousForm),
}

/// How a continuous wavelet is given.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContinuousForm {
    /// By its frequency response, a [`CwtWavelet`].
    Response,
    /// By its values in time, a [`SampledWavelet`].
    Samples,
}

/// A parameter of a wavelet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaveletParameter {
    /// The name of the field that holds it.
    pub name: &'static str,
    /// The values it can take.
    pub range: &'static str,
}

/// How the filters of a discrete wavelet relate to their copies shifted by an even number of
/// samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orthogonality {
    /// One filter pair is orthogonal to its own shifted copies and serves both directions.
    Orthogonal,
    /// The decomposition filters are orthogonal only to the shifted reconstruction filters.
    Biorthogonal,
}

/// The symmetry of a real-valued wavelet about its center.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveletSymmetry {
    /// Equal on both sides. The filter has linear phase.
    Symmetric,
    /// Equal with opposite sign. The filter has linear phase.
    Antisymmetric,
    /// Neither. Symlets and coiflets belong here, though they are nearly symmetric.
    Asymmetric,
}

/// The center frequency of a continuous wavelet, in radians per unit of its time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CenterFrequency {
    /// A fixed value.
    Value(f64),
    /// A formula in the parameters.
    Formula(&'static str),
}

/// Returns the properties of the wavelet `name`, or `None` for an unknown name. `haar` is `db1`.
///
/// # Examples
///
/// ```
/// use dsplib_wavelets::catalog::{Orthogonality, wavelet_properties};
///
/// let wavelet = wavelet_properties("sym4").expect("a known name");
/// assert_eq!(wavelet.vanishing_moments, Some(4));
/// assert_eq!(wavelet.filter_length, Some(8));
/// assert_eq!(wavelet.orthogonality, Some(Orthogonality::Orthogonal));
/// assert!(wavelet_properties("db39").is_none());
/// ```
#[must_use]
pub fn wavelet_properties(name: &str) -> Option<&'static WaveletProperties> {
    let name = if name == "haar" { "db1" } else { name };
    wavelet_catalog().iter().find(|entry| entry.name == name)
}

/// Returns every wavelet of dsplib: the discrete ones, then those given by a frequency response,
/// then those given by values in time.
#[must_use]
pub fn wavelet_catalog() -> &'static [WaveletProperties] {
    static CATALOG: LazyLock<Vec<WaveletProperties>> = LazyLock::new(|| {
        let mut entries: Vec<_> = discrete_wavelets().filter_map(discrete).collect();
        entries.extend(responses());
        entries.extend(samples());
        entries
    });
    &CATALOG
}

/// Every discrete wavelet whose filters are stored.
fn discrete_wavelets() -> impl Iterator<Item = DwtWavelet> {
    let stored = |wavelet: &DwtWavelet| wavelet.decomposition_low().is_ok();
    let family = move |make: fn(usize) -> DwtWavelet| {
        (0..)
            .map(make)
            .skip_while(move |wavelet| !stored(wavelet))
            .take_while(stored)
    };
    let pairs = move |make: fn(usize, usize) -> DwtWavelet| {
        (1..10)
            .flat_map(move |r| (1..10).map(move |d| make(r, d)))
            .filter(stored)
    };
    family(DwtWavelet::Daubechies)
        .chain(family(DwtWavelet::Symlet))
        .chain(family(DwtWavelet::Coiflet))
        .chain(pairs(DwtWavelet::Biorthogonal))
        .chain(pairs(DwtWavelet::ReverseBiorthogonal))
        .chain([DwtWavelet::DiscreteMeyer])
}

/// The entry of a discrete wavelet, with the properties of its filters. `None` when it has no
/// filters.
fn discrete(wavelet: DwtWavelet) -> Option<WaveletProperties> {
    let [low, high, mut reconstruction_low, _] = wavelet.filter_bank().ok()?;
    reconstruction_low.reverse();
    // An orthogonal wavelet has one low-pass filter, reversed in time for the reconstruction.
    let one_filter = low
        .iter()
        .zip(&reconstruction_low)
        .all(|(a, b)| (a - b).abs() < ROUNDING);
    let orthogonality =
        (shift_error(&low, &reconstruction_low) < ROUNDING).then_some(if one_filter {
            Orthogonality::Orthogonal
        } else {
            Orthogonality::Biorthogonal
        });
    let counted = Some(filter_moments(&high));
    // The moments of a long orthogonal filter are too close to rounding to count.
    let (name, family, vanishing_moments) = match wavelet {
        DwtWavelet::Daubechies(n) => (format!("db{n}"), "daubechies", Some(n)),
        DwtWavelet::Symlet(n) => (format!("sym{n}"), "symlet", Some(n)),
        DwtWavelet::Coiflet(n) => (format!("coif{n}"), "coiflet", Some(2 * n)),
        DwtWavelet::Biorthogonal(r, d) => (format!("bior{r}.{d}"), "biorthogonal", counted),
        DwtWavelet::ReverseBiorthogonal(r, d) => {
            (format!("rbio{r}.{d}"), "reverse_biorthogonal", counted)
        }
        DwtWavelet::DiscreteMeyer => ("dmey".to_owned(), "discrete_meyer", None),
    };
    Some(WaveletProperties {
        name,
        family,
        wavelet_type: WaveletType::Discrete(wavelet),
        parameters: &[],
        orthogonality,
        symmetry: Some(filter_symmetry(&high)),
        vanishing_moments,
        filter_length: Some(low.len()),
        complex: false,
        center_frequency: None,
    })
}

/// The largest departure of `sum_k a(k) b(k + 2 m)` from 1 at `m = 0` and from 0 elsewhere.
fn shift_error(a: &[f64], b: &[f64]) -> f64 {
    let products = |a: &[f64], b: &[f64], shift: usize| -> f64 {
        a.iter().zip(&b[shift..]).map(|(x, y)| x * y).sum()
    };
    (2..a.len())
        .step_by(2)
        .flat_map(|shift| [products(a, b, shift), products(b, a, shift)])
        .fold((products(a, b, 0) - 1.0).abs(), |most, value| {
            most.max(value.abs())
        })
}

/// `filter` without the zeros that pad its ends.
fn unpadded(filter: &[f64]) -> &[f64] {
    let first = filter.iter().position(|value| *value != 0.0).unwrap_or(0);
    let last = filter.iter().rposition(|value| *value != 0.0).unwrap_or(0);
    &filter[first..=last]
}

fn filter_symmetry(high: &[f64]) -> WaveletSymmetry {
    let high = unpadded(high);
    let scale = high
        .iter()
        .fold(0.0_f64, |most, value| most.max(value.abs()));
    let mirrors = |sign: f64| {
        high.iter()
            .zip(high.iter().rev())
            .all(|(a, b)| (a - sign * b).abs() < ROUNDING * scale)
    };
    if mirrors(1.0) {
        WaveletSymmetry::Symmetric
    } else if mirrors(-1.0) {
        WaveletSymmetry::Antisymmetric
    } else {
        WaveletSymmetry::Asymmetric
    }
}

/// How many moments `sum_k k^p high(k)` vanish from `p = 0` on, with `k` counted from the middle.
fn filter_moments(high: &[f64]) -> usize {
    let high = unpadded(high);
    let middle = (high.len() - 1) as f64 / 2.0;
    (0..high.len())
        .take_while(|&power| {
            let terms = high
                .iter()
                .enumerate()
                .map(|(k, value)| value * ((k as f64 - middle) / middle).powi(power as i32));
            let size: f64 = terms.clone().map(f64::abs).sum();
            terms.sum::<f64>().abs() < ROUNDING * size
        })
        .count()
}

const OMEGA0: WaveletParameter = WaveletParameter {
    name: "omega0",
    range: "above 0",
};
const LIMITED_ORDER: &[WaveletParameter] = &[WaveletParameter {
    name: "order",
    range: "an integer from 1 to `TimeFrequencyLimits::max_wavelet_order`",
}];
const BAND: &[WaveletParameter] = &[
    WaveletParameter {
        name: "omega0",
        range: "above `bandwidth / 2`",
    },
    BANDWIDTH,
];
const LIMITED_ORDER_BAND: &[WaveletParameter] = &[LIMITED_ORDER[0], BAND[0], BAND[1]];
const BANDWIDTH: WaveletParameter = WaveletParameter {
    name: "bandwidth",
    range: "above 0",
};
const CENTER: WaveletParameter = WaveletParameter {
    name: "center",
    range: "above 0",
};

/// The wavelets given by a frequency response. The parameters of each example only fill the
/// type. Its name and whether it is one-sided do not depend on them.
fn responses() -> Vec<WaveletProperties> {
    use CenterFrequency::Formula;
    let entry = |example: &dyn CwtWavelet, family, parameters, center| WaveletProperties {
        name: example.name().to_owned(),
        family,
        wavelet_type: WaveletType::Continuous(ContinuousForm::Response),
        parameters,
        orthogonality: None,
        symmetry: None,
        vanishing_moments: None,
        filter_length: None,
        // A real-valued wavelet has a response of equal size at `w` and `-w`.
        complex: example.is_analytic(),
        center_frequency: Some(center),
    };
    let (omega0, bandwidth, order) = (6.0, 1.0, 2);
    let hat = WaveletFamily::MexicanHat;
    vec![
        entry(
            &WaveletFamily::AnalyticMorlet { omega0 },
            "morlet",
            &[OMEGA0],
            Formula("the root w above omega0 of w = omega0 / (1 - exp(-omega0 w))"),
        ),
        WaveletProperties {
            vanishing_moments: Some(0),
            complex: true,
            ..entry(&Gabor { omega0 }, "gabor", &[OMEGA0], Formula("omega0"))
        },
        entry(
            &WaveletFamily::GeneralizedMorse {
                beta: 3.0,
                gamma: 3.0,
            },
            "morse",
            &[
                WaveletParameter {
                    name: "beta",
                    range: "above 0",
                },
                WaveletParameter {
                    name: "gamma",
                    range: "above 0",
                },
            ],
            Formula("(beta / gamma)^(1 / gamma)"),
        ),
        entry(
            &WaveletFamily::Paul { order },
            "paul",
            LIMITED_ORDER,
            Formula("order"),
        ),
        entry(
            &WaveletFamily::GaussianDerivative { order },
            "gaussian_derivative",
            LIMITED_ORDER,
            Formula("sqrt(order)"),
        ),
        entry(
            &WaveletFamily::AnalyticGaussianDerivative { order },
            "gaussian_derivative",
            LIMITED_ORDER,
            Formula("sqrt(order)"),
        ),
        WaveletProperties {
            symmetry: Some(WaveletSymmetry::Symmetric),
            vanishing_moments: Some(2),
            center_frequency: hat
                .peak_angular_frequency()
                .ok()
                .map(CenterFrequency::Value),
            ..entry(&hat, "gaussian_derivative", &[], Formula("sqrt(2)"))
        },
        entry(
            &WaveletFamily::Bump { omega0, bandwidth },
            "bump",
            &[
                WaveletParameter {
                    name: "omega0",
                    range: "above `bandwidth`",
                },
                BANDWIDTH,
            ],
            Formula("omega0"),
        ),
        entry(
            &WaveletFamily::Shannon { omega0, bandwidth },
            "shannon",
            BAND,
            Formula("omega0"),
        ),
        entry(
            &WaveletFamily::FrequencyBSpline {
                order,
                omega0,
                bandwidth,
            },
            "b_spline",
            LIMITED_ORDER_BAND,
            Formula("omega0"),
        ),
    ]
}

/// The wavelets given by their values in time.
fn samples() -> Vec<WaveletProperties> {
    use CenterFrequency::{Formula, Value};
    let entry = |name: String, family, example: SampledWavelet, center| WaveletProperties {
        name,
        family,
        wavelet_type: WaveletType::Continuous(ContinuousForm::Samples),
        parameters: &[],
        orthogonality: None,
        symmetry: (!example.is_complex()).then_some(WaveletSymmetry::Symmetric),
        vanishing_moments: None,
        filter_length: None,
        complex: example.is_complex(),
        center_frequency: Some(center),
    };
    let (bandwidth, center) = (1.0, 1.0);
    let mut entries = vec![
        WaveletProperties {
            vanishing_moments: Some(0),
            ..entry("morl".into(), "morlet", SampledWavelet::Morlet, Value(5.0))
        },
        WaveletProperties {
            parameters: &[BANDWIDTH, CENTER],
            vanishing_moments: Some(0),
            ..entry(
                "cmor".into(),
                "morlet",
                SampledWavelet::ComplexMorlet { bandwidth, center },
                Formula("2 pi center"),
            )
        },
        WaveletProperties {
            vanishing_moments: Some(2),
            ..entry(
                "mexh".into(),
                "gaussian_derivative",
                SampledWavelet::MexicanHat,
                Value(std::f64::consts::SQRT_2),
            )
        },
        WaveletProperties {
            parameters: &[BANDWIDTH, CENTER],
            ..entry(
                "shan".into(),
                "shannon",
                SampledWavelet::Shannon { bandwidth, center },
                Formula("2 pi center"),
            )
        },
        WaveletProperties {
            parameters: &[
                WaveletParameter {
                    name: "order",
                    range: "an integer from 1",
                },
                BANDWIDTH,
                CENTER,
            ],
            ..entry(
                "fbsp".into(),
                "b_spline",
                SampledWavelet::FrequencyBSpline {
                    order: 1,
                    bandwidth,
                    center,
                },
                Formula("2 pi center"),
            )
        },
    ];
    let accepted = |wavelet: SampledWavelet| wavelet.sampled_values(1).is_ok();
    for order in (1..).take_while(|&order| accepted(SampledWavelet::GaussianDerivative { order })) {
        // For a derivative of `exp(-t^2)`, the Fourier magnitude is proportional to
        // `|w|^order exp(-w^2 / 4)` at angular frequency `w`.
        entries.push(WaveletProperties {
            symmetry: Some(if order % 2 == 0 {
                WaveletSymmetry::Symmetric
            } else {
                WaveletSymmetry::Antisymmetric
            }),
            vanishing_moments: Some(order as usize),
            ..entry(
                format!("gaus{order}"),
                "gaussian_derivative",
                SampledWavelet::GaussianDerivative { order },
                Value(f64::from(2 * order).sqrt()),
            )
        });
    }
    for order in
        (1..).take_while(|&order| accepted(SampledWavelet::ComplexGaussianDerivative { order }))
    {
        // For a derivative of `exp(-i t) exp(-t^2)`, the Fourier magnitude is proportional to
        // `|w|^order exp(-(w + 1)^2 / 4)` at angular frequency `w`.
        entries.push(WaveletProperties {
            vanishing_moments: Some(order as usize),
            ..entry(
                format!("cgau{order}"),
                "gaussian_derivative",
                SampledWavelet::ComplexGaussianDerivative { order },
                Value((1.0 + f64::from(1 + 8 * order).sqrt()) / 2.0),
            )
        });
    }
    entries
}
