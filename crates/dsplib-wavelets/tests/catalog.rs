// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The wavelet catalog against PyWavelets 1.8.0, and against the wavelet types of dsplib.

use dsplib_wavelets::{
    CenterFrequency, ContinuousForm, Orthogonality, WaveletSymmetry, WaveletType, wavelet_catalog,
    wavelet_properties,
};
use dsplib_wavelets::{
    CwtWavelet, DwtWavelet, Gabor, SampledWavelet, TimeFrequencyLimits, WaveletFamily,
};
use num_complex::Complex;
use serde::Deserialize;
use std::collections::HashSet;
use std::f64::consts::{SQRT_2, TAU};

#[derive(Deserialize)]
struct Reference {
    discrete: Vec<Discrete>,
    continuous: Vec<Continuous>,
}

#[derive(Deserialize)]
struct Discrete {
    name: String,
    orthogonal: bool,
    biorthogonal: bool,
    symmetry: String,
    vanishing_moments: Option<usize>,
    filter_length: usize,
}

#[derive(Deserialize)]
struct Continuous {
    name: String,
    complex: bool,
    symmetry: String,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("data/wavelet_properties_reference_pywt.json"))
        .expect("read the reference")
}

#[test]
fn names_are_unique_and_unknown_names_have_no_entry() {
    let names: HashSet<_> = wavelet_catalog().iter().map(|entry| &entry.name).collect();
    assert_eq!(names.len(), wavelet_catalog().len());
    assert_eq!(wavelet_properties("haar"), wavelet_properties("db1"));
    for name in ["", "db0", "db39", "sym1", "bior1.2", "gaus9", "DB4"] {
        assert_eq!(wavelet_properties(name), None, "{name}");
    }
}

#[test]
fn every_discrete_wavelet_agrees_with_pywavelets() {
    let reference = reference().discrete;
    let discrete = |entry: &&_| {
        let entry: &dsplib_wavelets::WaveletProperties = entry;
        matches!(entry.wavelet_type, WaveletType::Discrete(_))
    };
    let count = wavelet_catalog().iter().filter(discrete).count();
    // PyWavelets lists db1 a second time as haar.
    assert_eq!(count + 1, reference.len());
    for want in &reference {
        let name = want.name.as_str();
        let entry = wavelet_properties(name).unwrap_or_else(|| panic!("{name} is missing"));
        assert_eq!(entry.filter_length, Some(want.filter_length), "{name}");
        assert!(!entry.complex);
        let expected = match name {
            // The Haar filters are orthogonal. PyWavelets marks them only as biorthogonal here.
            "bior1.1" | "rbio1.1" => Some(Orthogonality::Orthogonal),
            // PyWavelets marks it orthogonal, but its products miss zero by 2e-3.
            "dmey" => None,
            _ if want.orthogonal => Some(Orthogonality::Orthogonal),
            _ if want.biorthogonal => Some(Orthogonality::Biorthogonal),
            _ => None,
        };
        assert_eq!(entry.orthogonality, expected, "{name}");
        let linear_phase = entry.symmetry != Some(WaveletSymmetry::Asymmetric);
        // PyWavelets calls Haar asymmetric, and symlets and coiflets nearly symmetric.
        let expected = want.symmetry == "symmetric" || matches!(name, "haar" | "db1");
        assert_eq!(linear_phase, expected, "{name}");
        let expected = match entry.wavelet_type {
            WaveletType::Discrete(DwtWavelet::DiscreteMeyer) => None,
            // PyWavelets lists the moments of the other filter pair.
            WaveletType::Discrete(DwtWavelet::ReverseBiorthogonal(5, 5)) => Some(4),
            WaveletType::Discrete(DwtWavelet::ReverseBiorthogonal(_, d)) => Some(d),
            WaveletType::Discrete(DwtWavelet::Biorthogonal(5, 5)) => Some(6),
            _ => want.vanishing_moments,
        };
        assert_eq!(entry.vanishing_moments, expected, "{name}");
    }
}

/// A filter with `p` vanishing moments removes polynomial terms of degree below `p`.
/// A term of degree `p` should survive.
#[test]
fn short_filters_have_the_listed_vanishing_moments() {
    for entry in wavelet_catalog() {
        let (WaveletType::Discrete(wavelet), Some(moments)) =
            (entry.wavelet_type, entry.vanishing_moments)
        else {
            continue;
        };
        let [_, high, ..] = wavelet.filter_bank().expect("stored filters");
        if high.len() > 20 {
            continue;
        }
        let middle = (high.len() - 1) as f64 / 2.0;
        let moment = |power: usize| -> f64 {
            let terms = high.iter().enumerate();
            terms
                .map(|(k, h)| h * ((k as f64 - middle) / middle).powi(power as i32))
                .sum()
        };
        for power in 0..moments {
            assert!(moment(power).abs() < 1e-10, "{} moment {power}", entry.name);
        }
        assert!(
            moment(moments).abs() > 1e-7,
            "{} moment {moments}",
            entry.name
        );
    }
}

#[test]
fn every_sampled_wavelet_agrees_with_pywavelets() {
    let reference = reference().continuous;
    let sampled = WaveletType::Continuous(ContinuousForm::Samples);
    let count = wavelet_catalog()
        .iter()
        .filter(|entry| entry.wavelet_type == sampled)
        .count();
    assert_eq!(count, reference.len());
    for want in &reference {
        let entry = wavelet_properties(&want.name).expect("a known name");
        assert_eq!(entry.wavelet_type, sampled);
        assert_eq!(entry.complex, want.complex, "{}", want.name);
        let expected = match want.symmetry.as_str() {
            _ if want.complex => None,
            "symmetric" => Some(WaveletSymmetry::Symmetric),
            "anti-symmetric" => Some(WaveletSymmetry::Antisymmetric),
            other => panic!("{other}"),
        };
        assert_eq!(entry.symmetry, expected, "{}", want.name);
    }
}

/// The samples of a named wavelet, with a bandwidth of 1 and a center of 1.5 where it has them.
fn sampled(name: &str) -> SampledWavelet {
    let (bandwidth, center) = (1.0, 1.5);
    let order = name.trim_start_matches(char::is_alphabetic).parse();
    match name.trim_end_matches(char::is_numeric) {
        "morl" => SampledWavelet::Morlet,
        "mexh" => SampledWavelet::MexicanHat,
        "cmor" => SampledWavelet::ComplexMorlet { bandwidth, center },
        "shan" => SampledWavelet::Shannon { bandwidth, center },
        "fbsp" => SampledWavelet::FrequencyBSpline {
            order: 2,
            bandwidth,
            center,
        },
        "gaus" => SampledWavelet::GaussianDerivative {
            order: order.expect("an order"),
        },
        "cgau" => SampledWavelet::ComplexGaussianDerivative {
            order: order.expect("an order"),
        },
        other => panic!("{other}"),
    }
}

#[test]
fn listed_center_frequencies_and_moments_are_those_of_the_samples() {
    let sampled_type = WaveletType::Continuous(ContinuousForm::Samples);
    for entry in wavelet_catalog()
        .iter()
        .filter(|e| e.wavelet_type == sampled_type)
    {
        let name = &entry.name;
        let (values, times) = sampled(name).sampled_values(12).expect("valid parameters");
        let step = times[1] - times[0];
        let size: f64 = values.iter().map(|v| v.norm()).sum();
        let gain = |omega: f64| -> f64 {
            let terms = values.iter().zip(&times);
            terms
                .map(|(v, t)| v * Complex::from_polar(1.0, -omega * t))
                .sum::<Complex<f64>>()
                .norm()
        };
        let center = match entry.center_frequency {
            Some(CenterFrequency::Value(value)) => value,
            Some(CenterFrequency::Formula("2 pi center")) => TAU * 1.5,
            other => panic!("{name}: {other:?}"),
        };
        // The response is as large on one side of the center as on the other, and falls away.
        let best = gain(center).max(gain(-center));
        for offset in [0.01, 0.3, 1.0, 3.0] {
            for omega in [center + offset, center - offset] {
                let there = gain(omega).max(gain(-omega));
                // The cut of the slow Shannon tails leaves ripples of about a tenth in the band.
                let slack = if name == "shan" { 0.2 } else { 1e-6 };
                assert!(
                    there <= best * (1.0 + slack),
                    "{name} at {omega}: {there} {best}"
                );
            }
        }
        let far = gain(center + 6.0).max(gain(-center - 6.0));
        assert!(far < best / 2.0, "{name}: {far} {best}");
        let Some(moments) = entry.vanishing_moments else {
            continue;
        };
        let moment = |power: usize| -> f64 {
            let terms = values.iter().zip(&times);
            terms
                .map(|(v, t)| v * t.powi(power as i32))
                .sum::<Complex<f64>>()
                .norm()
                / size
        };
        // The range of PyWavelets cuts the tails, which leaves up to 2e-4 here.
        for power in 0..moments {
            let cut = (times[0].abs()).powi(power as i32) * edge(&values) * times[0].abs();
            let limit = cut / (size * step) + 1e-9;
            assert!(
                moment(power) <= limit.max(1e-9) * 10.0,
                "{name} {power}: {:e}",
                moment(power)
            );
        }
    }
}

/// The largest value at the ends of the range.
fn edge(values: &[Complex<f64>]) -> f64 {
    values[0].norm().max(values[values.len() - 1].norm())
}

#[test]
fn listed_formulas_and_ranges_are_those_of_the_response_types() {
    let limits = TimeFrequencyLimits {
        max_samples: 1,
        max_channels: 1,
        max_frequencies: 1,
        max_times: 1,
        max_fft_samples: 1,
        max_wavelet_order: 8,
        max_output_bytes: 1 << 20,
        max_buffer_bytes: 1 << 20,
    };
    let (omega0, bandwidth, order) = (6.0, 2.0, 3);
    let families = [
        (
            WaveletFamily::GeneralizedMorse {
                beta: 24.0,
                gamma: 3.0,
            },
            2.0,
        ),
        (WaveletFamily::Paul { order }, 3.0),
        (WaveletFamily::GaussianDerivative { order }, 3.0_f64.sqrt()),
        (
            WaveletFamily::AnalyticGaussianDerivative { order },
            3.0_f64.sqrt(),
        ),
        (WaveletFamily::MexicanHat, SQRT_2),
        (WaveletFamily::Bump { omega0, bandwidth }, omega0),
        (WaveletFamily::Shannon { omega0, bandwidth }, omega0),
        (
            WaveletFamily::FrequencyBSpline {
                order,
                omega0,
                bandwidth,
            },
            omega0,
        ),
    ];
    for (family, center) in families {
        let entry = wavelet_properties(family.name()).expect("a known name");
        assert_eq!(
            entry.wavelet_type,
            WaveletType::Continuous(ContinuousForm::Response)
        );
        assert_eq!(entry.complex, family.is_analytic(), "{}", entry.name);
        assert!(family.validate(&limits).is_ok());
        let peak = family.peak_angular_frequency().expect("a peak");
        assert!(
            (peak / center - 1.0).abs() < 1e-12,
            "{}: {peak} {center}",
            entry.name
        );
        if let Some(CenterFrequency::Value(value)) = entry.center_frequency {
            assert!((value / peak - 1.0).abs() < 1e-15);
        }
    }
    for omega0 in [0.5, 1.0, 5.0] {
        let family = WaveletFamily::AnalyticMorlet { omega0 };
        let peak = family.peak_angular_frequency().expect("a peak");
        let root = omega0 / (1.0 - (-omega0 * peak).exp());
        assert!(
            peak > omega0 && (peak / root - 1.0).abs() < 1e-9,
            "{peak} {root}"
        );
        assert!(
            wavelet_properties(family.name())
                .expect("a known name")
                .complex
        );
    }
    let gabor = wavelet_properties(Gabor { omega0 }.name()).expect("a known name");
    assert!(gabor.complex);
    // Check that validation rejects these values at or beyond the parameter limits.
    for family in [
        WaveletFamily::AnalyticMorlet { omega0: 0.0 },
        WaveletFamily::GeneralizedMorse {
            beta: 0.0,
            gamma: 3.0,
        },
        WaveletFamily::GeneralizedMorse {
            beta: 3.0,
            gamma: 0.0,
        },
        WaveletFamily::Paul { order: 0 },
        WaveletFamily::Paul { order: 9 },
        WaveletFamily::GaussianDerivative { order: 9 },
        WaveletFamily::AnalyticGaussianDerivative { order: 0 },
        WaveletFamily::Bump {
            omega0: 2.0,
            bandwidth,
        },
        WaveletFamily::Shannon {
            omega0: 1.0,
            bandwidth,
        },
        WaveletFamily::FrequencyBSpline {
            order,
            omega0: 1.0,
            bandwidth,
        },
        WaveletFamily::FrequencyBSpline {
            order: 9,
            omega0,
            bandwidth,
        },
    ] {
        assert!(family.validate(&limits).is_err(), "{family:?}");
    }
    let least = 1e-9;
    assert!(
        WaveletFamily::Bump {
            omega0: 2.0 + least,
            bandwidth
        }
        .validate(&limits)
        .is_ok()
            && WaveletFamily::Shannon {
                omega0: 1.0 + least,
                bandwidth
            }
            .validate(&limits)
            .is_ok()
            && WaveletFamily::Paul { order: 8 }.validate(&limits).is_ok()
    );
}
