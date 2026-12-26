// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of multitaper power spectra through the public `dsplib_spectrum` functions.

use dsplib_spectrum::{
    Detrend, Dpss, MultitaperNormalization, MultitaperOptions, Sampling, Spectrum, multitaper,
    multitaper_with,
};
use dsplib_tapers::{dpss, dpss_sampled};

const RATE: f64 = 1000.0;

/// The tests share taper sets. Building a set is the slowest step.
static STANDARD: std::sync::LazyLock<Dpss> =
    std::sync::LazyLock::new(|| dpss(2048, 4.0, 7).unwrap());
static UNFILTERED: std::sync::LazyLock<Dpss> =
    std::sync::LazyLock::new(|| dpss(2048, 4.0, 9).unwrap());
static OVERLONG: std::sync::LazyLock<Dpss> =
    std::sync::LazyLock::new(|| dpss(1024, 4.0, 12).unwrap());

fn noise(length: usize, seed: u64) -> Vec<f64> {
    let mut state = seed | 1;
    let span = 3.0_f64.sqrt();
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
            span * (2.0 * unit - 1.0)
        })
        .collect()
}

/// The default options with the power scaled as a density per hertz.
fn density() -> MultitaperOptions {
    MultitaperOptions {
        normalization: MultitaperNormalization::Full,
        ..MultitaperOptions::new(RATE)
    }
}

fn tone(frequency: f64, amplitude: f64, length: usize) -> Vec<f64> {
    (0..length)
        .map(|index| {
            amplitude * (2.0 * std::f64::consts::PI * frequency * index as f64 / RATE).cos()
        })
        .collect()
}

#[test]
fn the_tapers_are_orthonormal() {
    // Orthogonal tapers give nearly independent estimates.
    let set = dpss(512, 4.0, 7).unwrap();
    assert_eq!(set.count(), 7);
    for (left, first) in set.tapers().enumerate() {
        for (right, second) in set.tapers().enumerate() {
            let product: f64 = first.iter().zip(second).map(|(a, b)| a * b).sum();
            let expected = if left == right { 1.0 } else { 0.0 };
            assert!(
                (product - expected).abs() < 1e-9,
                "tapers {left} and {right} gave {product}"
            );
        }
    }
}

#[test]
fn the_concentrations_decrease_from_nearly_one() {
    // About 2 NW tapers are well concentrated. The low-bias rule drops the others.
    let set = dpss(512, 4.0, 10).unwrap();
    let values = set.concentrations();
    println!(
        "DPSS_CONCENTRATIONS {}",
        values
            .iter()
            .map(|value| format!("{value:.6}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    assert!(values[0] > 0.9999999);
    for pair in values.windows(2) {
        assert!(pair[0] >= pair[1], "{pair:?} is not descending");
    }
    assert!(values.iter().all(|value| *value <= 1.0 + 1e-12));
    // For NW = 4 six concentrations are near one, the seventh is about 0.94 and
    // the eighth about 0.7 (Percival and Walden). The low-bias threshold of 0.9
    // keeps seven.
    assert!(values[5] > 0.99, "the sixth taper was {}", values[5]);
    assert!(values[6] > 0.9, "the seventh taper was {}", values[6]);
    assert!(values[7] < 0.8, "the eighth taper was {}", values[7]);
    let clearing = values.iter().filter(|value| **value > 0.9).count();
    assert_eq!(clearing, 7, "{clearing} tapers cleared the low-bias rule");
}

#[test]
fn the_taper_signs_follow_a_fixed_convention() {
    let set = dpss(256, 4.0, 6).unwrap();
    for (order, taper) in set.tapers().enumerate() {
        if order.is_multiple_of(2) {
            assert!(
                taper.iter().sum::<f64>() > 0.0,
                "even taper {order} averages negative"
            );
        } else {
            let threshold = (1.0 / 256.0_f64).max(1e-7);
            let lobe = taper
                .iter()
                .find(|value| *value * *value > threshold)
                .unwrap();
            assert!(*lobe > 0.0, "odd taper {order} starts negative");
        }
    }
}

#[test]
fn each_taper_is_symmetric_or_antisymmetric_by_its_order() {
    // The symmetry also shows that the eigenvectors are in the right order.
    let set = dpss(129, 3.5, 5).unwrap();
    for (order, taper) in set.tapers().enumerate() {
        let sign = if order.is_multiple_of(2) { 1.0 } else { -1.0 };
        let worst = taper
            .iter()
            .zip(taper.iter().rev())
            .map(|(front, back)| (front - sign * back).abs())
            .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
            .fold(0.0_f64, f64::max);
        assert!(worst < 1e-9, "taper {order} broke its symmetry by {worst}");
    }
}

#[test]
fn white_noise_has_a_flat_density_at_twice_the_variance_over_the_rate() {
    // As in the Welch tests, the expected one-sided density for unit-variance white noise
    // is about 2 / rate between zero and Nyquist.
    let signal = noise(2048, 24601);
    let spectrum = multitaper_with(&signal, &STANDARD, &density()).unwrap();
    let expected = 2.0 / RATE;
    let mean: f64 = spectrum.power.iter().sum::<f64>() / spectrum.power.len() as f64;
    assert!(
        (mean / expected - 1.0).abs() < 0.03,
        "mean density {mean} against {expected} over {} tapers",
        spectrum.averages
    );
}

#[test]
fn a_density_integrates_to_the_variance() {
    let signal = noise(2048, 777);
    let spectrum = multitaper_with(&signal, &STANDARD, &density()).unwrap();
    let area: f64 = spectrum.power.iter().sum::<f64>() * spectrum.resolution;
    assert!(
        (area - 1.0).abs() < 0.03,
        "the density integrated to {area}"
    );
}

#[test]
fn the_estimate_varies_less_than_the_periodogram() {
    // On the same noise, the multitaper estimate varies less from bin to bin than
    // the periodogram.
    let signal = noise(2048, 31415);
    let mut options = dsplib_spectrum::SpectrumOptions::new(RATE, 2048);
    options.window = dsplib_spectrum::Window::Rectangular;
    let raw = dsplib_spectrum::periodogram(&signal, &options).unwrap();
    let smooth = multitaper_with(&signal, &STANDARD, &MultitaperOptions::new(RATE)).unwrap();

    let scatter = |values: &[f64]| {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let variance = values
            .iter()
            .map(|value| (value - mean) * (value - mean))
            .sum::<f64>()
            / values.len() as f64;
        variance.sqrt() / mean
    };
    let periodogram_scatter = scatter(&raw.power[1..]);
    let multitaper_scatter = scatter(&smooth.power[1..]);
    println!(
        "MULTITAPER_SCATTER periodogram={periodogram_scatter:.3} \
         multitaper={multitaper_scatter:.3}"
    );
    // A periodogram's relative scatter is about one whatever the length.
    // Seven near-independent tapers should cut it by roughly sqrt(7).
    assert!((periodogram_scatter - 1.0).abs() < 0.15);
    assert!(
        multitaper_scatter < periodogram_scatter / 2.0,
        "{multitaper_scatter} against {periodogram_scatter}"
    );
}

#[test]
fn a_tone_keeps_its_frequency_and_power() {
    // The density summed over the concentration band, times the resolution, is the
    // tone's power. The band is 2 NW bins wide.
    let length = 2048;
    let frequency = 120.0;
    let signal = tone(frequency, 2.0, length);
    let options = density();
    let spectrum = multitaper_with(&signal, &STANDARD, &options).unwrap();
    let center = (frequency / spectrum.resolution).round() as usize;
    let half = (options.time_bandwidth.ceil() as usize) + 1;
    let power: f64 = spectrum.power[center - half..=center + half]
        .iter()
        .sum::<f64>()
        * spectrum.resolution;
    assert!(
        (power - 2.0).abs() < 0.02,
        "the band around {frequency} Hz held {power}, not 2.0"
    );
}

#[test]
fn low_bias_drops_the_tapers_below_the_concentration_limit() {
    let signal = noise(1024, 8);
    let mut options = MultitaperOptions::new(RATE);
    options.tapers = Some(12);
    let all = multitaper_with(&signal, &OVERLONG, &options).unwrap();
    options.low_bias = false;
    let unfiltered = multitaper_with(&signal, &OVERLONG, &options).unwrap();
    assert_eq!(unfiltered.averages, 12);

    let qualifying = OVERLONG
        .concentrations()
        .iter()
        .filter(|value| **value > 0.9)
        .count();
    assert_eq!(all.averages, qualifying);
    assert!(qualifying < 12);
}

#[test]
fn adaptive_weighting_lowers_the_floor_beside_a_strong_line() {
    // A line hundreds of times the background leaks through the less concentrated
    // tapers. The adaptive weights lower those tapers and recover the floor.
    let length = 2048;
    let mut signal = noise(length, 606);
    for (index, value) in signal.iter_mut().enumerate() {
        *value += 400.0 * (2.0 * std::f64::consts::PI * 200.0 * index as f64 / RATE).cos();
    }
    let mut options = density();
    options.low_bias = false;
    options.tapers = Some(9);
    let fixed = multitaper_with(&signal, &UNFILTERED, &options).unwrap();
    options.adaptive = true;
    let adapted = multitaper_with(&signal, &UNFILTERED, &options).unwrap();

    // A band well away from the line, where the truth is the noise floor.
    let band = 100..300;
    let floor = 2.0 / RATE;
    let departure = |spectrum: &Spectrum| {
        band.clone().map(|bin| spectrum.power[bin]).sum::<f64>() / band.len() as f64 / floor
    };
    let fixed_floor = departure(&fixed);
    let adapted_floor = departure(&adapted);
    println!("MULTITAPER_ADAPTIVE fixed={fixed_floor:.3} adaptive={adapted_floor:.3}");
    assert!(
        adapted_floor < fixed_floor,
        "adaptive {adapted_floor} did not beat fixed {fixed_floor}"
    );
    // The line keeps at least half its power.
    let center = (200.0 / adapted.resolution).round() as usize;
    assert!(adapted.power[center] > 0.5 * fixed.power[center]);
}

#[test]
fn zero_padding_refines_the_axis_without_changing_the_power() {
    let signal = tone(77.0, 1.0, 1024);
    let mut options = MultitaperOptions::new(RATE);
    options.detrend = Detrend::None;
    let plain = multitaper(&signal, &options).unwrap();
    options.padded_length = Some(4096);
    let padded = multitaper(&signal, &options).unwrap();
    assert_eq!(padded.power.len(), 2049);
    let plain_area: f64 = plain.power.iter().sum::<f64>() * plain.resolution;
    let padded_area: f64 = padded.power.iter().sum::<f64>() * padded.resolution;
    assert!(
        (padded_area / plain_area - 1.0).abs() < 0.01,
        "{plain_area} became {padded_area}"
    );
}

#[test]
fn malformed_requests_are_rejected() {
    assert!(dpss(1, 4.0, 1).is_err());
    assert!(dpss(64, 0.0, 1).is_err());
    assert!(dpss(64, -1.0, 1).is_err());
    // The band edge would sit at or past Nyquist.
    assert!(dpss(64, 32.0, 1).is_err());
    assert!(dpss(64, 4.0, 0).is_err());
    assert!(dpss(64, 4.0, 65).is_err());

    let signal = noise(512, 1);
    let mut options = MultitaperOptions::new(RATE);
    options.rate = 0.0;
    assert!(multitaper(&signal, &options).is_err());
    options.rate = RATE;
    assert!(multitaper(&[], &options).is_err());
    assert!(multitaper(&[f64::INFINITY; 512], &options).is_err());

    let set = dpss(256, 4.0, 3).unwrap();
    assert!(multitaper_with(&signal, &set, &options).is_err());
    options.padded_length = Some(64);
    assert!(multitaper(&signal, &options).is_err());
}

/// `tests/data/multitaper_reference_mne.json`, from
/// `crates/dsplib-spectrum/scripts/make_reference_multitaper.py`.
fn multitaper_reference() -> serde_json::Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/multitaper_reference_mne.json"
    );
    serde_json::from_slice(&std::fs::read(path).expect("read the MNE multitaper reference"))
        .unwrap()
}

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect()
}

#[test]
fn periodic_and_symmetric_tapers_match_reference() {
    let reference = multitaper_reference();
    let mut worst_taper = 0.0_f64;
    for (sampling, name) in [
        (Sampling::Periodic, "periodic"),
        (Sampling::Symmetric, "symmetric"),
    ] {
        let set = dpss_sampled(1000, 4.0, 8, sampling).unwrap();
        let windows: Vec<Vec<f64>> = reference["tapers"][name]["windows"]
            .as_array()
            .unwrap()
            .iter()
            .map(numbers)
            .collect();
        let mut worst = 0.0_f64;
        for (taper, want) in set.tapers().zip(&windows) {
            assert_eq!(taper.len(), want.len());
            for (a, b) in taper.iter().zip(want) {
                assert!(a.is_finite(), "{name}: {a} vs {b}");
                worst = worst.max((a - b).abs());
            }
        }
        let ratios = numbers(&reference["tapers"][name]["ratios"]);
        let ratio_error = set
            .concentrations()
            .iter()
            .zip(&ratios)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst < 1e-9 && ratio_error < 1e-12,
            "{name}: tapers {worst}, concentrations {ratio_error}"
        );
        worst_taper = worst_taper.max(worst);
    }
    println!("MEASURED spectrum_multitaper::dpss_tapers {worst_taper:e}");
}

#[test]
fn spectra_match_reference() {
    let reference = multitaper_reference();
    let rate = reference["rate"].as_f64().unwrap();
    let signal = numbers(&reference["signal"]);
    let mut worst_spectrum = 0.0_f64;
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let settings = &case["settings"];
        let flag = |key: &str, default: bool| settings[key].as_bool().unwrap_or(default);
        let options = MultitaperOptions {
            time_bandwidth: settings["bandwidth"]
                .as_f64()
                .map_or(4.0, |hz| hz * signal.len() as f64 / (2.0 * rate)),
            adaptive: flag("adaptive", false),
            low_bias: flag("low_bias", true),
            detrend: if flag("remove_dc", true) {
                Detrend::Constant
            } else {
                Detrend::None
            },
            normalization: match settings["normalization"].as_str() {
                Some("full") => MultitaperNormalization::Full,
                _ => MultitaperNormalization::Length,
            },
            min_frequency_hz: settings["fmin"].as_f64().unwrap_or(0.0),
            max_frequency_hz: settings["fmax"].as_f64(),
            ..MultitaperOptions::new(rate)
        };
        let spectrum = multitaper(&signal, &options).unwrap();
        let frequencies = numbers(&case["frequencies"]);
        let want = numbers(&case["psd"]);
        assert_eq!(spectrum.frequencies.len(), frequencies.len(), "{name}");
        for (a, b) in spectrum.frequencies.iter().zip(&frequencies) {
            assert!((a - b).abs() < 1e-9, "{name}: frequency {a} against {b}");
        }
        assert_eq!(spectrum.power.len(), want.len(), "{name}");
        let worst = spectrum
            .power
            .iter()
            .zip(&want)
            .map(|(a, b)| if a == b { 0.0 } else { (a - b).abs() / b.abs() })
            .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
            .fold(0.0_f64, f64::max);
        println!("MULTITAPER_ERRORS {name} {worst:e} {:?}", spectrum.adaptive);
        assert!(worst < 1e-9, "{name}: relative error {worst}");
        assert_eq!(
            spectrum.adaptive.is_some(),
            options.adaptive && name != "two_tapers_adaptive",
            "{name}"
        );
        worst_spectrum = worst_spectrum.max(worst);
    }
    println!("MEASURED spectrum_multitaper::multitaper_vs_mne {worst_spectrum:e}");
}

#[test]
fn long_tapers_are_concentrated_and_orthonormal() {
    // Ten seconds at 1000 Hz. A complete eigendecomposition is slow at this length.
    let set = dpss(10_000, 4.0, 7).unwrap();
    assert_eq!(set.count(), 7);
    assert!(set.concentrations()[0] > 0.9999999);
    assert!(set.concentrations()[6] > 0.9);
    // Inverse iteration can lose orthogonality at long lengths.
    for (left, first) in set.tapers().enumerate() {
        for (right, second) in set.tapers().enumerate() {
            let product: f64 = first.iter().zip(second).map(|(a, b)| a * b).sum();
            let expected = if left == right { 1.0 } else { 0.0 };
            assert!(
                (product - expected).abs() < 1e-9,
                "tapers {left} and {right} gave {product}"
            );
        }
    }
}
