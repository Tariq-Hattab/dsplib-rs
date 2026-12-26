// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Welch segment spectra and nonfinite sample handling against SciPy and MNE.

use dsplib_core::WorkerPool;
use dsplib_spectrum::{
    Average, Detrend, Planar, Scaling, Sides, SpectrumOptions, WelchPlan, Window, welch_channels,
};

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (a, b) in got.iter().zip(want) {
        assert!((a - b).abs() <= 1e-12 * scale, "{what}: {a} vs {b}");
    }
}

#[test]
fn segments_and_transforms_match_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/welch_segments_reference.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    assert_eq!(reference["mne_version"], "1.11.0");
    let signal = numbers(&reference["signal"]);
    let cases = reference["cases"].as_array().unwrap();
    for case in cases {
        let what = format!(
            "{} {} {} {}",
            case["source"], case["scaling"], case["sides"], case["padded_length"]
        );
        let options = SpectrumOptions {
            window: Window::Hamming,
            detrend: Detrend::Constant,
            overlap: reference["overlap"].as_u64().unwrap() as usize,
            scaling: serde_json::from_value(case["scaling"].clone()).unwrap(),
            padded_length: Some(case["padded_length"].as_u64().unwrap() as usize),
            sides: serde_json::from_value::<Sides>(case["sides"].clone()).unwrap(),
            frequency_range: serde_json::from_value(case["frequency_range"].clone()).unwrap(),
            ..SpectrumOptions::new(
                reference["rate"].as_f64().unwrap(),
                reference["segment"].as_u64().unwrap() as usize,
            )
        };
        let plan = WelchPlan::new(&options).unwrap();
        let power = plan.segments(&signal).unwrap();
        close(&power.frequencies, &numbers(&case["frequencies"]), &what);
        if !case["times"].is_null() {
            close(&power.times, &numbers(&case["times"]), &what);
        }
        close(&power.values, &numbers(&case["power"]), &what);
        let transforms = plan.segment_transforms(&signal).unwrap();
        assert_eq!(transforms.frequencies, power.frequencies, "{what}");
        let flat: Vec<f64> = transforms
            .values
            .iter()
            .flat_map(|value| [value.re, value.im])
            .collect();
        let want: Vec<f64> = case["complex"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(numbers)
            .collect();
        close(&flat, &want, &format!("{what} complex"));
    }
    assert_eq!(cases.len(), 10);
}

#[test]
fn gaps_and_bad_channels_match_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/welch_gaps_reference.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the reference")).unwrap();
    assert_eq!(reference["mne_version"], "1.11.0");
    // NaN and infinity are stored as null. `infinite` lists the infinite samples.
    let nullable = |value: &serde_json::Value| -> Vec<f64> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap_or(f64::NAN))
            .collect()
    };
    let channels = reference["channels"].as_u64().unwrap() as usize;
    let cases = reference["cases"].as_array().unwrap();
    for case in cases {
        let what = format!("{} {}", case["name"], case["average"]);
        let options = SpectrumOptions {
            window: Window::Hamming,
            detrend: Detrend::Constant,
            overlap: reference["overlap"].as_u64().unwrap() as usize,
            average: match case["average"].as_str().unwrap() {
                "mean" => Average::Mean,
                _ => Average::Median,
            },
            ..SpectrumOptions::new(
                reference["rate"].as_f64().unwrap(),
                reference["segment"].as_u64().unwrap() as usize,
            )
        };
        let mut signal = nullable(&case["signal"]);
        let frames = signal.len() / channels;
        for at in case["infinite"].as_array().unwrap() {
            let at = numbers(at);
            signal[at[0] as usize * frames + at[1] as usize] = f64::INFINITY;
        }
        let input = Planar::new(&signal, channels).unwrap();
        let spectra = welch_channels(input, &options).unwrap();
        // The same bits at every worker count.
        let bits = |spectra: &[dsplib_spectrum::Spectrum]| -> Vec<u64> {
            spectra
                .iter()
                .flat_map(|spectrum| spectrum.power.iter().map(|value| value.to_bits()))
                .collect()
        };
        for workers in [1, 2, 3, 7, 10] {
            let again = WorkerPool::new(Some(workers))
                .unwrap()
                .install(|| welch_channels(input, &options))
                .unwrap();
            assert_eq!(bits(&again), bits(&spectra), "{what}, {workers} workers");
        }
        let want = nullable(&case["power"]);
        let bins = want.len() / channels;
        for (channel, spectrum) in spectra.iter().enumerate() {
            close(
                &spectrum.frequencies,
                &nullable(&case["frequencies"]),
                &what,
            );
            let expected = &want[channel * bins..][..bins];
            if expected.iter().all(|value| value.is_nan()) {
                assert!(spectrum.power.iter().all(|value| value.is_nan()), "{what}");
            } else {
                close(
                    &spectrum.power,
                    expected,
                    &format!("{what} channel {channel}"),
                );
            }
        }
    }
    assert_eq!(cases.len(), 8);
}

#[test]
fn shared_gaps_restart_the_segment_grid_for_each_run() {
    let options = SpectrumOptions {
        overlap: 0,
        detrend: Detrend::None,
        ..SpectrumOptions::new(1.0, 4)
    };
    let mut signal = [1.0; 18];
    signal[4] = f64::NAN;
    signal[13] = f64::NAN;
    // The last sample belongs to a full segment only after the split.
    signal[8] = f64::INFINITY;
    let spectra = welch_channels(Planar::new(&signal, 2).unwrap(), &options).unwrap();
    assert_eq!(spectra[0].averages, 0);
    assert!(spectra[0].power.iter().all(|value| value.is_nan()));
    assert_eq!(spectra[1].averages, 2);
    assert!(spectra[1].power.iter().all(|value| value.is_finite()));
}

#[test]
fn shared_runs_ignore_nonfinite_samples_past_the_last_complete_segment() {
    for average in [Average::Mean, Average::Median] {
        let options = SpectrumOptions {
            average,
            overlap: 2,
            detrend: Detrend::None,
            ..SpectrumOptions::new(1.0, 4)
        };
        let mut signal = [1.0; 13];
        signal[7] = f64::NAN;
        signal[6] = f64::INFINITY;
        signal[12] = f64::NEG_INFINITY;
        let spectra = welch_channels(Planar::new(&signal, 1).unwrap(), &options).unwrap();
        let want = WelchPlan::new(&options)
            .unwrap()
            .spectrum(&[1.0; 4])
            .unwrap();
        assert_eq!(spectra[0].averages, 3);
        close(&spectra[0].power, &want.power, "two unused tails");
    }
}

#[test]
fn weighting_large_finite_powers_does_not_overflow() {
    let options = SpectrumOptions {
        overlap: 0,
        detrend: Detrend::None,
        ..SpectrumOptions::new(1.0, 4)
    };
    let mut signal = [5e153; 7];
    signal[4] = f64::NAN;
    signal[5..].fill(2e153);
    // Periodic Hann tapers of lengths four and two have squared sums of
    // weights 4 and 1, and sums of squared weights 1.5 and 1.
    let full = 1e308 / 1.5;
    for (length, dc) in [(4, full), (7, full * (2.0 / 3.0) + 4e306 / 3.0)] {
        let input = Planar::new(&signal[..length], 1).unwrap();
        let spectra = welch_channels(input, &options).unwrap();
        assert!(spectra[0].power.iter().all(|value| value.is_finite()));
        close(&spectra[0].power[..1], &[dc], "weighted DC power");
    }
}

#[test]
fn large_segment_powers_keep_finite_means_and_medians() {
    let mut options = SpectrumOptions {
        overlap: 0,
        detrend: Detrend::None,
        ..SpectrumOptions::new(1.0, 4)
    };
    let plan = WelchPlan::new(&options).unwrap();
    // Three finite powers overflow their sum. A fourth segment changes the mean.
    let mut signal = [5e153; 16];
    signal[12..].fill(0.0);
    let estimate = plan.spectrum(&signal).unwrap();
    close(&estimate.power[..1], &[5e307], "mean DC power");
    let mut stream = plan.stream().unwrap();
    for chunk in signal.chunks(3) {
        stream.add(chunk).unwrap();
    }
    assert_eq!(stream.finish().unwrap(), estimate);

    // The DC amplitude squared overflows before the Hann density scale of 2/3.
    let dc = 1.4e154 * (1.4e154 / 1.5);
    let segments = plan.segments(&[7e153; 8]).unwrap();
    close(&segments.values[..2], &[dc, dc], "scaled segment DC power");
    options.average = Average::Median;
    let median = WelchPlan::new(&options)
        .unwrap()
        .spectrum(&[7e153; 8])
        .unwrap();
    close(&median.power[..1], &[dc], "median DC power");
    assert!(plan.spectrum(&[9e153; 4]).is_err());
}

#[test]
fn failed_trend_fit_prevents_finishing_a_partial_stream() {
    let options = SpectrumOptions {
        detrend: Detrend::Linear,
        ..SpectrumOptions::new(1.0, 1)
    };
    let plan = WelchPlan::new(&options).unwrap();
    let mut stream = plan.stream().unwrap();
    assert!(stream.add(&[1.0]).is_err());
    assert!(stream.add(&[]).is_err());
    assert!(stream.finish().is_err());
}

#[test]
fn extreme_taper_magnitudes_preserve_power_and_bandwidth() {
    for scaling in [Scaling::Density, Scaling::Spectrum] {
        let options = SpectrumOptions {
            scaling,
            detrend: Detrend::None,
            ..SpectrumOptions::new(1.0, 4)
        };
        let signal = [1.0, 2.0, 3.0, 4.0];
        let ordinary = WelchPlan::with_taper(&options, vec![1.0; 4]).unwrap();
        for magnitude in [1e200, 1e-200] {
            let plan = WelchPlan::with_taper(&options, vec![magnitude; 4]).unwrap();
            let estimate = plan.spectrum(&signal).unwrap();
            assert_eq!(estimate.noise_bandwidth, 0.25);
            assert_eq!(estimate, ordinary.spectrum(&signal).unwrap());
            assert_eq!(
                plan.segment_transforms(&signal).unwrap(),
                ordinary.segment_transforms(&signal).unwrap()
            );
        }
        assert!(WelchPlan::with_taper(&options, vec![1.0, 3.0, -5.0, 1.0]).is_err());
    }
}
