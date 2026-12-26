// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Morlet, multitaper and Stockwell transforms of epochs and their cross-spectral
//! densities against MNE.

use num_complex::Complex;
use serde_json::Value;

use dsplib_time_frequency::{
    EpochTransformOptions, StockwellOptions, epoch_transform_morlet, epoch_transform_multitaper,
    epoch_transform_stockwell,
};
use dsplib_wavelets::morlet;

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn pairs(value: &Value) -> Vec<Complex<f64>> {
    floats(value)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Complex::new(pair[0], pair[1]))
        .collect()
}

/// The largest difference over the largest reference magnitude.
fn worst(ours: &[Complex<f64>], theirs: &[Complex<f64>]) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    let scale = theirs.iter().map(|v| v.norm()).fold(0.0, f64::max);
    let error = ours
        .iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).norm())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0, f64::max);
    error / scale
}

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/epoch_transform_reference_mne.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the MNE reference")).unwrap();
    assert_eq!(reference["mne_version"], "1.11.0");
    reference
}

#[test]
fn morlet_wavelets_match_reference() {
    let reference = reference();
    let sample_rate_hz = reference["sample_rate_hz"].as_f64().unwrap();
    let freqs = floats(&reference["freqs"]);
    let mut largest = 0.0_f64;
    for case in reference["wavelets"].as_array().unwrap() {
        let ours = morlet(
            sample_rate_hz,
            &freqs,
            &floats(&case["n_cycles"]),
            case["sigma"].as_f64(),
            case["zero_mean"].as_bool().unwrap(),
        )
        .unwrap();
        for (ours, theirs) in ours.iter().zip(case["wavelets"].as_array().unwrap()) {
            largest = largest.max(worst(ours, &pairs(theirs)));
        }
    }
    println!("MORLET worst={largest:.3e}");
    // Measured 4.5e-16.
    assert!(largest < 1e-14, "{largest}");
}

#[test]
fn every_output_of_both_methods_matches_reference() {
    let reference = reference();
    let shape: Vec<usize> = reference["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let data = floats(&reference["data"]);
    let mut largest = 0.0_f64;
    for case in reference["tfr"].as_array().unwrap() {
        let options: EpochTransformOptions =
            serde_json::from_value(case["options"].clone()).unwrap();
        let what = format!("{} {:?}", case["method"], options.output);
        let ours = if case["method"] == "morlet" {
            epoch_transform_morlet(&data, shape[0], shape[1], &options).unwrap()
        } else {
            epoch_transform_multitaper(
                &data,
                shape[0],
                shape[1],
                &options,
                case["time_bandwidth"].as_f64().unwrap(),
            )
            .unwrap()
        };
        let theirs_shape: Vec<usize> = case["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(ours.shape, theirs_shape, "{what}: shape");
        let error = worst(&ours.values, &pairs(&case["values"]));
        println!("TFR {what} use_fft={} worst={error:.3e}", options.use_fft);
        largest = largest.max(error);
        if !case["weights"].is_null() {
            let theirs = floats(&case["weights"]);
            let weights = ours.weights.as_ref().unwrap();
            assert_eq!(weights.len(), theirs.len(), "{what}: weights");
            for (a, b) in weights.iter().zip(&theirs) {
                // Measured 2e-13. SciPy, which the reference uses, computes the taper
                // concentrations with a different algorithm.
                assert!((a - b).abs() < 1e-11, "{what}: weight {a} against {b}");
            }
        }
    }
    println!("TFR worst={largest:.3e}");
    // Measured 2.0e-13, on a multitaper phase.
    assert!(largest < 1e-11, "{largest}");
}

#[test]
fn stockwell_matches_reference() {
    let reference = reference();
    let shape: Vec<usize> = reference["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let data = floats(&reference["data"]);
    let mut largest = 0.0_f64;
    for case in reference["stockwell"].as_array().unwrap() {
        let options: StockwellOptions = serde_json::from_value(case["options"].clone()).unwrap();
        let ours = epoch_transform_stockwell(&data, shape[0], shape[1], &options).unwrap();
        let theirs_shape: Vec<usize> = case["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(ours.shape.to_vec(), theirs_shape, "{options:?}");
        assert_eq!(ours.freqs, floats(&case["freqs"]), "{options:?}: freqs");
        let compare = |ours: &[f64], theirs: &[f64]| {
            let scale = theirs.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            ours.iter()
                .zip(theirs)
                .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
                / scale
        };
        largest = largest.max(compare(&ours.power, &floats(&case["power"])));
        assert_eq!(ours.itc.is_some(), !case["itc"].is_null());
        if let Some(itc) = &ours.itc {
            largest = largest.max(compare(itc, &floats(&case["itc"])));
        }
    }
    println!("STOCKWELL worst={largest:.3e}");
    // Measured 2.3e-14.
    assert!(largest < 1e-12, "{largest}");
}

#[test]
fn the_cross_spectral_densities_match_reference() {
    use dsplib_spectrum::{
        CrossSpectralMatrixMorletOptions, CrossSpectralMatrixOptions,
        cross_spectral_matrix_fourier, cross_spectral_matrix_morlet,
        cross_spectral_matrix_multitaper,
    };
    let reference = reference();
    let shape: Vec<usize> = reference["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let data = floats(&reference["data"]);
    let mut largest = 0.0_f64;
    for case in reference["csd"].as_array().unwrap() {
        let method = case["method"].as_str().unwrap();
        let ours = match method {
            "fourier" => {
                let options: CrossSpectralMatrixOptions =
                    serde_json::from_value(case["options"].clone()).unwrap();
                cross_spectral_matrix_fourier(&data, shape[0], shape[1], &options).unwrap()
            }
            "multitaper" => {
                let options: CrossSpectralMatrixOptions =
                    serde_json::from_value(case["options"].clone()).unwrap();
                cross_spectral_matrix_multitaper(
                    &data,
                    shape[0],
                    shape[1],
                    &options,
                    case["bandwidth"].as_f64(),
                    case["low_bias"].as_bool().unwrap(),
                )
                .unwrap()
            }
            _ => {
                let options: CrossSpectralMatrixMorletOptions =
                    serde_json::from_value(case["options"].clone()).unwrap();
                cross_spectral_matrix_morlet(&data, shape[0], shape[1], &options).unwrap()
            }
        };
        let frequencies = floats(&case["frequencies"]);
        assert_eq!(ours.frequencies.len(), frequencies.len(), "{method}");
        for (a, b) in ours.frequencies.iter().zip(&frequencies) {
            assert!(
                (a - b).abs() <= 1e-12 * b.abs(),
                "{method}: {a} against {b}"
            );
        }
        let error = worst(&ours.data, &pairs(&case["data"]));
        println!("CSD_ARRAY {method} worst={error:.3e}");
        largest = largest.max(error);
    }
    // Measured 2.4e-15.
    assert!(largest < 1e-13, "{largest}");
    let none = CrossSpectralMatrixOptions {
        sample_rate_hz: 100.0,
        fmin: 70.0,
        fmax: None,
        n_fft: None,
    };
    assert!(cross_spectral_matrix_fourier(&data, shape[0], shape[1], &none).is_err());
}

#[test]
fn invalid_requests_are_rejected() {
    let data = vec![0.5; 2 * 40];
    let above = EpochTransformOptions::new(100.0, vec![60.0]);
    assert!(epoch_transform_morlet(&data, 2, 1, &above).is_err());
    let long = EpochTransformOptions::new(100.0, vec![2.0]);
    assert!(epoch_transform_morlet(&data, 2, 1, &long).is_err());
    let narrow = EpochTransformOptions {
        n_cycles: vec![2.0],
        ..EpochTransformOptions::new(100.0, vec![10.0])
    };
    assert!(epoch_transform_multitaper(&data, 2, 1, &narrow, 1.5).is_err());
    assert!(morlet(100.0, &[0.0], &[7.0], None, true).is_err());
    assert!(morlet(100.0, &[5.0, 6.0, 7.0], &[7.0, 3.0], None, true).is_err());
}

#[test]
fn epoch_and_taper_sizes_are_checked_before_allocation() {
    use dsplib_time_frequency::dpss_wavelets;

    let options = EpochTransformOptions::new(100.0, vec![10.0]);
    assert!(epoch_transform_morlet(&[0.0], usize::MAX, 2, &options).is_err());
    let stockwell = StockwellOptions::new(100.0);
    assert!(epoch_transform_stockwell(&[0.0], usize::MAX, 2, &stockwell).is_err());
    for bandwidth in [f64::INFINITY, f64::MAX] {
        assert!(dpss_wavelets(100.0, &[10.0], &[7.0], bandwidth, true).is_err());
    }
    assert!(dpss_wavelets(100.0, &[10.0], &[f64::MAX], 4.0, true).is_err());
    assert!(dpss_wavelets(0.0, &[10.0], &[7.0], 4.0, true).is_err());
}

#[test]
fn stockwell_rejects_invalid_windows_rates_and_lengths() {
    let run = |options: &StockwellOptions| epoch_transform_stockwell(&[1.0; 16], 1, 1, options);
    let mut options = StockwellOptions::new(100.0);
    for bad in [0.0, -1.0, f64::INFINITY, f64::NAN] {
        assert!(run(&StockwellOptions::new(bad)).is_err());
        options.width = bad;
        assert!(run(&options).is_err());
    }
    options.width = 1.0;
    options.n_fft = Some(usize::MAX);
    assert!(run(&options).is_err());
}

#[test]
fn oversized_wavelets_are_rejected_before_construction() {
    let options = EpochTransformOptions::new(100.0, vec![f64::MIN_POSITIVE]);
    for result in [
        epoch_transform_morlet(&[0.0], 1, 1, &options),
        epoch_transform_multitaper(&[0.0], 1, 1, &options, 4.0),
    ] {
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("longer than the signal")
        );
    }
}

#[test]
fn multitaper_rejects_nonfinite_carrier_phase() {
    use dsplib_time_frequency::dpss_wavelets;

    // The window fits in 14 samples but the angular frequency overflows.
    assert!(dpss_wavelets(1e308, &[5e307], &[7.0], 4.0, true).is_err());
}

#[test]
fn morlet_rejects_invalid_parameters_and_unrepresentable_lengths() {
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(morlet(bad, &[5.0], &[7.0], None, true).is_err());
        assert!(morlet(100.0, &[bad], &[7.0], None, true).is_err());
        assert!(morlet(100.0, &[5.0], &[bad], None, true).is_err());
        assert!(morlet(100.0, &[5.0], &[7.0], Some(bad), true).is_err());
    }
    assert!(morlet(100.0, &[5.0], &[f64::MAX], None, true).is_err());
    assert!(morlet(100.0, &[5.0], &[1e-20], None, true).is_err());
}
