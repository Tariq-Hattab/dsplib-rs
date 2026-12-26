// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Individual and group spectral fits and error metrics against FOOOF 1.1.1.

use serde_json::Value;

use dsplib_spectrum::{
    PeakParams, PeakThreshold, SpectralParamOptions, fit_spectra, fit_spectrum,
    gaussian_fwhm_from_std, gaussian_std_from_fwhm, interpolate_spectrum, knee_frequency,
    peaks_in_band, pointwise_error, time_constant_from_knee, trim_spectrum,
};

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn rows(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().flat_map(floats).collect()
}

/// The largest difference relative to the larger of one and the reference.
fn worst(ours: &[f64], theirs: &[f64]) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    ours.iter()
        .zip(theirs)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs() / b.abs().max(1.0)))
}

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/specparam_options_reference_fooof.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the FOOOF reference")).unwrap();
    assert_eq!(reference["fooof_version"], "1.1.1");
    reference
}

#[test]
fn every_setting_and_error_metric_matches_reference() {
    let reference = reference();
    let frequencies = floats(&reference["frequencies"]);
    let range = floats(&reference["freq_range"]);
    let spectra: Vec<Vec<f64>> = reference["spectra"]
        .as_array()
        .unwrap()
        .iter()
        .map(floats)
        .collect();
    let mut largest = 0.0_f64;
    for case in reference["cases"].as_array().unwrap() {
        let options: SpectralParamOptions =
            serde_json::from_value(case["options"].clone()).unwrap();
        for (number, (power, want)) in spectra
            .iter()
            .zip(case["fits"].as_array().unwrap())
            .enumerate()
        {
            let what = format!("{} spectrum {number}", case["options"]);
            let fit = fit_spectrum(&frequencies, power, Some((range[0], range[1])), &options)
                .unwrap_or_else(|error| panic!("{what}: {error}"));
            let gaussians: Vec<f64> = fit
                .gaussians
                .iter()
                .flat_map(|g| [g.center_hz, g.height, g.std_hz])
                .collect();
            let theirs = rows(&want["gaussians"]);
            assert_eq!(gaussians.len(), theirs.len(), "{what}: Gaussian count");
            let error = worst(&fit.aperiodic, &floats(&want["aperiodic"]))
                .max(worst(&gaussians, &theirs))
                .max(worst(
                    &[fit.r_squared, fit.error],
                    &[
                        want["r_squared"].as_f64().unwrap(),
                        want["error"].as_f64().unwrap(),
                    ],
                ));
            if error > 1e-6 {
                println!("SPECPARAM_OPTIONS {what}: {error:.3e}");
            }
            largest = largest.max(error);
        }
    }
    println!("SPECPARAM_OPTIONS worst={largest:.3e}");
    // The knee of the bounded knee fit is poorly determined, which sets the
    // tolerance.
    assert!(largest < 1e-3, "{largest}");
}

#[test]
fn the_group_fit_matches_reference() {
    let reference = reference();
    let frequencies = floats(&reference["frequencies"]);
    let range = floats(&reference["freq_range"]);
    let spectra: Vec<Vec<f64>> = reference["spectra"]
        .as_array()
        .unwrap()
        .iter()
        .map(floats)
        .collect();
    let views: Vec<&[f64]> = spectra.iter().map(Vec::as_slice).collect();
    let options = SpectralParamOptions::new();
    let fits = fit_spectra(&frequencies, &views, Some((range[0], range[1])), &options).unwrap();
    assert_eq!(fits.len(), 4);
    let mut largest = 0.0_f64;
    for ((fit, want), power) in fits
        .iter()
        .zip(reference["group"].as_array().unwrap())
        .zip(&spectra)
    {
        let fit = fit.as_ref().unwrap();
        // The group fit is the single fit, bit for bit.
        let single =
            fit_spectrum(&frequencies, power, Some((range[0], range[1])), &options).unwrap();
        assert_eq!(fit, &single);
        let gaussians: Vec<f64> = fit
            .gaussians
            .iter()
            .flat_map(|g| [g.center_hz, g.height, g.std_hz])
            .collect();
        largest = largest
            .max(worst(&fit.aperiodic, &floats(&want["aperiodic"])))
            .max(worst(&gaussians, &rows(&want["gaussians"])))
            .max(worst(
                &[fit.r_squared, fit.error],
                &[
                    want["r_squared"].as_f64().unwrap(),
                    want["error"].as_f64().unwrap(),
                ],
            ));
    }
    println!("SPECPARAM_GROUP worst={largest:.3e}");
    assert!(largest < 1e-6, "{largest}");
    // A spectrum that cannot be fitted keeps its error and the others still fit.
    let bad = vec![-1.0; frequencies.len()];
    let mixed = fit_spectra(
        &frequencies,
        &[spectra[0].as_slice(), bad.as_slice()],
        None,
        &options,
    )
    .unwrap();
    assert!(mixed[0].is_ok() && mixed[1].is_err());
}

#[test]
fn the_utilities_match_reference() {
    let reference = reference();
    let utilities = &reference["utilities"];
    let peaks: Vec<PeakParams> = utilities["peaks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            let row = floats(row);
            PeakParams {
                center_hz: row[0],
                height: row[1],
                bandwidth_hz: row[2],
            }
        })
        .collect();
    for case in utilities["bands"].as_array().unwrap() {
        let band = floats(&case["band"]);
        let threshold = case["threshold"].as_f64().map(|level| {
            if case["thresh_param"] == "BW" {
                PeakThreshold::Bandwidth(level)
            } else {
                PeakThreshold::Power(level)
            }
        });
        let found = peaks_in_band(
            &peaks,
            (band[0], band[1]),
            case["select_highest"].as_bool().unwrap(),
            threshold,
        );
        let ours: Vec<f64> = found
            .iter()
            .flat_map(|p| [p.center_hz, p.height, p.bandwidth_hz])
            .collect();
        assert_eq!(ours, rows(&case["peaks"]), "{case}");
    }
    let error = pointwise_error(
        &floats(&utilities["model"]),
        &floats(&utilities["log_power"]),
    )
    .unwrap();
    assert_eq!(error, floats(&utilities["pointwise_error"]));
    let close = |a: f64, key: &str| {
        let b = utilities[key].as_f64().unwrap();
        assert!(
            (a - b).abs() <= 4.0 * f64::EPSILON * b.abs(),
            "{key}: {a} against {b}"
        );
    };
    close(knee_frequency(120.0, 1.7), "knee_frequency");
    close(time_constant_from_knee(12.5), "time_constant");
    close(gaussian_fwhm_from_std(1.3), "fwhm");
    close(gaussian_std_from_fwhm(4.2), "gauss_std");
    let frequencies = floats(&reference["frequencies"]);
    let power = floats(&reference["spectra"][0]);
    let (trim_freqs, trim_power) = trim_spectrum(&frequencies, &power, (3.0, 30.0)).unwrap();
    assert_eq!(trim_freqs, floats(&utilities["trim_freqs"]));
    assert_eq!(trim_power, floats(&utilities["trim_power"]));
    let interpolated = interpolate_spectrum(&frequencies, &power, (18.0, 22.0), 3).unwrap();
    let theirs = floats(&utilities["interpolated"]);
    for (a, b) in interpolated.iter().zip(&theirs) {
        assert!(
            (a - b).abs() <= 1e-12 * b.abs(),
            "interpolated {a} against {b}"
        );
    }
    assert!(interpolate_spectrum(&frequencies, &power, (900.0, 901.0), 3).is_err());
}
