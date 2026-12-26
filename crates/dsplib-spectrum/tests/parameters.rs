// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of `spectrum::fooof` that use only the public API.

use dsplib_spectrum::{
    AperiodicMode, SpectralParamOptions, aperiodic_value, fit_spectrum, gaussian,
};

fn line_options() -> SpectralParamOptions {
    SpectralParamOptions {
        peak_width_limits: (0.2, 12.0),
        ..SpectralParamOptions::new()
    }
}

#[test]
fn a_zero_frequency_is_skipped_and_freq_range_trims() {
    // A 0.2 Hz grid that starts at zero.
    let frequencies: Vec<f64> = (0..1000).map(|bin| 0.2 * bin as f64).collect();
    let power: Vec<f64> = frequencies
        .iter()
        .map(|&f| {
            if f == 0.0 {
                1.0
            } else {
                10f64.powf(1.0 - 1.2 * f.log10())
            }
        })
        .collect();
    let fit = fit_spectrum(&frequencies, &power, None, &line_options()).unwrap();
    assert!(
        (fit.frequencies[0] - 0.2).abs() < 1e-12,
        "{}",
        fit.frequencies[0]
    );
    let trimmed = fit_spectrum(&frequencies, &power, Some((1.0, 100.0)), &line_options()).unwrap();
    assert!((trimmed.frequencies[0] - 1.0).abs() < 1e-9);
    assert!(*trimmed.frequencies.last().unwrap() <= 100.0);
}

#[test]
fn the_public_helpers_reject_malformed_parameters() {
    assert!(aperiodic_value(10.0, &[1.0], AperiodicMode::Fixed).is_err());
    assert!(aperiodic_value(10.0, &[1.0, 2.0], AperiodicMode::Knee).is_err());
    assert_eq!(
        aperiodic_value(10.0, &[1.0, 2.0], AperiodicMode::Fixed).unwrap(),
        1.0 - 2.0
    );
    assert!(gaussian(10.0, 10.0, 1.0, 0.0).is_err());
    assert!(gaussian(10.0, 10.0, 1.0, f64::NAN).is_err());
    assert_eq!(gaussian(10.0, 10.0, 2.5, 1.0).unwrap(), 2.5);
}

/// Relative cost tolerance for the peak fit. Other criteria can also stop the fit.
const PEAK_COST_TOLERANCE: f64 = 1e-8;
/// Relative cost tolerance for the background fit.
const BACKGROUND_COST_TOLERANCE: f64 = 1.490_116_119_384_765_6e-8;

/// Columns of the Jacobian of a sum of Gaussians, `[center, height, std]` each.
fn gaussian_jacobian(frequencies: &[f64], peaks: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let mut columns = Vec::with_capacity(3 * peaks.len());
    for peak in peaks {
        let (center, height, std) = (peak[0], peak[1], peak[2]);
        let shape: Vec<f64> = frequencies
            .iter()
            .map(|f| (-(f - center).powi(2) / (2.0 * std * std)).exp())
            .collect();
        let along = |power: i32, scale: f64| -> Vec<f64> {
            frequencies
                .iter()
                .zip(&shape)
                .map(|(f, e)| height * e * (f - center).powi(power) / scale)
                .collect()
        };
        columns.push(along(1, std * std));
        columns.push(shape.clone());
        columns.push(along(2, std.powi(3)));
    }
    columns
}

/// Columns of the Jacobian of the aperiodic model.
fn aperiodic_jacobian(frequencies: &[f64], params: &[f64], mode: AperiodicMode) -> Vec<Vec<f64>> {
    let ones = vec![1.0; frequencies.len()];
    match mode {
        AperiodicMode::Knee => {
            let (knee, exponent) = (params[1], params[2]);
            let denominator = |f: f64| (knee + f.powf(exponent)) * std::f64::consts::LN_10;
            vec![
                ones,
                frequencies.iter().map(|&f| -1.0 / denominator(f)).collect(),
                frequencies
                    .iter()
                    .map(|&f| -f.powf(exponent) * f.ln() / denominator(f))
                    .collect(),
            ]
        }
        _ => vec![ones, frequencies.iter().map(|f| -f.log10()).collect()],
    }
}

/// `J'J` of Jacobian columns `a` against columns `b`, as rows.
fn cross(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .map(|left| {
            b.iter()
                .map(|right| left.iter().zip(right).map(|(x, y)| x * y).sum())
                .collect()
        })
        .collect()
}

/// `A^-1 B` by Gauss-Jordan elimination with partial pivoting. `A` and `B` are
/// rows, and the result is rows.
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let n = a.len();
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&i, &j| a[i][column].abs().total_cmp(&a[j][column].abs()))
            .expect("a pivot row");
        a.swap(column, pivot);
        b.swap(column, pivot);
        let scale = a[column][column];
        assert!(scale != 0.0, "the normal matrix is singular");
        for value in a[column].iter_mut() {
            *value /= scale;
        }
        for value in b[column].iter_mut() {
            *value /= scale;
        }
        let (pivot_a, pivot_b) = (a[column].clone(), b[column].clone());
        for (row, (a_row, b_row)) in a.iter_mut().zip(b.iter_mut()).enumerate() {
            if row == column {
                continue;
            }
            let factor = a_row[column];
            for (value, p) in a_row.iter_mut().zip(&pivot_a) {
                *value -= factor * p;
            }
            for (value, p) in b_row.iter_mut().zip(&pivot_b) {
                *value -= factor * p;
            }
        }
    }
    b
}

fn identity(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
        .collect()
}

/// Test limits for differences between the fits. A small change in cost
/// between iterations does not bound the distance to an optimum.
struct Bounds {
    aperiodic: Vec<f64>,
    gaussians: Vec<f64>,
    r_squared: f64,
    error: f64,
}

/// Estimates a comparison limit under a local quadratic model. Assume a cost uncertainty
/// of `t F` for tolerance `t` and residual sum of squares `F`. With Jacobian `J`, allow
/// `sqrt(t F [(J'J)^-1]_ii)` for parameter `i` in each fit and twice that for the pair.
fn bounds(
    frequencies: &[f64],
    log_power: &[f64],
    mode: AperiodicMode,
    robust: &[f64],
    aperiodic: &[f64],
    peaks: &[Vec<f64>],
) -> Bounds {
    let gaussians_at = |f: f64| -> f64 {
        peaks
            .iter()
            .map(|p| gaussian(f, p[0], p[1], p[2]).expect("a positive width"))
            .sum()
    };
    let background_at =
        |f: f64, params: &[f64]| aperiodic_value(f, params, mode).expect("the parameter count");
    let peak_columns = gaussian_jacobian(frequencies, peaks);
    let mut gaussians = Vec::new();
    if !peaks.is_empty() {
        let cost: f64 = frequencies
            .iter()
            .zip(log_power)
            .map(|(&f, &y)| (y - background_at(f, robust) - gaussians_at(f)).powi(2))
            .sum();
        let covariance = solve(
            cross(&peak_columns, &peak_columns),
            identity(peak_columns.len()),
        );
        gaussians = (0..peak_columns.len())
            .map(|k| 2.0 * PEAK_COST_TOLERANCE.sqrt() * (cost * covariance[k][k]).sqrt())
            .collect();
    }
    let background_columns = aperiodic_jacobian(frequencies, aperiodic, mode);
    let count = background_columns.len();
    let cost: f64 = frequencies
        .iter()
        .zip(log_power)
        .map(|(&f, &y)| (y - gaussians_at(f) - background_at(f, aperiodic)).powi(2))
        .sum();
    let right: Vec<Vec<f64>> = identity(count)
        .into_iter()
        .zip(cross(&background_columns, &peak_columns))
        .map(|(mut row, coupling)| {
            row.extend(coupling);
            row
        })
        .collect();
    let solved = solve(cross(&background_columns, &background_columns), right);
    let aperiodic_bounds: Vec<f64> = (0..count)
        .map(|i| {
            2.0 * BACKGROUND_COST_TOLERANCE.sqrt() * (cost * solved[i][i]).sqrt()
                + gaussians
                    .iter()
                    .enumerate()
                    .map(|(k, bound)| solved[i][count + k].abs() * bound)
                    .sum::<f64>()
        })
        .collect();
    let model_bound: Vec<f64> = (0..frequencies.len())
        .map(|t| {
            background_columns
                .iter()
                .zip(&aperiodic_bounds)
                .chain(peak_columns.iter().zip(&gaussians))
                .map(|(column, bound)| column[t].abs() * bound)
                .sum()
        })
        .collect();
    let n = frequencies.len() as f64;
    let model: Vec<f64> = frequencies
        .iter()
        .map(|&f| background_at(f, aperiodic) + gaussians_at(f))
        .collect();
    let centered = |values: &[f64]| -> Vec<f64> {
        let mean = values.iter().sum::<f64>() / n;
        values.iter().map(|v| v - mean).collect()
    };
    let (data, fitted) = (centered(log_power), centered(&model));
    let norm = |values: &[f64]| values.iter().map(|v| v * v).sum::<f64>();
    let (data_norm, fitted_norm) = (norm(&data), norm(&fitted));
    let r = data.iter().zip(&fitted).map(|(a, b)| a * b).sum::<f64>()
        / (data_norm * fitted_norm).sqrt();
    let r_squared = data
        .iter()
        .zip(&fitted)
        .zip(&model_bound)
        .map(|((y, m), bound)| {
            let slope = y / (data_norm * fitted_norm).sqrt() - r * m / fitted_norm;
            (2.0 * r * slope).abs() * bound
        })
        .sum();
    Bounds {
        aperiodic: aperiodic_bounds,
        gaussians,
        r_squared,
        error: model_bound.iter().sum::<f64>() / n,
    }
}

/// Largest ratio of a difference to its bound.
fn worst_ratio(got: &[f64], want: &[f64], bound: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert_eq!(got.len(), bound.len());
    got.iter()
        .zip(want)
        .zip(bound)
        .map(|((a, b), limit)| {
            assert!(a.is_finite() && b.is_finite());
            assert!(limit.is_finite() && *limit >= 0.0);
            if a == b { 0.0 } else { (a - b).abs() / limit }
        })
        .fold(0.0, f64::max)
}

/// Compares the fixed and knee fits with FOOOF 1.1.1 on Welch spectra of 19 scalp channels, within
/// [`bounds`]. `crates/dsplib-spectrum/scripts/make_reference_specparam.py` writes the
/// reference.
#[test]
fn fit_spectrum_matches_reference_on_recorded_spectra() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/specparam_reference_fooof.json"
    );
    let reference: serde_json::Value = serde_json::from_slice(
        &std::fs::read(path).unwrap_or_else(|_| panic!("read the FOOOF reference {path}")),
    )
    .expect("parse the FOOOF reference");
    assert_eq!(reference["fooof_version"], "1.1.1");
    let numbers = |value: &serde_json::Value| -> Vec<f64> {
        value
            .as_array()
            .expect("a list")
            .iter()
            .map(|v| v.as_f64().expect("a number"))
            .collect()
    };
    let frequencies = numbers(&reference["frequencies"]);
    let range = numbers(&reference["freq_range"]);
    let spectra = reference["spectra"].as_array().expect("spectra");
    assert_eq!(spectra.len(), 19);
    let mut failures = Vec::new();
    for (mode_name, mode) in [
        ("fixed", AperiodicMode::Fixed),
        ("knee", AperiodicMode::Knee),
    ] {
        let options = SpectralParamOptions {
            aperiodic_mode: mode,
            ..SpectralParamOptions::new()
        };
        let mut worst = 0.0_f64;
        for spectrum in spectra {
            let channel = spectrum["channel"].as_u64().expect("channel");
            let want = &spectrum["fits"][mode_name];
            let fit = match fit_spectrum(
                &frequencies,
                &numbers(&spectrum["power"]),
                Some((range[0], range[1])),
                &options,
            ) {
                Ok(fit) => fit,
                Err(error) => {
                    failures.push(format!("{mode_name} channel {channel}: {error}"));
                    continue;
                }
            };
            let peaks: Vec<Vec<f64>> = want["gaussians"]
                .as_array()
                .expect("gaussians")
                .iter()
                .map(numbers)
                .collect();
            if peaks.len() != fit.gaussians.len() {
                failures.push(format!(
                    "{mode_name} channel {channel}: {} Gaussians against FOOOF's {}",
                    fit.gaussians.len(),
                    peaks.len()
                ));
                continue;
            }
            let aperiodic = numbers(&want["aperiodic"]);
            let limits = bounds(
                &fit.frequencies,
                &fit.log_power,
                mode,
                &numbers(&want["robust_aperiodic"]),
                &aperiodic,
                &peaks,
            );
            let got: Vec<f64> = fit
                .gaussians
                .iter()
                .flat_map(|g| [g.center_hz, g.height, g.std_hz])
                .collect();
            let ratios = [
                worst_ratio(&fit.aperiodic, &aperiodic, &limits.aperiodic),
                worst_ratio(&got, &peaks.concat(), &limits.gaussians),
                worst_ratio(
                    &[fit.r_squared, fit.mean_absolute_error],
                    &[
                        want["r_squared"].as_f64().expect("r_squared"),
                        want["error"].as_f64().expect("error"),
                    ],
                    &[limits.r_squared, limits.error],
                ),
            ];
            let largest = ratios.iter().copied().fold(0.0, f64::max);
            worst = worst.max(largest);
            if largest > 1.0 {
                failures.push(format!(
                    "{mode_name} channel {channel}: difference over bound, background {:.3e}, \
                     peaks {:.3e}, r squared and error {:.3e}",
                    ratios[0], ratios[1], ratios[2]
                ));
            }
        }
        println!("FOOOF {mode_name}: largest difference over bound {worst:.3e}");
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
