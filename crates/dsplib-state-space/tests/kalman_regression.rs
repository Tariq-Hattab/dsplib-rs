// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of the public Kalman regression function.

type Result<T> = std::result::Result<T, dsplib_state_space::DspError>;
use dsplib_state_space::kalman::regression::{RegressionConfig, track_weights_shared};
use dsplib_state_space::{
    DenseMatrix, LinearKalmanFilter, LinearStateSpaceModel, rts_smooth_time_varying,
};

fn track_weights(
    measurement: &[f64],
    regressors: &[f64],
    config: &RegressionConfig,
) -> Result<Vec<f64>> {
    Ok(track_weights_shared(&[measurement], regressors, config)?.remove(0))
}

fn noise(index: usize) -> f64 {
    let mut state = (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    state ^= state >> 29;
    state = state.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    state ^= state >> 32;
    (state as f64 / u64::MAX as f64) - 0.5
}

fn diagonal(values: &[f64]) -> DenseMatrix {
    let n = values.len();
    let mut cells = vec![0.0; n * n];
    for (index, value) in values.iter().enumerate() {
        cells[index * n + index] = *value;
    }
    DenseMatrix::new(n, n, cells).unwrap()
}

#[test]
fn it_matches_the_generic_filter_and_smoother() {
    let (count, n) = (800, 3);
    let regressors: Vec<f64> = (0..count * n)
        .map(|index| ((index as f64) * 0.37).sin() + 0.3 * noise(index + 7))
        .collect();
    let measurement: Vec<f64> = (0..count)
        .map(|time| {
            let drift = 1.0 + 0.5 * (time as f64 / 300.0).sin();
            drift * regressors[time * n] - 0.7 * regressors[time * n + 2] + 0.2 * noise(time)
        })
        .collect();
    let process = [1e-4, 3e-4, 2e-4];
    let initial = [2.0, 1.0, 3.0];
    let r = 0.05;

    let identity = diagonal(&[1.0; 3]);
    let model = LinearStateSpaceModel::new(
        identity.clone(),
        diagonal(&process),
        DenseMatrix::zeros(1, n),
        DenseMatrix::new(1, 1, vec![r]).unwrap(),
        vec![0.0; n],
        diagonal(&initial),
    )
    .unwrap();
    let process_noise = model.process_noise.as_faer();
    let measurement_noise = model.measurement_noise.as_faer();
    let mut filter = LinearKalmanFilter::new(model);
    let filtered: Vec<_> = (0..count)
        .map(|time| {
            let observation =
                DenseMatrix::new(1, n, regressors[time * n..(time + 1) * n].to_vec()).unwrap();
            filter
                .step_with_matrices(
                    &[measurement[time]],
                    &identity.as_faer(),
                    &process_noise,
                    &observation.as_faer(),
                    &measurement_noise,
                )
                .unwrap()
        })
        .collect();
    let smoothed = rts_smooth_time_varying(&filtered, &vec![identity.clone(); count]).unwrap();

    for smooth in [false, true] {
        let config = RegressionConfig {
            process_variances: &process,
            measurement_variance: r,
            initial_variances: &initial,
            smooth,
        };
        let got = track_weights(&measurement, &regressors, &config).unwrap();
        for time in 0..count {
            let want = if smooth {
                &smoothed[time].state
            } else {
                &filtered[time].state
            };
            for (entry, expected) in want.iter().enumerate() {
                let value = got[time * n + entry];
                assert!(
                    (value - expected).abs() <= 1e-8 + 1e-8 * expected.abs(),
                    "smooth={smooth} [{time}][{entry}]: {value} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn shared_runs_equal_separate_runs_with_scaled_models() {
    let (count, n) = (500, 2);
    let regressors: Vec<f64> = (0..count * n).map(|i| ((i as f64) * 0.21).cos()).collect();
    let measurements: Vec<Vec<f64>> = (0..3)
        .map(|m| {
            (0..count)
                .map(|t| (m + 1) as f64 * regressors[t * n] + 0.1 * noise(t + 97 * m))
                .collect()
        })
        .collect();
    let base = RegressionConfig {
        process_variances: &[1e-3, 2e-3],
        measurement_variance: 1.0,
        initial_variances: &[4.0, 4.0],
        smooth: true,
    };
    let views: Vec<&[f64]> = measurements.iter().map(Vec::as_slice).collect();
    let shared = track_weights_shared(&views, &regressors, &base).unwrap();
    for (m, measurement) in measurements.iter().enumerate() {
        let scale = 0.5 + m as f64;
        let process: Vec<f64> = base.process_variances.iter().map(|v| v * scale).collect();
        let initial: Vec<f64> = base.initial_variances.iter().map(|v| v * scale).collect();
        let alone = track_weights(
            measurement,
            &regressors,
            &RegressionConfig {
                process_variances: &process,
                measurement_variance: scale,
                initial_variances: &initial,
                smooth: true,
            },
        )
        .unwrap();
        for (a, b) in shared[m].iter().zip(&alone) {
            assert!((a - b).abs() < 1e-10, "{a} vs {b}");
        }
    }
}

#[test]
fn mismatched_shapes_are_rejected() {
    let config = RegressionConfig {
        process_variances: &[1e-3, 1e-3],
        measurement_variance: 1.0,
        initial_variances: &[1.0, 1.0],
        smooth: false,
    };
    assert!(track_weights(&[1.0, 2.0], &[1.0, 2.0, 3.0], &config).is_err());
    assert!(track_weights(&[], &[], &config).is_err());
}

#[test]
fn an_exact_final_measurement_needs_no_further_smoother_gain() {
    let config = RegressionConfig {
        process_variances: &[0.0],
        measurement_variance: 0.0,
        initial_variances: &[1.0],
        smooth: true,
    };
    assert_eq!(track_weights(&[6.0], &[2.0], &config).unwrap(), [3.0]);
}

#[test]
fn invalid_noise_models_do_not_produce_finite_weights() {
    let config = RegressionConfig {
        process_variances: &[0.0],
        measurement_variance: 1.0,
        initial_variances: &[1.0],
        smooth: false,
    };
    for invalid in [
        RegressionConfig {
            process_variances: &[-0.5],
            ..config
        },
        RegressionConfig {
            measurement_variance: f64::INFINITY,
            ..config
        },
        RegressionConfig {
            initial_variances: &[-0.5],
            ..config
        },
    ] {
        assert!(matches!(
            track_weights(&[1.0], &[1.0], &invalid),
            Err(dsplib_state_space::DspError::Invalid(_))
        ));
    }
}
