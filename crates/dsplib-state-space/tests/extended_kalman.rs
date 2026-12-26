// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of the public iterated extended Kalman update.

type Result<T> = std::result::Result<T, dsplib_state_space::DspError>;
use faer::prelude::Solve;
use faer::{Mat, Side};

use dsplib_state_space::{DenseMatrix, NonlinearObservation, iterated_update};

/// `y_i = a * exp(-b * x_i)`, observed at fixed abscissae.
struct Decay {
    x: Vec<f64>,
}

impl NonlinearObservation for Decay {
    fn observation_dimension(&self) -> usize {
        self.x.len()
    }

    fn evaluate(&self, state: &[f64], predicted: &mut [f64], jacobian: &mut [f64]) -> Result<()> {
        for (row, x) in self.x.iter().enumerate() {
            let decay = (-state[1] * x).exp();
            predicted[row] = state[0] * decay;
            jacobian[row * 2] = decay;
            jacobian[row * 2 + 1] = -state[0] * x * decay;
        }
        Ok(())
    }
}

fn diagonal(values: &[f64]) -> DenseMatrix {
    let size = values.len();
    let mut cells = vec![0.0; size * size];
    for (index, value) in values.iter().enumerate() {
        cells[index * size + index] = *value;
    }
    DenseMatrix::new(size, size, cells).unwrap()
}

#[test]
fn a_large_finite_information_matrix_stays_finite() {
    // At x = 0 the decay model observes only the first state. Its precision
    // gains 1e308 while the second state's precision stays at one.
    let model = Decay { x: vec![0.0] };
    let update = iterated_update(
        &[1.0, 1.0],
        &diagonal(&[1.0, 1.0]),
        &[1.0],
        &[1e-308],
        &model,
        1,
    )
    .unwrap();
    assert_eq!(update.state, [1.0, 1.0]);
    assert!(update.covariance.get(0, 0) > 0.0);
    assert!(update.covariance.get(0, 0) < f64::MIN_POSITIVE);
    assert_eq!(update.covariance.get(1, 1), 1.0);
}

#[test]
fn final_linearization_checks_both_model_outputs() {
    struct FaultyModel {
        bad_jacobian: bool,
    }
    impl NonlinearObservation for FaultyModel {
        fn observation_dimension(&self) -> usize {
            1
        }
        fn evaluate(
            &self,
            state: &[f64],
            predicted: &mut [f64],
            jacobian: &mut [f64],
        ) -> Result<()> {
            predicted[0] = state[0];
            jacobian[0] = 1.0;
            if state[0] > 0.0 {
                if self.bad_jacobian {
                    jacobian[0] = f64::NAN;
                } else {
                    predicted[0] = f64::INFINITY;
                }
            }
            Ok(())
        }
    }
    for bad_jacobian in [true, false] {
        let model = FaultyModel { bad_jacobian };
        let result = iterated_update(&[0.0], &diagonal(&[1.0]), &[1.0], &[1.0], &model, 1);
        assert!(matches!(
            result,
            Err(dsplib_state_space::DspError::NonFinite(_))
        ));
    }
}

#[test]
fn a_linear_observation_matches_the_gain_form_in_one_step() {
    // y = H x with H = `[1 0; 0 1; 1 1]`. The extended update is then exact.
    struct Linear;
    impl NonlinearObservation for Linear {
        fn observation_dimension(&self) -> usize {
            3
        }
        fn evaluate(
            &self,
            state: &[f64],
            predicted: &mut [f64],
            jacobian: &mut [f64],
        ) -> Result<()> {
            predicted.copy_from_slice(&[state[0], state[1], state[0] + state[1]]);
            jacobian.copy_from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
            Ok(())
        }
    }
    let prior = diagonal(&[4.0, 9.0]);
    let update = iterated_update(
        &[0.0, 0.0],
        &prior,
        &[1.0, 2.0, 2.5],
        &[1.0, 1.0, 1.0],
        &Linear,
        1,
    )
    .unwrap();

    // Gain form by hand: S = H P Hᵀ + R, K = P Hᵀ S⁻¹, x = K y, P⁺ = P − K H P.
    let s = [
        [4.0 + 1.0, 0.0 + 0.0, 4.0],
        [0.0, 9.0 + 1.0, 9.0],
        [4.0, 9.0, 13.0 + 1.0],
    ];
    let y = [1.0, 2.0, 2.5];
    let ph = [[4.0, 0.0, 4.0], [0.0, 9.0, 9.0]];
    let s_matrix = Mat::from_fn(3, 3, |r, c| s[r][c]);
    let solved = s_matrix
        .llt(Side::Lower)
        .unwrap()
        .solve(Mat::from_fn(3, 1, |r, _| y[r]));
    for (row, weights) in ph.iter().enumerate() {
        let expected: f64 = (0..3).map(|c| weights[c] * solved[(c, 0)]).sum();
        assert!(
            (update.state[row] - expected).abs() < 1e-10,
            "state {row}: {} vs {expected}",
            update.state[row]
        );
    }
}

#[test]
fn iterating_recovers_a_nonlinear_parameter_from_a_poor_start() {
    let x: Vec<f64> = (0..40).map(|index| index as f64 * 0.1).collect();
    let truth = [2.0, 1.3];
    let observation: Vec<f64> = x.iter().map(|t| truth[0] * (-truth[1] * t).exp()).collect();
    let model = Decay { x };
    let prior = diagonal(&[100.0, 100.0]);
    let noise = vec![1e-4; observation.len()];
    let once = iterated_update(&[1.0, 0.3], &prior, &observation, &noise, &model, 1).unwrap();
    let many = iterated_update(&[1.0, 0.3], &prior, &observation, &noise, &model, 30).unwrap();
    let error = |state: &[f64]| (state[0] - truth[0]).hypot(state[1] - truth[1]);
    assert!(error(&many.state) < 1e-3, "{:?}", many.state);
    assert!(error(&many.state) < error(&once.state));
    let rms =
        (many.residual.iter().map(|r| r * r).sum::<f64>() / many.residual.len() as f64).sqrt();
    assert!(rms < 1e-3, "residual rms {rms}");
}

#[test]
fn a_tight_prior_keeps_the_state_near_its_mean() {
    let model = Decay {
        x: (0..10).map(|index| index as f64 * 0.1).collect(),
    };
    let observation = vec![0.0; 10];
    let loose = iterated_update(
        &[1.0, 1.0],
        &diagonal(&[10.0, 10.0]),
        &observation,
        &[1.0; 10],
        &model,
        5,
    )
    .unwrap();
    let tight = iterated_update(
        &[1.0, 1.0],
        &diagonal(&[1e-6, 1e-6]),
        &observation,
        &[1.0; 10],
        &model,
        5,
    )
    .unwrap();
    assert!((tight.state[0] - 1.0).abs() < 1e-3);
    assert!(loose.state[0].abs() < tight.state[0].abs());
}

#[test]
fn mismatched_dimensions_are_rejected() {
    let model = Decay { x: vec![0.0, 1.0] };
    let error = iterated_update(
        &[1.0, 1.0],
        &diagonal(&[1.0, 1.0]),
        &[1.0],
        &[1.0],
        &model,
        1,
    )
    .unwrap_err();
    assert!(error.to_string().contains("outputs"), "{error}");
}
