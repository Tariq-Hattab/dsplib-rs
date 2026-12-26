// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of the public Kalman filter and smoother.

type Result<T> = std::result::Result<T, dsplib_state_space::DspError>;
use dsplib_state_space::{
    DenseMatrix, LinearKalmanFilter, LinearStateSpaceModel, rts_smooth, rts_smooth_time_varying,
};

fn scalar_model() -> LinearStateSpaceModel {
    LinearStateSpaceModel::new(
        DenseMatrix::new(1, 1, vec![1.0]).unwrap(),
        DenseMatrix::new(1, 1, vec![0.01]).unwrap(),
        DenseMatrix::new(1, 1, vec![1.0]).unwrap(),
        DenseMatrix::new(1, 1, vec![0.1]).unwrap(),
        vec![0.0],
        DenseMatrix::new(1, 1, vec![1.0]).unwrap(),
    )
    .unwrap()
}

#[test]
fn symmetrizing_a_large_covariance_keeps_it_finite() {
    let mut model = scalar_model();
    model.initial_covariance = DenseMatrix::new(1, 1, vec![1e308]).unwrap();
    model.observation = DenseMatrix::zeros(1, 1);
    model.process_noise = DenseMatrix::zeros(1, 1);
    // With no process noise and no state information, the covariance stays constant.
    let step = LinearKalmanFilter::new(model).step(&[0.0]).unwrap();
    assert_eq!(step.covariance.get(0, 0), 1e308);
}

#[test]
fn overflowing_step_leaves_filter_unchanged() {
    let mut filter = LinearKalmanFilter::new(scalar_model());
    filter.replace_posterior_mean(&[1e308]).unwrap();
    let before = filter.covariance();
    assert!(matches!(
        filter.step(&[-1e308]),
        Err(dsplib_state_space::DspError::NonFinite(_))
    ));
    assert_eq!(filter.state(), &[1e308]);
    assert_eq!(filter.covariance(), before);
    assert_eq!(filter.step(&[1e308]).unwrap().innovation, vec![0.0]);
}

#[test]
fn smoother_rejects_nonfinite_projection_at_either_step() {
    use dsplib_state_space::kalman::rts_smooth_time_varying_with_state_projection;

    let model = scalar_model();
    let mut filter = LinearKalmanFilter::new(model.clone());
    let filtered = filter.filter(&[vec![1.0], vec![2.0]]).unwrap();
    let transitions = vec![model.transition; 2];
    for fail_at in 1..=2 {
        let mut calls = 0;
        let result = rts_smooth_time_varying_with_state_projection(&filtered, &transitions, |x| {
            calls += 1;
            if calls == fail_at {
                x[0] = f64::NAN;
            }
            Ok(())
        });
        assert!(matches!(
            result,
            Err(dsplib_state_space::DspError::NonFinite(_))
        ));
        assert_eq!(calls, fail_at);
    }
}

#[test]
fn scalar_filter_tracks_a_constant_signal() {
    let mut filter = LinearKalmanFilter::new(scalar_model());
    let steps = filter
        .filter(&(0..32).map(|_| vec![2.0]).collect::<Vec<_>>())
        .unwrap();
    assert!(steps.last().unwrap().state[0] > 1.9);
    assert!(steps.last().unwrap().covariance.get(0, 0) < 0.1);
}

#[test]
fn smoother_is_not_causal_and_remains_finite() {
    let model = scalar_model();
    let mut filter = LinearKalmanFilter::new(model.clone());
    let observations = (0..16)
        .map(|index| vec![if index == 8 { 3.0 } else { 0.0 }])
        .collect::<Vec<_>>();
    let filtered = filter.filter(&observations).unwrap();
    let smoothed = rts_smooth(&filtered, &model.transition).unwrap();
    assert_eq!(smoothed.len(), observations.len());
    assert!(smoothed.iter().all(|state| state.state[0].is_finite()));
}

#[test]
fn time_varying_smoother_requires_one_transition_per_step() {
    let model = scalar_model();
    let mut filter = LinearKalmanFilter::new(model.clone());
    let observations = (0..4).map(|_| vec![1.0]).collect::<Vec<_>>();
    let filtered = filter.filter(&observations).unwrap();
    let transitions = vec![model.transition.clone(); observations.len()];
    let smoothed = rts_smooth_time_varying(&filtered, &transitions).unwrap();
    assert_eq!(smoothed.len(), observations.len());
    assert!(rts_smooth_time_varying(&filtered, &transitions[..2]).is_err());
}

#[test]
fn a_constant_transition_smooths_as_a_repeated_one_without_copies() {
    let model = scalar_model();
    let mut filter = LinearKalmanFilter::new(model.clone());
    let observations = (0..64)
        .map(|index| vec![(index as f64 * 0.2).sin()])
        .collect::<Vec<_>>();
    let filtered = filter.filter(&observations).unwrap();
    let repeated = vec![model.transition.clone(); observations.len()];
    assert_eq!(
        rts_smooth(&filtered, &model.transition).unwrap(),
        rts_smooth_time_varying(&filtered, &repeated).unwrap()
    );
    assert!(rts_smooth(&filtered, &DenseMatrix::identity(2)).is_err());
}

#[test]
fn a_step_with_dense_matrices_gives_a_finite_state() {
    let model = scalar_model();
    let mut filter = LinearKalmanFilter::new(model.clone());
    let step = filter
        .step_with_dense_matrices(
            &[1.0],
            &model.transition,
            &model.process_noise,
            &model.observation,
            &model.measurement_noise,
        )
        .unwrap();
    assert!(step.state[0].is_finite());
}

#[test]
fn model_rejects_mismatched_dimensions() {
    let result = LinearStateSpaceModel::new(
        DenseMatrix::identity(2),
        DenseMatrix::identity(1),
        DenseMatrix::new(1, 2, vec![1.0, 0.0]).unwrap(),
        DenseMatrix::identity(1),
        vec![0.0, 0.0],
        DenseMatrix::identity(2),
    );
    assert!(result.is_err());
}

#[test]
fn time_varying_filter_and_smoother_match_reference() {
    use kalmanfilt::kalman::kalman_filter::{KalmanFilter as ReferenceFilter, RTSSmoothedResults};
    use nalgebra::{Matrix1, Matrix2, RowVector2, U1, U2, Vector1, Vector2};

    let initial_state = vec![0.25, -0.15];
    let initial_covariance = DenseMatrix::new(2, 2, vec![1.2, 0.08, 0.08, 0.9]).unwrap();
    let process_noise = DenseMatrix::new(2, 2, vec![0.02, 0.0, 0.0, 0.015]).unwrap();
    let observation_matrix = DenseMatrix::new(1, 2, vec![1.0, -0.35]).unwrap();
    let measurement_noise = DenseMatrix::new(1, 1, vec![0.12]).unwrap();
    let transitions = (0..12)
        .map(|index| {
            let angle = 0.12 + index as f64 * 0.003;
            DenseMatrix::new(
                2,
                2,
                vec![angle.cos(), -angle.sin(), angle.sin(), angle.cos()],
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let observations = (0..12)
        .map(|index| vec![0.7 * (0.2 * index as f64).sin() - 0.1])
        .collect::<Vec<_>>();

    let model = LinearStateSpaceModel::new(
        transitions[0].clone(),
        process_noise.clone(),
        observation_matrix.clone(),
        measurement_noise.clone(),
        initial_state.clone(),
        initial_covariance.clone(),
    )
    .unwrap();
    let mut ours = LinearKalmanFilter::new(model);
    let filtered = observations
        .iter()
        .zip(transitions.iter())
        .map(|(observation, transition)| {
            ours.step_with_dense_matrices(
                observation,
                transition,
                &process_noise,
                &observation_matrix,
                &measurement_noise,
            )
        })
        .collect::<Result<Vec<_>>>()
        .unwrap();

    let mut reference: ReferenceFilter<f64, U2, U1, U1> = ReferenceFilter {
        x: Vector2::from_row_slice(&initial_state),
        P: Matrix2::from_row_slice(initial_covariance.values()),
        Q: Matrix2::from_row_slice(process_noise.values()),
        H: RowVector2::from_row_slice(observation_matrix.values()),
        R: Matrix1::from_row_slice(measurement_noise.values()),
        ..ReferenceFilter::default()
    };

    let mut reference_states = Vec::with_capacity(observations.len());
    let mut reference_covariances = Vec::with_capacity(observations.len());
    for ((observation, transition), ours_step) in observations
        .iter()
        .zip(transitions.iter())
        .zip(filtered.iter())
    {
        let transition = Matrix2::from_row_slice(transition.values());
        reference.predict(None, None, Some(&transition), None);
        reference
            .update(&Vector1::new(observation[0]), None, None)
            .unwrap();
        reference_states.push(reference.x_post);
        reference_covariances.push(reference.P_post);

        for (actual, expected) in ours_step.state.iter().zip(reference.x_post.iter()) {
            assert!((actual - expected).abs() < 1e-10);
        }
        for row in 0..2 {
            for col in 0..2 {
                assert!(
                    (ours_step.covariance.get(row, col) - reference.P_post[(row, col)]).abs()
                        < 1e-10
                );
            }
        }
    }

    let ours_smoothed = rts_smooth_time_varying(&filtered, &transitions).unwrap();
    let reference_transitions = transitions
        .iter()
        .map(|transition| Matrix2::from_row_slice(transition.values()))
        .collect::<Vec<_>>();
    let reference_process_noise = Matrix2::from_row_slice(process_noise.values());
    let reference_smoothed = reference
        .rts_smoother(
            &reference_states,
            &reference_covariances,
            Some(&reference_transitions),
            Some(&vec![reference_process_noise; observations.len()]),
            RTSSmoothedResults::new(),
        )
        .unwrap();
    for (ours_state, reference_state) in ours_smoothed.iter().zip(reference_smoothed.x.iter()) {
        for (actual, expected) in ours_state.state.iter().zip(reference_state.iter()) {
            assert!((actual - expected).abs() < 1e-9);
        }
    }
}
