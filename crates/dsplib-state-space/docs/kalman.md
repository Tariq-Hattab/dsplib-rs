# Filter and smooth noisy measurements

Suppose a sensor measures a constant level twice. The prior mean is zero. The
prior variance and each measurement variance are one. The state stays fixed,
so the transition is the identity and the process noise is zero.

```rust
use dsplib_state_space::{
    DenseMatrix, DspError, LinearKalmanFilter, LinearStateSpaceModel, rts_smooth,
};

fn main() -> Result<(), DspError> {
    let transition = DenseMatrix::identity(1);
    let model = LinearStateSpaceModel::new(
        transition.clone(),
        DenseMatrix::zeros(1, 1),
        DenseMatrix::identity(1),
        DenseMatrix::identity(1),
        vec![0.0],
        DenseMatrix::identity(1),
    )?;
    let mut filter = LinearKalmanFilter::new(model);
    let history = filter.filter(&[vec![2.0], vec![4.0]])?;
    let smoothed = rts_smooth(&history, &transition)?;
    assert!((history[0].state[0] - 1.0).abs() < 1e-12);
    assert!((history[1].state[0] - 2.0).abs() < 1e-12);
    assert!((smoothed[0].state[0] - 2.0).abs() < 1e-12);
    Ok(())
}
```

After the first measurement the filter estimates 1. After the second it
estimates 2. The smoother uses both measurements to revise the first
estimate to 2 as well.

For a live estimate, call `step` once per observation and discard past
steps. Smoothing requires the history and uses future observations.

## Estimate velocity from position measurements

A position sensor can also help estimate velocity. The state holds
position in meters followed by velocity in meters per second.
For a two-second step, the next position is the current position plus
twice the velocity. The sensor reads only the first state entry.

```rust
use dsplib_state_space::{
    DenseMatrix, DspError, LinearKalmanFilter, LinearStateSpaceModel,
};

fn main() -> Result<(), DspError> {
    let transition = DenseMatrix::new(2, 2, vec![1.0, 2.0, 0.0, 1.0])?;
    let observation = DenseMatrix::new(1, 2, vec![1.0, 0.0])?;
    let model = LinearStateSpaceModel::new(
        transition,
        DenseMatrix::zeros(2, 2),
        observation,
        DenseMatrix::identity(1),
        vec![1.0, 3.0],
        DenseMatrix::identity(2),
    )?;
    let mut filter = LinearKalmanFilter::new(model);
    let step = filter.step(&[13.0])?;
    assert_eq!(step.predicted_state, [7.0, 3.0]);
    assert_eq!(step.innovation, [6.0]);
    assert!((step.state[0] - 12.0).abs() < 1e-12);
    assert!((step.state[1] - 5.0).abs() < 1e-12);
    Ok(())
}
```

`DenseMatrix::new` reads values row by row. The transition has one row
per state variable. The observation matrix has one row per sensor reading
and one column per state variable.

The measured position exceeds the prediction by 6 meters. This difference
is the innovation. The prediction links position and velocity, so the
update increases both estimates.

For uneven sample times, set the elapsed seconds in each transition and
adjust the process noise for that interval. Call `step_with_dense_matrices`
and save the transition used for each step. Pass those matrices in the
same order to `rts_smooth_time_varying`.
