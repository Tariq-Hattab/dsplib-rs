# Get started with dsplib-state-space

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-state-space = { path = "../dsplib-rs/crates/dsplib-state-space" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Track a regression coefficient

The measurement is always twice the regressor. The estimate starts at zero and
approaches 2.

```rust
use dsplib_state_space::DspError;
use dsplib_state_space::kalman::regression::{RegressionConfig, track_weights_shared};

fn main() -> Result<(), DspError> {
    let regressor = [1.0, 2.0, -1.0, 3.0, 1.0, -2.0];
    let measurement = regressor.map(|x| 2.0 * x);
    let config = RegressionConfig {
        process_variances: &[1e-6],
        measurement_variance: 1e-3,
        initial_variances: &[10.0],
        smooth: false,
    };
    let weights = track_weights_shared(&[&measurement], &regressor, &config)?;
    assert!((weights[0][5] - 2.0).abs() < 1e-3);
    println!("Final weight: {:.4}", weights[0][5]);
    Ok(())
}
```

A larger process variance lets the coefficient change faster and makes the estimate
noisier.

## Choose an estimate

Use `LinearKalmanFilter::step` when observations arrive one at a time.
It predicts the state before each observation, including the first.
Save the filter steps for `rts_smooth`. The smoother uses later observations
to revise earlier estimates and leaves the final estimate unchanged.

For a nonlinear sensor, supply its prediction and derivatives to
`iterated_update`. For coefficients that drift over time, use
`track_weights_shared`. It takes one row of regressors per sample and
returns one table of weights per measurement series.

Use variances for the noise settings. For example, a sensor with an
error standard deviation of 3 meters has a variance of 9 square meters.
