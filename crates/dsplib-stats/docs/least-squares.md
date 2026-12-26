# Fit a decay curve

Fit `a * exp(-b * t)` to samples taken one second apart. The two
parameters are the initial amplitude `a` and the decay rate `b` per second.

Pass the starting values and bounds in `[a, b]` order. The closure
writes one residual per sample by subtracting the observation from
the prediction.

```rust
use dsplib_stats::DspError;
use dsplib_stats::least_squares::{LeastSquaresOptions, least_squares};

fn main() -> Result<(), DspError> {
    let times = [0.0, 1.0, 2.0, 3.0, 4.0];
    let samples = times.map(|t: f64| 2.0 * (-0.5 * t).exp());
    let fit = least_squares(
        |x, residuals| {
            for ((residual, t), sample) in residuals.iter_mut().zip(&times).zip(&samples) {
                *residual = x[0] * (-x[1] * t).exp() - sample;
            }
        },
        samples.len(),
        &[1.0, 1.0],
        &[f64::NEG_INFINITY; 2],
        &[f64::INFINITY; 2],
        &LeastSquaresOptions::default(),
    )?;
    assert!((fit.x[0] - 2.0).abs() < 1e-6);
    assert!((fit.x[1] - 0.5).abs() < 1e-6);
    Ok(())
}
```

The fit recovers an amplitude of 2 and a decay rate of 0.5 per second.
Inspect `fit.residuals` for the error at each time. A `fit.status` of zero
means the fit reached its evaluation limit.

To require a nonnegative decay rate, set the lower bounds to
`&[f64::NEG_INFINITY, 0.0]`. Use
`LeastSquaresMethod::Lm` for Levenberg-Marquardt with unbounded variables,
linear loss and at least as many residuals as variables.

## Sparse Jacobians

Suppose three sensors have unknown offsets. Two measurements give the
differences between adjacent offsets. A calibration gives the first offset.
Each row lists the parameters that affect one residual.

| Residual | Parameter indices |
| --- | --- |
| `x[1] - x[0] - 2` | 0, 1 |
| `x[2] - x[1] - 3` | 1, 2 |
| `x[0] - 1` | 0 |

Concatenate the indices and give the start of each row, followed by the
total count. The first and last sensors share no row, so one evaluation
can perturb both.

```rust
use dsplib_stats::least_squares::{
    JacobianSource, JacobianSparsity, least_squares_with_jacobian,
};

fn main() -> Result<(), dsplib_stats::DspError> {
    let pattern = JacobianSparsity::from_csr(3, &[0, 2, 4, 5], &[0, 1, 1, 2, 0])?;
    assert_eq!(pattern.group_count(), 2);
    let fit = least_squares_with_jacobian(
        |x, r| {
            r[0] = x[1] - x[0] - 2.0;
            r[1] = x[2] - x[1] - 3.0;
            r[2] = x[0] - 1.0;
        },
        JacobianSource::SparseFiniteDifference(&pattern),
        3,
        &[0.0; 3],
        (&[f64::NEG_INFINITY; 3], &[f64::INFINITY; 3]),
        &Default::default(),
    )?;
    for (offset, expected) in fit.x.iter().zip([1.0, 3.0, 6.0]) {
        assert!((offset - expected).abs() < 1e-7);
    }
    println!("Sensor offsets: {:?}", fit.x);
    Ok(())
}
```

Include every derivative that can become nonzero during the fit.
Both `Trf` and `Dogbox` store the listed entries in compressed columns.
The default `Auto` solver selects LSMR for sparse inputs and an exact
decomposition for dense inputs. `Exact` and `Lm` require dense inputs.
