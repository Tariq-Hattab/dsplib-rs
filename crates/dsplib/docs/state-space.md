# Update a state estimate

Use `LinearKalmanFilter::step` for one measurement at a time.
Keep the steps for `rts_smooth` if later measurements should refine
earlier estimates. Here the prior and measurement have equal variance,
so the updated estimate lies halfway between them.

```rust
use dsplib::{DenseMatrix, LinearKalmanFilter, LinearStateSpaceModel};

fn main() -> Result<(), dsplib::DspError> {
    let unit = DenseMatrix::identity(1);
    let model = LinearStateSpaceModel::new(
        unit.clone(), DenseMatrix::zeros(1, 1), unit.clone(), unit.clone(), vec![2.], unit,
    )?;
    let mut filter = LinearKalmanFilter::new(model);
    let step = filter.step(&[6.])?;
    assert!((step.state[0] - 4.).abs() < 1e-12);
    Ok(())
}
```
