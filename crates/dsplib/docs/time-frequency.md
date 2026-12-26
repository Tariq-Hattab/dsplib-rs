# Measure amplitude

Use `StftPlan` for a fixed window or `CwtPlan` for a window that
varies with scale. For the amplitude of one band, filter the signal
first and take its `envelope`. The result has one value per sample.

```rust
use dsplib::envelope;

fn main() -> Result<(), dsplib::DspError> {
    let x = [3., 0., -3., 0., 3., 0., -3., 0.];
    let amplitude = envelope(&x)?;
    assert!(amplitude.iter().all(|a| (a - 3.).abs() < 1e-12));
    Ok(())
}
```
