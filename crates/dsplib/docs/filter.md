# Smooth an impulse

Use `centered_moving_average` for local smoothing. Its width is in
samples. An isolated impulse spreads across neighboring samples.
For a cutoff in hertz, use `iir::design` or `fir`.

```rust
use dsplib::centered_moving_average;

fn main() -> Result<(), dsplib::DspError> {
    let y = centered_moving_average(&[0., 0., 0., 6., 0., 0., 0.], 3.)?;
    assert_eq!(&y[2..5], &[2., 2., 2.]);
    Ok(())
}
```
