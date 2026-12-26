# Interpolate between samples

Use `pchip` when sample times are uneven and the curve should preserve
the direction of each rise or fall. Supply increasing times, one value
per time and query times within the sampled interval. Results follow the
order of the queries.

```rust
use dsplib::{DspError, pchip};

fn main() -> Result<(), DspError> {
    let seconds = [0.0, 0.2, 0.5];
    let levels = [1.0, 3.0, 3.0];
    let y = pchip(&seconds, &levels, &[0.4, 0.1])?;
    assert_eq!(y[0], 3.0);
    assert!((1.0..3.0).contains(&y[1]));
    Ok(())
}
```

For a uniform grid, `interpolate::interp1d` takes fractional sample
indices. Multiply elapsed seconds by the sampling rate to get an index.
