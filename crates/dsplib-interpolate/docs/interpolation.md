# Choose an interpolation method

Each function returns one value per query, in query order. The samples
must be finite. Queries can repeat and must lie between the first and
last sample, including both endpoints.

## Evenly spaced samples

For a time in seconds, pass `(time - first_time) * sample_rate_hz` to
`interp1d` or `sinc`. At 4 Hz, 0.375 seconds after the first sample falls
halfway between samples 1 and 2.

```rust
use dsplib_interpolate::{DspError, Interp1dKind, interp1d};

fn main() -> Result<(), DspError> {
    let levels = [0.0, 10.0, 20.0];
    let queries = [0.375 * 4.0, 0.0];
    assert_eq!(interp1d(&levels, &queries, Interp1dKind::Previous)?, [10.0, 0.0]);
    assert_eq!(interp1d(&levels, &queries, Interp1dKind::Linear)?, [15.0, 0.0]);
    Ok(())
}
```

Use `Previous` for a state that lasts until the next change. For the
closest sample, `Nearest` breaks ties toward the earlier sample and
`NearestUp` toward the later one. Use `Linear` for a straight line between
neighbors or `Cubic` for a smooth curve through at least four samples.
A cubic spline can overshoot. For a band-limited signal, `sinc` uses all
samples and assumes zeros beyond the ends. This can cause ringing near
an abrupt end.

## Uneven spacing or a monotone curve

Pass strictly increasing positions and the matching values to `pchip`.
Use the same units for the positions and the queries. The curve stays
flat between equal neighbors, even when the next value rises.

```rust
use dsplib_interpolate::{DspError, pchip};

fn main() -> Result<(), DspError> {
    let seconds = [0.0, 0.5, 2.0, 3.0];
    let levels = [1.0, 3.0, 3.0, 7.0];
    let values = pchip(&seconds, &levels, &[1.5, 2.5])?;
    assert_eq!(values[0], 3.0);
    assert!((3.0..=7.0).contains(&values[1]));
    Ok(())
}
```
