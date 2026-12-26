# Remove a trend on either side of a jump

Use `detrend_pieces` when a jump separates two linear trends in one channel.
The breakpoint gives the zero-based index of the first sample in the next
piece. The residuals replace the original samples.

```rust
use dsplib_filter::{DspError, detrend_pieces};

fn main() -> Result<(), DspError> {
    let mut samples = [1.0, 2.0, 3.0, 8.0, 6.0, 4.0];
    detrend_pieces(&mut samples, &[3])?;
    assert_eq!(samples, [0.0; 6]);
    Ok(())
}
```

The first three samples rise by one per step and the last three fall by
two. Each line fits exactly. Passing an empty list of breakpoints fits
a single line to all six samples.

Fitting across a jump can leave a slope in both pieces. If samples
are missing, fit the data on each side of the gap separately.
