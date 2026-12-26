# Choose how to apply a filter

- For a live signal, use [`sosfilt`] with second-order sections or [`lfilter`]
  with numerator and denominator coefficients. Pass the final state to the
  next block of the same channel. Reset it at a gap.
- For a complete segment, [`filtfilt()`] runs both ways. This cancels the
  phase shift and squares the magnitude response.
- For a finite impulse response, [`convolve`] keeps the full tail.
  [`convolve_into`] writes a range of causal outputs into a supplied buffer.

A [`Planar`] buffer stores each channel's samples together. Keep the same
sampling rate for filter design and application.

## Carry filter state across blocks

A two-sample moving average needs the last sample from the previous
block. Pass the state from the first call to `lfilter` into the second.
The first output of the second block is the average of 4 and 6.

```rust
use dsplib_filter::{DspError, lfilter};

fn main() -> Result<(), DspError> {
    let b = [0.5, 0.5];
    let a = [1.0];
    let first = lfilter(&b, &a, &[2.0, 4.0], None)?;
    let next = lfilter(&b, &a, &[6.0, 8.0], Some(&first.final_state))?;
    assert_eq!(first.output, [1.0, 3.0]);
    assert_eq!(next.output, [5.0, 7.0]);
    println!("Second block: {:?}", next.output);
    Ok(())
}
```
