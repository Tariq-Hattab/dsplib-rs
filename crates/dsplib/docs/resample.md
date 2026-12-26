# Plan a rate change

Compute the output length for a whole continuous segment. Rounding
each block separately can shift later samples. For long recordings
use `resample_stream` to keep the output grid continuous.

```rust
use dsplib::{rate_factors, resampled_frames};

fn main() -> Result<(), dsplib::DspError> {
    let (up, down) = rate_factors(500., 200.)?;
    assert_eq!((up, down), (2, 5));
    assert_eq!(resampled_frames(1_000, 500., 200.)?, 400);
    Ok(())
}
```
