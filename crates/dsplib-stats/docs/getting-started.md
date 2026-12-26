# Get started with dsplib-stats

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-stats = { path = "../dsplib-rs/crates/dsplib-stats" }
```

Save one example at a time in `src/main.rs` and run `cargo run`.

## Measure a level with an outlier

The last sample raises the mean to 22. Even if it rose from 100 to 1,000,
the median would stay at 3 and the median absolute deviation at 1.

```rust
use dsplib_stats::descriptive::{QuantileMethod, mad, mean, median, quantile};

fn main() {
    let samples = [1.0, 2.0, 3.0, 4.0, 100.0];
    assert_eq!(mean(&samples), 22.0);
    let middle = median(&mut samples.clone());
    assert_eq!(middle, 3.0);
    assert_eq!(mad(&samples), 1.0);
    assert_eq!(quantile(&samples, 0.25, QuantileMethod::Linear), 2.0);
    println!("Mean: {}, median: {middle}", mean(&samples));
}
```

`median` can reorder its input, so the example passes a copy.

## Measure local variation

`sliding_range` subtracts the minimum from the maximum in a centered
window of odd width. Each channel occupies one row of finite samples.
The output has the same shape as the input.

```rust
use dsplib_stats::descriptive::sliding_range;
use dsplib_stats::{DspError, Planar, SignalBlockLimits};
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), DspError> {
    let input = Planar::new(&[0.0, 1.0, 2.0, 4.0, 2.0, 0.0], 2)?;
    let limits = SignalBlockLimits {
        max_channels: 2,
        max_frames: 3,
        max_block_bytes: 48,
    };
    let ranges = sliding_range(input, &limits, 3, false, &AtomicBool::new(false))?;
    assert_eq!(ranges.channel(0), &[1.0, 2.0, 1.0]);
    assert_eq!(ranges.channel(1), &[2.0, 4.0, 2.0]);
    println!("First channel ranges: {:?}", ranges.channel(0));
    Ok(())
}
```

At the ends, only two samples fit in the window. Set the fourth argument
to `true` to divide each range by the square root of the full window width,
even at the ends.

## Choose a comparison

Use covariance when the scale of each channel matters. Use Pearson
correlation to compare linear relationships across different units.
Use Spearman correlation for a monotonic relationship that may be nonlinear.

For covariance, pass a `Planar` block of `f64` samples with one row per
channel. For a list of correlated pairs, give `UnitRows` the same row
order in `f32` and the number of samples per row.

To compare later samples with a baseline, fit `standardize` on the baseline
range. Its report applies the same means and scales to new blocks.
Use `RunningStandardizer` when the baseline arrives in pieces.
