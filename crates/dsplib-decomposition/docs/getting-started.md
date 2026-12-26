# Get started with dsplib-decomposition

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-decomposition = { path = "../dsplib-rs/crates/dsplib-decomposition" }
```

Save one example at a time in `src/main.rs` and run `cargo run`.

## Remove the correlation between channels

Zero-phase component analysis (ZCA) whitens the signal while keeping it
as close as possible to the centered input. The output channels have unit
variance and zero correlation when the input covariance has full rank.

```rust
use dsplib_decomposition::{DspError, Planar, zca};

fn main() -> Result<(), DspError> {
    let samples = [2.0, 4.0, 6.0, 9.0, 1.0, 3.0, 2.0, 7.0];
    let samples = Planar::new(&samples, 2)?;
    let white = zca(samples)?.transform(samples)?;

    let (first, second) = (white.channel(0), white.channel(1));
    let covariance = first.iter().zip(second).map(|(a, b)| a * b).sum::<f64>() / 3.0;
    assert!(covariance.abs() < 1e-12);
    println!("Absolute covariance after whitening: {:.2e}", covariance.abs());
    Ok(())
}
```

Save the value that `zca` returns to apply the same matrix to later samples.

## Choose a separation

PCA ranks directions by variance. A large component can still be noise.
For repeated trials, align the events and use DSS to find signals that
survive averaging. For a single recording, CCA compares the channels with
a delayed copy. ICA looks for statistically independent sources.

## Find a signal that repeats across trials

Denoising source separation (DSS) favors patterns that survive averaging.
Here the first channel repeats and the second reverses sign. The fitted
component gives the second channel zero weight up to rounding.

```rust
use dsplib_decomposition::{DspError, Planar, dss_from_trials};

fn main() -> Result<(), DspError> {
    let first = Planar::new(&[1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0], 2)?;
    let second = Planar::new(&[1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0], 2)?;
    let fit = dss_from_trials(&[first, second], None, 1e-12)?;
    assert_eq!(fit.rotation.ncols(), 1);
    assert!(fit.rotation[(1, 0)].abs() < 1e-12);
    println!("Repeatable components: {}", fit.rotation.ncols());
    Ok(())
}
```

## Check the row order

`Planar` stores a channel's samples together. Use that layout for `pca`,
`zca`, `ica`, `cca_separation` and each trial in `dss_from_trials`.

`FittedPca`, `IncrementalPca` and `Nmf` take one sample per row.
Keep the feature columns in the same order for training and new samples.
NMF requires non-negative entries, such as power in each band.

## Factor nonnegative measurements

Three observations have the same ratio of power in two bands.
One component captures that pattern. Each observation has its own
weight, which doubles from one row to the next.

```rust
use dsplib_decomposition::{DspError, Nmf, NmfOptions};

fn main() -> Result<(), DspError> {
    let power = [1.0, 3.0, 2.0, 6.0, 4.0, 12.0];
    let options = NmfOptions {
        n_components: Some(1),
        ..Default::default()
    };
    let (model, weights) = Nmf::fit_transform(&power, 3, 2, &options)?;
    let restored = model.inverse_transform(&weights)?;
    for (value, expected) in restored.iter().zip(power) {
        assert!((value - expected).abs() < 1e-10);
    }
    println!("Weight ratio: {:.2}", weights[1] / weights[0]);
    Ok(())
}
```
