# Get started with dsplib-core

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-core = { path = "../dsplib-rs/crates/dsplib-core" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Read the channels of a recording

`Planar` reads the samples without copying them. Keep each channel’s samples together.

```rust
use dsplib_core::{DspError, Planar};

fn main() -> Result<(), DspError> {
    // Two channels with three samples each.
    let samples = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
    let data = Planar::new(&samples, 2)?;
    let means: Vec<f64> = data
        .rows()
        .map(|row| row.iter().sum::<f64>() / data.frames() as f64)
        .collect();
    assert_eq!(means, [2.0, 20.0]);
    println!("Channel means: {means:?}");
    Ok(())
}
```

Each channel needs the same number of samples, at least one.
Use `PlanarBuf` to own the samples or `Interleaved` when each frame
holds one sample from each channel in turn.
