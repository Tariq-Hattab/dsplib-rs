# Get started with dsplib-wavelets

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-wavelets = { path = "../dsplib-rs/crates/dsplib-wavelets" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Look up a wavelet

`db2` is the Daubechies wavelet with two vanishing moments.

```rust
use dsplib_wavelets::{DspError, DwtWavelet, wavelet_properties};

fn main() -> Result<(), DspError> {
    let wavelet = DwtWavelet::Daubechies(2);
    assert_eq!(wavelet.decomposition_low()?.len(), 4);
    let level = wavelet.max_level(1024)?;
    assert_eq!(level, 8);

    let properties = wavelet_properties("db2").expect("the table lists db2");
    assert_eq!(properties.vanishing_moments, Some(2));
    assert_eq!(properties.filter_length, Some(4));
    println!("Maximum level for 1024 samples: {level}");
    Ok(())
}
```

`max_level` gives the deepest decomposition of a signal with 1024 samples.
