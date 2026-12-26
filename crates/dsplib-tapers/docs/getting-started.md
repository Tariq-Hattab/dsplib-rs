# Get started with dsplib-tapers

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-tapers = { path = "../dsplib-rs/crates/dsplib-tapers" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Compute a window

The symmetric form suits filter design. The periodic form suits spectra.

```rust
use dsplib_tapers::{DspError, Sampling, Window, dpss};

fn main() -> Result<(), DspError> {
    let hann = Window::Hann.values(5, Sampling::Symmetric)?;
    for (value, expected) in hann.iter().zip([0.0, 0.5, 1.0, 0.5, 0.0]) {
        assert!((value - expected).abs() < 1e-15);
    }

    let tapers = dpss(256, 4.0, 7)?;
    assert_eq!(tapers.count(), 7);
    assert!(tapers.concentrations()[0] > 0.999);
    println!("First taper concentration: {:.6}", tapers.concentrations()[0]);
    Ok(())
}
```

The arguments of `dpss` are the length, the time-bandwidth product and the number of
tapers. `concentrations` gives the share of the energy of each taper inside its
frequency band.
