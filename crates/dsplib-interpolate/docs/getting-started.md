# Get started with dsplib-interpolate

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-interpolate = { path = "../dsplib-rs/crates/dsplib-interpolate" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Read a signal between its samples

`interp1d` takes samples at the positions 0, 1, 2 and so on.

```rust
use dsplib_interpolate::{DspError, Interp1dKind, interp1d};

fn main() -> Result<(), DspError> {
    let samples = [0.0, 1.0, 4.0, 9.0];
    let line = interp1d(&samples, &[1.5], Interp1dKind::Linear)?;
    assert_eq!(line, [2.5]);

    // The samples are squares, which a cubic spline follows.
    let curve = interp1d(&samples, &[1.5], Interp1dKind::Cubic)?;
    assert!((curve[0] - 2.25).abs() < 1e-12);
    println!("At 1.5, linear gives {} and cubic gives {}", line[0], curve[0]);
    Ok(())
}
```

A position outside the samples returns an error.
