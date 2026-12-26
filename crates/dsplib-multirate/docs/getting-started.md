# Get started with dsplib-multirate

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-multirate = { path = "../dsplib-rs/crates/dsplib-multirate" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Halve the sampling rate

`resample_poly` filters a 4 Hz tone before reducing the sampling rate
from 200 Hz to 100 Hz. The tone stays at 4 Hz.

```rust
use dsplib_multirate::{
    DspError, Planar, PolyphaseFilter, PolyphasePadding, Window, resample_poly,
};
use std::f64::consts::TAU;
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), DspError> {
    let wave = |rate: f64, count: u32| -> Vec<f64> {
        (0..count).map(|i| (TAU * 4.0 * f64::from(i) / rate).sin()).collect()
    };
    let samples = wave(200.0, 400);
    let output = resample_poly(
        Planar::new(&samples, 1)?,
        1,
        2,
        PolyphaseFilter::Window(Window::Kaiser { beta: 5.0 }),
        PolyphasePadding::Constant(0.0),
        &AtomicBool::new(false),
    )?;
    let expected = wave(100.0, 200);
    assert_eq!(output.frames(), 200);
    for (value, wave) in output.channel(0)[20..180].iter().zip(&expected[20..180]) {
        assert!((value - wave).abs() < 1e-2);
    }
    println!("{} samples at 100 Hz", output.frames());
    Ok(())
}
```

Zero padding affects the edges, so the comparison skips 20 output samples
at each end.

## Choose a resampling method

Use `resample_poly` for integer factors and a choice of edge padding.
It rounds the output length up. For a continuous segment with known rates
in hertz, `resample_segment` rounds to the nearest frame, with ties to even.
Use `resample_stream` for the same polyphase result in smaller windows.

Use `fourier_resample` to resample one period to an exact sample count.
A jump between the ends can cause ringing.
Use `downsample` alone only when the signal already fits below the new
Nyquist frequency.
