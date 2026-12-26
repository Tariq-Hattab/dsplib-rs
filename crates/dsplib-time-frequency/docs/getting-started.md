# Get started with dsplib-time-frequency

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-time-frequency = { path = "../dsplib-rs/crates/dsplib-time-frequency" }
```

Save one example at a time in `src/main.rs` and run `cargo run`.

## Follow the frequency of a signal

`instantaneous_frequency` gives the frequency at each step between two samples.

```rust
use dsplib_time_frequency::{DspError, instantaneous_frequency};
use std::f64::consts::TAU;

fn main() -> Result<(), DspError> {
    let rate = 128.0;
    let signal: Vec<f64> = (0..128).map(|i| (TAU * 8.0 * f64::from(i) / rate).cos()).collect();
    let frequency = instantaneous_frequency(&signal, rate)?;
    assert!(frequency.iter().all(|hz| (hz - 8.0).abs() < 1e-9));
    println!("First frequency estimate: {:.2} Hz", frequency[0]);
    Ok(())
}
```

For a signal with several tones, isolate the band of interest before
estimating its instantaneous frequency.

## Choose a transform

For several frequencies at once, use `spectrogram`. Short windows locate
changes in time more closely. Longer windows help separate nearby tones.
Set the overlap in samples to control how far the window moves each step.
The output stores all times for the first frequency, then all times for
the next frequency.

Use `CwtPlan` when the wavelet duration should vary with scale. To reconstruct
the signal after editing coefficients, use `ShortTimeFft` with complex
coefficients or a discrete wavelet transform with its inverse.

## Track a change in frequency

The first second contains a 1 Hz tone and the second contains a 2 Hz
tone. At 8 Hz, two windows of eight samples with no overlap separate
the tones in time. Each frequency row holds one value per window.

```rust
use dsplib_time_frequency::{CrossSpectrumOptions, DspError, SpectrogramMode, spectrogram};

fn main() -> Result<(), DspError> {
    let samples: Vec<f64> = (0..16)
        .map(|i| {
            let hz = if i < 8 { 1.0 } else { 2.0 };
            (std::f64::consts::TAU * hz * f64::from(i) / 8.0).sin()
        })
        .collect();
    let mut options = CrossSpectrumOptions::new(8.0, vec![1.0; 8]);
    options.noverlap = Some(0);
    let result = spectrogram(&samples, &options, SpectrogramMode::Psd)?;
    assert_eq!(result.times, [0.5, 1.5]);
    let times = result.times.len();
    let row = |k: usize| &result.values[k * times..(k + 1) * times];
    assert!(row(1)[0].re > row(2)[0].re);
    assert!(row(2)[1].re > row(1)[1].re);
    println!("1 Hz power density: {:.2} then {:.2}", row(1)[0].re, row(1)[1].re);
    Ok(())
}
```
