# Get started with dsplib-spectrum

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-spectrum = { path = "../dsplib-rs/crates/dsplib-spectrum" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Measure the power in a band

The signal is a 10 Hz wave. The band from 8 Hz to 12 Hz holds almost all the power
between 4 Hz and 30 Hz.

```rust
use dsplib_spectrum::{DspError, FrequencyBand, SpectrumOptions, band_power, welch};
use std::f64::consts::TAU;

fn main() -> Result<(), DspError> {
    let rate = 128.0;
    let signal: Vec<f64> = (0..1024).map(|i| (TAU * 10.0 * f64::from(i) / rate).sin()).collect();
    let spectrum = welch(&signal, &SpectrumOptions::new(rate, 256))?;

    let band = |name: &str, low_hz, high_hz| FrequencyBand {
        name: name.into(),
        low_hz,
        high_hz,
    };
    let bands = [band("theta", 4.0, 8.0), band("alpha", 8.0, 12.0), band("beta", 12.0, 30.0)];
    let power = band_power(&spectrum.frequencies, &spectrum.power, &bands, true)?;
    assert!(power.bands[1] > 0.99);
    println!("Power from 8 to 12 Hz: {:.1}%", 100.0 * power.bands[1]);
    Ok(())
}
```

With `true`, `band_power` divides each band's power by the power from the
lowest band edge to the highest. This includes gaps between bands.

## Choose a spectrum

Use `periodogram` for one interval. With `welch`, longer segments give
closer frequency bins but fewer estimates to average. Use `multitaper`
to average several tapers over the same interval. If sample times are
uneven, pass the times and angular frequencies to `lombscargle`.

For two channels, use `csd` to keep the phase difference. Use `coherence`
to compare their relationship across frequencies. Average several segments
because one segment alone gives unit coherence wherever both have power.
