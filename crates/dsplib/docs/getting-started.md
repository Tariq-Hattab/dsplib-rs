# Get started with dsplib

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib = { path = "../dsplib-rs/crates/dsplib" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Remove power line noise and check the spectrum

A 10 Hz signal sits under stronger 60 Hz noise. The example checks that
the peak of the Welch spectrum shifts from 60 Hz to 10 Hz after filtering.

```rust
use dsplib::filter::iir::design::{Band, Family, IirDesign};
use dsplib::{DspError, Padding, Planar, SpectrumOptions, iir_segment, welch};
use std::f64::consts::TAU;
use std::sync::atomic::AtomicBool;

/// The frequency with the most power.
fn strongest(signal: &[f64], rate: f64) -> Result<f64, DspError> {
    let spectrum = welch(signal, &SpectrumOptions::new(rate, 500))?;
    let bins = spectrum.frequencies.iter().zip(&spectrum.power);
    let peak = bins.max_by(|a, b| a.1.total_cmp(b.1));
    Ok(peak.map_or(0.0, |(&hz, _)| hz))
}

fn main() -> Result<(), DspError> {
    let rate = 500.0;
    let signal: Vec<f64> = (0..2000)
        .map(|i| f64::from(i) / rate)
        .map(|t| (TAU * 10.0 * t).sin() + 3.0 * (TAU * 60.0 * t).sin())
        .collect();
    assert_eq!(strongest(&signal, rate)?, 60.0);

    let lowpass = IirDesign {
        family: Family::Butterworth,
        band: Band::Lowpass { cutoff_hz: 30.0 },
        order: 4,
    }
    .spec(rate, Padding::Odd, 100)?;
    let clean = iir_segment(Planar::new(&signal, 1)?, &lowpass, &AtomicBool::new(false))?;
    let peak = strongest(clean.channel(0), rate)?;
    assert_eq!(peak, 10.0);
    println!("Peak after filtering: {peak} Hz");
    Ok(())
}
```

`iir_segment` runs the filter forward and backward, so the output has no delay.
