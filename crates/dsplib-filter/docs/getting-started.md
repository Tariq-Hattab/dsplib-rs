# Get started with dsplib-filter

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-filter = { path = "../dsplib-rs/crates/dsplib-filter" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Remove a fast oscillation

The signal is a 2 Hz wave with a 60 Hz wave on top. A Butterworth low-pass filter at 10
Hz keeps the slow wave.

```rust
use dsplib_filter::butterworth::butter;
use dsplib_filter::primitives::design::iir::{BandType, Domain, IirCoefficients, IirOutput};
use dsplib_filter::{DspError, sosfilt};
use std::f64::consts::TAU;

fn main() -> Result<(), DspError> {
    let rate = 256.0;
    let fast: Vec<f64> = (0..512).map(|i| (TAU * 60.0 * f64::from(i) / rate).sin()).collect();
    let slow: Vec<f64> = (0..512).map(|i| (TAU * 2.0 * f64::from(i) / rate).sin()).collect();
    let signal: Vec<f64> = fast.iter().zip(&slow).map(|(a, b)| a + b).collect();

    let domain = Domain::Sampled { sample_rate_hz: rate };
    let design = butter(4, &[10.0], BandType::Lowpass, domain, IirOutput::Sos)?;
    let IirCoefficients::Sos(sections) = design else {
        unreachable!("the output is second-order sections");
    };
    let filtered = sosfilt(&sections, &signal, None)?.output;
    let expected = sosfilt(&sections, &slow, None)?.output;
    let rest = filtered[256..].iter().zip(&expected[256..]);
    let mut error = 0.0_f64;
    for (actual, reference) in rest {
        let difference = (actual - reference).abs();
        assert!(difference < 1e-3);
        error = error.max(difference);
    }
    println!("Maximum difference after one second: {error:.6}");
    Ok(())
}
```

`sosfilt` delays the signal. For a filter without delay, use `filter_segment` with a
direction that runs forward and backward.

## Choose a filter

Use a notch for a narrow interfering tone and a low-pass filter to remove
a range of high frequencies. A centered moving average smooths a trace but
needs future samples. For live data, use a causal filter such as `sosfilt`.

Keep separate filter states for each channel. Carry the state across blocks
of one continuous signal and reset it at a gap. For offline data, filtering
forward and backward cancels the phase shift and squares the magnitude
response. Check the combined response when choosing the cutoff.
