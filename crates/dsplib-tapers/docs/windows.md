# Choose and apply a taper

Use a symmetric window for a filter with matching ends. For one
spectrum, multiply sample `i` by weight `i` of a periodic window before the Fourier transform. A periodic Hann window of length
four omits the final zero of a symmetric window of length five.

```rust
use dsplib_tapers::{DspError, Sampling, Window};

fn main() -> Result<(), DspError> {
    let mut samples = [2.0, 2.0, 2.0, 2.0];
    let weights = Window::Hann.values(samples.len(), Sampling::Periodic)?;
    for (sample, weight) in samples.iter_mut().zip(weights) {
        *sample *= weight;
    }
    for (value, expected) in samples.iter().zip([0.0, 1.0, 2.0, 1.0]) {
        assert!((value - expected).abs() < 1e-14);
    }
    Ok(())
}
```

## Several spectra from one segment

Use discrete prolate spheroidal sequences (DPSS) to estimate a spectrum
with several tapers. Apply each taper to the original segment, then
combine the power estimates. Each concentration is the fraction of
energy inside the chosen band for the taper at the same index.

For symmetric tapers, multiply the duration in seconds by the
half-bandwidth in hertz to get the time-bandwidth product. At 128 Hz,
256 samples span two seconds for this calculation. A half-bandwidth
of 2 Hz gives a product of 4.

```rust
use dsplib_tapers::{DspError, dpss};

fn main() -> Result<(), DspError> {
    let set = dpss(256, 4.0, 7)?;
    assert_eq!(set.half_bandwidth() * 128.0, 2.0);
    for taper in set.tapers() {
        let energy: f64 = taper.iter().map(|x| x * x).sum();
        assert!((energy - 1.0).abs() < 1e-12);
    }
    Ok(())
}
```

Use `dpss_sampled` for periodic DPSS. It drops the last sample of a
symmetric set one sample longer and keeps that set's concentrations.
The truncated tapers can have less than unit energy. Use `dpss_windows`
to choose the normalization, or `dpss_interpolated` to approximate long
tapers from a shorter set.
