# Choose a wavelet representation

`dsplib-wavelets` supplies filters and sampled wavelets.
`dsplib-time-frequency` applies them to signals.

| Input to the transform | API |
| --- | --- |
| Fixed filters for a discrete decomposition | `DwtWavelet` |
| Frequency response at each scale | `WaveletFamily` or a custom `CwtWavelet` |
| A wavelet sampled on its own time grid | `SampledWavelet` |
| A complex wavelet at each frequency in hertz | `morlet` |

## Sample a shape

`sampled_values` returns complex values followed by their time grid.
The precision is the exponent in the point count. A precision of 8
gives 256 points. The grid describes the wavelet in its own units.

```rust
use dsplib_wavelets::{DspError, SampledWavelet};

fn main() -> Result<(), DspError> {
    let (values, grid) = SampledWavelet::MexicanHat.sampled_values(8)?;
    assert_eq!(values.len(), 256);
    assert_eq!(grid.len(), values.len());
    assert!(values.iter().all(|z| z.im == 0.0));
    Ok(())
}
```

## Choose frequencies in hertz

Pass the recording's sampling rate and one or more frequencies to
`morlet`. Supply a single cycle count for the whole bank or one per
frequency. With `sigma` set to `None` and a fixed cycle count, the
lower frequency has a longer wavelet. More cycles give a longer
time window and a narrower frequency band.

```rust
use dsplib_wavelets::{DspError, morlet};

fn main() -> Result<(), DspError> {
    let bank = morlet(256.0, &[8.0, 16.0], &[5.0], None, true)?;
    assert_eq!(bank.len(), 2);
    assert!(bank[0].len() > bank[1].len());
    for wavelet in bank {
        assert_eq!(wavelet.len() % 2, 1);
        assert_eq!(wavelet[wavelet.len() / 2].im, 0.0);
    }
    Ok(())
}
```

The bank follows the frequency order. Each vector holds complex samples
with time zero at its middle index. The last argument enables the
zero-mean correction.
