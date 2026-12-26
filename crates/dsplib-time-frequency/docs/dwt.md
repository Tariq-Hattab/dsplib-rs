# Reconstruct a signal from wavelet coefficients

The Haar wavelet (`db1`) separates each pair into an approximation
and a detail. Dropping the details replaces each pair with its mean.

```rust
use dsplib_time_frequency::{DspError, DwtWavelet};
use dsplib_time_frequency::dwt::{DwtMode, dwt, idwt};

fn main() -> Result<(), DspError> {
    let signal = [1.0, 3.0, 5.0, 7.0];
    let wavelet = DwtWavelet::Daubechies(1);
    let mode = DwtMode::Symmetric;
    let (approximation, detail) = dwt(&signal, wavelet, mode)?;
    let restored = idwt(Some(&approximation), Some(&detail), wavelet, mode)?;
    let coarse = idwt(Some(&approximation), None, wavelet, mode)?;
    assert_eq!(restored.len(), signal.len());
    for (actual, expected) in restored.iter().zip(signal) {
        assert!((actual - expected).abs() < 1e-12);
    }
    assert_eq!(coarse.len(), signal.len());
    for (actual, expected) in coarse.iter().zip([2.0, 2.0, 6.0, 6.0]) {
        assert!((actual - expected).abs() < 1e-12);
    }
    Ok(())
}
```

Use the same wavelet and extension mode in both directions. Keep the
original sample count for odd-length inputs. The inverse can return an
extra sample at the end.
