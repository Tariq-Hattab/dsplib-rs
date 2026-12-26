# Keep the coarse signal

For one level, pass both outputs from `dwt()` to `idwt` with
the same wavelet and boundary mode. Passing `None` for the details
keeps only the coarse signal. Use `wavedec` for multiple levels.

```rust
use dsplib::{DwtMode, DwtWavelet, dwt, idwt};

fn main() -> Result<(), dsplib::DspError> {
    let haar = DwtWavelet::Daubechies(1);
    let mode = DwtMode::Symmetric;
    let (low, _) = dwt(&[1., 5., 2., 8.], haar, mode)?;
    let coarse = idwt(Some(&low), None, haar, mode)?;
    assert!((coarse[0] - 3.).abs() < 1e-12);
    assert!((coarse[2] - 5.).abs() < 1e-12);
    Ok(())
}
```
