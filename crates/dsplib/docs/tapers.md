# Choose the window endpoints

For a symmetric Hann window, both ends are zero. The periodic form
omits the repeated endpoint. Use the symmetric form for a filter
design and the periodic form for a Fourier spectrum.

```rust
use dsplib::{DspError, Sampling, Window};

fn main() -> Result<(), DspError> {
    let symmetric = Window::Hann.values(9, Sampling::Symmetric)?;
    let periodic = Window::Hann.values(8, Sampling::Periodic)?;
    assert_eq!(periodic, symmetric[..8]);
    assert!(periodic[7] > 0.0);
    Ok(())
}
```
