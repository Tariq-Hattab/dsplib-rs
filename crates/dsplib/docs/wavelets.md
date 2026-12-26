# Inspect a wavelet

Look up a discrete wavelet by name before choosing a filter length.
The Haar wavelet uses two taps. The fourth Daubechies wavelet uses
eight, so more samples near each end depend on the boundary mode.

```rust
use dsplib::wavelet_properties;

fn main() {
    let haar = wavelet_properties("haar").expect("Haar wavelet");
    let db4 = wavelet_properties("db4").expect("Daubechies wavelet");
    assert_eq!(haar.filter_length, Some(2));
    assert_eq!(db4.filter_length, Some(8));
}
```

Use `wavelet_catalog` to list the choices. To decompose samples, pass
`DwtWavelet::Daubechies(4)` and a boundary mode to `dwt`.
