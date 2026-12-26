# Read frequency bins

Use `welch` to average overlapping segments of uniformly sampled
data. Use `lombscargle` for irregular sample times. Here each
segment spans half a second, so adjacent frequency bins are 2 Hz apart.

```rust
use dsplib::{SpectrumOptions, welch};

fn main() -> Result<(), dsplib::DspError> {
    let signal: Vec<_> = [1., 0., -1., 0.].into_iter().cycle().take(128).collect();
    let result = welch(&signal, &SpectrumOptions::new(64., 32))?;
    assert_eq!(result.frequencies[1], 2.);
    assert_eq!(result.frequencies[8], 16.);
    assert!(result.power[8] > result.power[7]);
    Ok(())
}
```
