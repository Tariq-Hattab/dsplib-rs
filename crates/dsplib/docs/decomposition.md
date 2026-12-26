# Compare channels

Use `pca` on rows of channels, or `FittedPca` on rows of observations.
For independent sources use `ica`. For nonnegative factors use `Nmf`.
To inspect channel overlap before fitting, `channel_gram` sums the
pairwise products over time without subtracting means.

```rust
use dsplib::{Planar, channel_gram};

fn main() -> Result<(), dsplib::DspError> {
    let data = Planar::new(&[1., 2., 3., 2., 0., 1.], 2)?;
    let gram = channel_gram(data)?;
    assert_eq!(gram[(0, 0)], 14.);
    assert_eq!(gram[(0, 1)], 5.);
    Ok(())
}
```
