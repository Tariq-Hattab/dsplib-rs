# Remove a piecewise trend

Use `detrend_pieces` for a single channel with known changes in slope.
Each breakpoint starts a new fit. For several channels or a polynomial
basis, see `detrend()` and `robust_detrend`.

```rust
use dsplib::detrend_pieces;

fn main() -> Result<(), dsplib::DspError> {
    let mut x = [0., 2., 4., 9., 8., 7.];
    detrend_pieces(&mut x, &[3])?;
    assert_eq!(x, [0.; 6]);
    Ok(())
}
```
