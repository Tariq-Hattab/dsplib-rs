# Select correlated pairs

Pass one contiguous row per variable. The second argument to
`UnitRows::new` is the number of observations per row. Constant
rows have no correlation. `EdgeRule::AtLeast` selects both directions
of a matching pair and omits the diagonal.

```rust
use dsplib::{BlockCorrelation, CorrelationMethod, CpuCorrelation, EdgeRule, UnitRows};

fn main() -> Result<(), dsplib::DspError> {
    let x = [1., 2., 3., 2., 4., 6., 3., 2., 1.];
    let rows = UnitRows::new(&x, 3, CorrelationMethod::Pearson)?;
    let pairs = CpuCorrelation::default().edges(&rows.rows(), EdgeRule::AtLeast(0.9))?;
    assert_eq!(pairs.offsets, [0, 1, 2, 2]);
    assert_eq!(pairs.columns, [1, 0]);
    Ok(())
}
```
