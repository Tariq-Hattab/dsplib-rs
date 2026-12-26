# Integrate sampled values

Pass evenly spaced samples to `integrate::simpson` followed by the time
between samples. At 2 Hz, the samples of `t²` fall at 0, 0.5 and 1 second.

```rust
use dsplib_utils::integrate::simpson;

fn main() {
    let rate = 2.0;
    let area = simpson(&[0.0, 0.25, 1.0], 1.0 / rate);
    assert!((area - 1.0 / 3.0).abs() < 1e-15);
}
```

Pass at least one sample. With one sample, `simpson` returns zero.
With two, it uses the trapezoidal rule.
