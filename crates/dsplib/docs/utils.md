# Integrate a signal

Use Simpson's rule for equally spaced samples. The spacing in seconds
is the reciprocal of the sampling rate in hertz.

```rust
use dsplib::utils::integrate::simpson;

fn main() {
    let area = simpson(&[0., 1., 2., 3., 4.], 0.25);
    assert_eq!(area, 2.);
}
```
