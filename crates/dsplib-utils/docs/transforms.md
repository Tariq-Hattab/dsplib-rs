# Measure changes within each channel

Use `rectify` for absolute values and `derivative` for a rate of change.
Each returns a new `PlanarBuf` with the same shape
as the input. Supply one contiguous row of finite samples per channel.

The first channel rises by one unit every half second. The second falls
by two. The first derivative therefore gives rates of 2 and −4 units
per second. The two order arguments request one derivative and allow
at most one.

```rust
use dsplib_utils::{DspError, Planar, SignalBlockLimits, derivative, rectify};
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), DspError> {
    let input = Planar::new(&[0.0, 1.0, 2.0, 4.0, 2.0, 0.0], 2)?;
    let limits = SignalBlockLimits {
        max_channels: 2,
        max_frames: 3,
        max_block_bytes: 48,
    };
    let cancel = AtomicBool::new(false);
    let rates = derivative(input, &limits, 1, 1, 0.5, &cancel)?;
    assert_eq!(rates.channel(0), &[2.0, 2.0, 2.0]);
    assert_eq!(rates.channel(1), &[-4.0, -4.0, -4.0]);

    let magnitudes = rectify(rates.view(), &limits, &cancel)?;
    assert_eq!(magnitudes.channel(1), &[4.0, 4.0, 4.0]);
    Ok(())
}
```

The derivative uses one-sided differences at the ends and centered
differences inside. Rectifying the rates gives the size of each change
without its sign.

The byte limit applies to each array separately. Here six `f64` samples
take 48 bytes.
