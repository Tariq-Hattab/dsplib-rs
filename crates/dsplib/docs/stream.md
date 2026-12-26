# Read a channel window

Each row of a planar buffer holds one channel. A frame contains one
sample from each channel. Window indices start at zero. The output
follows the order in `channels`, even when it reverses the input.

```rust
use dsplib::{Planar, SampleSource, SampleWindow};

fn main() -> Result<(), dsplib::DspError> {
    let mut data = Planar::new(&[1., 2., 3., 10., 20., 30.], 2)?;
    let window = SampleWindow { channels: vec![1, 0], start_sample: 1, sample_count: 2 };
    let block = data.read_window(&window)?;
    assert_eq!(block.samples, [20., 30., 2., 3.]);
    Ok(())
}
```
