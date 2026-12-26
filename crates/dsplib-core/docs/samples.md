# Read channels and windows

A frame holds one sample from each channel. `Planar` groups the `f64`
samples by channel. Each channel needs the same number of frames.
If the device delivers interleaved frames, convert them once with
`Interleaved::to_planar`.

The input has two channels and three frames. A window selects the last two
frames and reverses the channel order.

```rust
use dsplib_core::{DspError, Interleaved, SampleSource, SampleWindow};

fn main() -> Result<(), DspError> {
    let frames = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
    let mut data = Interleaved::new(&frames, 2)?.to_planar();
    assert_eq!(data.view().channel(0), &[1.0, 2.0, 3.0]);

    let window = data.read_window(&SampleWindow {
        channels: vec![1, 0],
        start_sample: 1,
        sample_count: 2,
    })?;
    assert_eq!(window.samples, [20.0, 30.0, 2.0, 3.0]);
    Ok(())
}
```

Channel and sample indices start at zero. The window holds a copy of the samples.
For repeated reads, `read_window_into` lets the source reuse a buffer.
For a source that stores whole records, `read_window_aligned` expands the
read to record boundaries and returns only the samples inside the window.
Implement `SampleSource` for other storage formats. Store the sample rate,
units and gaps separately from the samples.

## Process a sequence of windows

Use `each_span` to read on a separate thread while processing earlier
samples. Each range includes its start and excludes its end. The callback
receives the range's index and a block whose rows follow the order in `channels`.
Return the block's storage for a later read.

```rust
use dsplib_core::{DspError, Planar, each_span};

fn main() -> Result<(), DspError> {
    let mut source = Planar::new(&[1.0, 2.0, 3.0, 4.0, 5.0], 1)?;
    let mut sums = [0.0; 2];
    each_span(&mut source, &[0], &[0..3, 3..5], 1, |index, block| {
        sums[index] = block.channel(0).iter().sum::<f64>();
        Ok::<_, DspError>(block.into_samples())
    })?;
    assert_eq!(sums, [6.0, 9.0]);
    Ok(())
}
```

The fourth argument limits how many completed reads can wait in the
queue. A value of zero also allows one waiting block.
