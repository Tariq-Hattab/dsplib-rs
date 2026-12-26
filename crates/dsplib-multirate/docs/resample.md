# Resample a stream

For a long, continuous signal, `resample_stream` reads enough input for each
output window, including the neighboring samples the filter needs. Use one
call per continuous segment so the filter reflects samples only at the segment
ends.

Store all samples of the first channel together, then those of the next
channel. The callback receives rows in the order given by `channels`.
Its start index counts output frames from zero. Divide that index
by the output rate in hertz to get the time in seconds from the segment start.

Here one channel holds one second of samples at 256 Hz. The output at 128 Hz
has 128 samples. The rate ratio reduces to 1/2, so the filter needs
`20 * 2 + 1 = 41` taps. The example sets that limit explicitly.

```rust
use dsplib_multirate::{DspError, Planar, StreamResample, Window, resample_stream};
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), DspError> {
    let samples = [1.0; 256];
    let mut source = Planar::new(&samples, 1)?;
    let request = StreamResample {
        input_rate_hz: 256.0,
        output_rate_hz: 128.0,
        window: Window::Kaiser { beta: 5.0 },
        max_taps: 41,
        window_frames: 48,
        read_ahead: 1,
    };
    let cancel = AtomicBool::new(false);
    let mut positions = Vec::new();
    let count = resample_stream(&mut source, &[0], &request, &cancel, |start, block| {
        positions.push((start, block.frames()));
        Ok(())
    })?;
    assert_eq!(positions, [(0, 48), (48, 48), (96, 32)]);
    assert_eq!(count, 128);
    Ok(())
}
```

The callback borrows one block until it returns. Process the samples in the
callback or copy them for later use. If a later read fails, earlier callbacks
have already run.
`window_frames` counts output frames per channel. The last window can be
shorter. For an FFT resample, pass the whole segment to `resample_segment`.

Use `resampled_frames` to size the destination once for the whole segment.
Rounding each window separately can change the total. The factor-based
`resample_poly` rounds up instead, so five input frames at half the rate
give three frames there and two in this stream.

Each selected channel must have the same length and at least two frames.
Split at gaps before calling the function. A nonfinite output stops the stream.
