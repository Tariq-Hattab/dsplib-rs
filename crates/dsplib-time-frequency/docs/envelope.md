# Measure the envelope of a tone

## Choose a transform

- Use [`spectrogram`] for a fixed window. Its rows are frequencies in
  hertz and its columns are window centers in seconds.
- Use [`ShortTimeFft`] for forward and inverse transforms.
  Keep the complex coefficients for reconstruction.
- Use [`CwtPlan`] for wavelets at several scales. For a discrete split
  into approximations and details, use [`dwt`].
- For one narrow band, [`envelope`] gives an amplitude per sample.
  [`instantaneous_frequency`] gives hertz between consecutive samples.

## Read the amplitude

The envelope is the magnitude of the analytic signal. This sequence contains
two complete cycles of a cosine with amplitude 2. Its envelope stays at 2 even
where the cosine crosses zero.

```rust
use dsplib_time_frequency::{DspError, envelope};

fn main() -> Result<(), DspError> {
    let signal = [2.0, 0.0, -2.0, 0.0, 2.0, 0.0, -2.0, 0.0];
    let amplitude = envelope(&signal)?;
    assert_eq!(amplitude.len(), signal.len());
    assert!(amplitude.iter().all(|a| (a - 2.0).abs() < 1e-12));
    Ok(())
}
```

The output has the input's units. To examine one frequency band, isolate
it before computing the envelope. The FFT treats the segment as one period.
A jump between its ends can distort the envelope near both boundaries.
Process segments on opposite sides of a gap separately.

For a single band, `instantaneous_phase` gives one angle per sample.
`instantaneous_frequency` uses the change in phase between samples, so
eight samples give seven frequency estimates. Near zero amplitude,
small changes in the signal can cause large jumps in phase.
