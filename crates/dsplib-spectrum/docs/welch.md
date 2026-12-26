# Find a tone in a Welch spectrum

## Choose an estimate

- For regular samples, [`periodogram`] uses one segment. [`welch()`] averages
  shorter segments to reduce variation between estimates. [`multitaper()`]
  combines several tapers over the same interval.
- For uneven sample times, [`lombscargle()`] accepts angular frequencies.
  Multiply hertz by `2π` when the times are in seconds.
- For two channels, [`csd()`] keeps the phase difference. [`coherence`]
  measures how consistently the channels vary together at each frequency.

## Find the strongest bin

The signal below contains two seconds of an 8 Hz sinusoid sampled at 128 Hz. A
segment of 128 samples gives 1 Hz bin spacing. The default half-segment
overlap gives three complete segments. The defaults remove the mean of each
segment, apply a periodic Hann taper and average the three one-sided densities.

```rust
use dsplib_spectrum::{DspError, SpectrumOptions, welch};
use std::f64::consts::TAU;

fn main() -> Result<(), DspError> {
    let rate = 128.0;
    let signal: Vec<_> = (0..256)
        .map(|i| (TAU * 8.0 * f64::from(i) / rate).sin())
        .collect();
    let spectrum = welch(&signal, &SpectrumOptions::new(rate, 128))?;
    let peak = spectrum
        .frequencies
        .iter()
        .zip(&spectrum.power)
        .max_by(|a, b| a.1.total_cmp(b.1));
    assert_eq!(peak.map(|(&hz, _)| hz), Some(8.0));
    assert_eq!(spectrum.averages, 3);
    Ok(())
}
```

`power[i]` is the power spectral density at `frequencies[i]` in squared
signal units per hertz. To estimate the power in a frequency band,
integrate the density over that band with `band_power`. A single bin's
density depends on the taper and segment length.

`welch` requires finite input and at least one complete segment. It drops any
incomplete segment at the end. `WelchPlan` keeps the taper and FFT plan
between calls. For multichannel input, `welch_channels` splits the data
at gaps when the NaN positions match across all channels.

## Choose the segment length

With the default transform length, divide the sampling rate by the segment
length to get the bin spacing in hertz. In the example, using 256 samples
would give 0.5 Hz spacing and only one segment. Increasing only the transform
length adds bins but leaves the observation time unchanged.

## Separate nearby peaks

`find_peaks_with` measures distance in array positions. With 0.5 Hz
between bins, a minimum separation of 1.5 Hz requires three bins.
The peaks at bins 1 and 3 are too close, so the taller one survives.

```rust
use dsplib_spectrum::{DspError, FindPeaksOptions, find_peaks_with};

fn main() -> Result<(), DspError> {
    let power = [0.0, 2.0, 0.0, 5.0, 0.0, 0.0, 3.0, 0.0];
    let bin_hz = 0.5;
    let options = FindPeaksOptions {
        distance: Some(1.5 / bin_hz),
        ..Default::default()
    };
    let peaks = find_peaks_with(&power, &options)?;
    assert_eq!(peaks.peaks, [3, 6]);
    for bin in peaks.peaks {
        println!("{} Hz", bin as f64 * bin_hz);
    }
    Ok(())
}
```
