// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of `spectrum::welch` that use only the public API.

use dsplib_spectrum::{
    Average, Detrend, Scaling, Spectrum, SpectrumOptions, Window, periodogram, welch,
};

const RATE: f64 = 1000.0;

/// Uniform noise on `[-sqrt(3), sqrt(3)]`, whose variance is exactly one.
///
/// Deterministic, so a tolerance that holds once holds every run.
/// Consecutive samples are uncorrelated, the only property under test.
fn noise(length: usize, seed: u64) -> Vec<f64> {
    let mut state = seed | 1;
    let span = 3.0_f64.sqrt();
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
            span * (2.0 * unit - 1.0)
        })
        .collect()
}

fn tone(frequency: f64, amplitude: f64, length: usize, phase: f64) -> Vec<f64> {
    (0..length)
        .map(|index| {
            amplitude * (2.0 * std::f64::consts::PI * frequency * index as f64 / RATE + phase).cos()
        })
        .collect()
}

fn peak(spectrum: &Spectrum) -> (f64, f64) {
    let bin = spectrum
        .power
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(bin, _)| bin)
        .unwrap();
    (spectrum.frequencies[bin], spectrum.power[bin])
}

#[test]
fn the_frequency_axis_runs_from_dc_to_nyquist() {
    let signal = noise(4096, 7);
    let spectrum = welch(&signal, &SpectrumOptions::new(RATE, 256)).unwrap();
    assert_eq!(spectrum.power.len(), 129);
    assert_eq!(spectrum.frequencies.len(), 129);
    assert_eq!(spectrum.frequencies[0], 0.0);
    assert_eq!(spectrum.frequencies[128], RATE / 2.0);
    assert!((spectrum.resolution - RATE / 256.0).abs() < 1e-12);
    // 4096 samples, segments of 256 advancing by 128.
    assert_eq!(spectrum.averages, 31);
}

#[test]
fn white_noise_has_a_flat_density_at_twice_the_variance_over_the_rate() {
    // Unit-variance white noise has expected density 2 / rate between zero and Nyquist.
    let signal = noise(1 << 17, 12345);
    let spectrum = welch(&signal, &SpectrumOptions::new(RATE, 1024)).unwrap();
    let expected = 2.0 / RATE;
    let mean: f64 = spectrum.power.iter().sum::<f64>() / spectrum.power.len() as f64;
    assert!(
        (mean / expected - 1.0).abs() < 0.03,
        "mean density {mean} against {expected} over {} segments",
        spectrum.averages
    );
}

#[test]
fn a_density_integrates_to_the_variance() {
    // The integrated density estimates the variance of this centered noise.
    let signal = noise(1 << 16, 99);
    let spectrum = welch(&signal, &SpectrumOptions::new(RATE, 2048)).unwrap();
    let area: f64 = spectrum.power.iter().sum::<f64>() * spectrum.resolution;
    assert!(
        (area - 1.0).abs() < 0.03,
        "the density integrated to {area}"
    );
}

#[test]
fn a_tone_reads_its_own_power_in_the_spectrum_scaling() {
    // A cosine of amplitude A has mean square A^2 / 2 over complete cycles.
    // Each taper tested here should give that value at the peak.
    for window in [Window::Rectangular, Window::Hann, Window::Hamming] {
        let mut options = SpectrumOptions::new(RATE, 1024);
        options.window = window;
        options.scaling = Scaling::Spectrum;
        options.detrend = Detrend::None;
        // The tone completes 105 cycles per segment, placing its peak exactly on bin 105.
        let signal = tone(105.0 * RATE / 1024.0, 2.0, 8192, 0.3);
        let spectrum = welch(&signal, &options).unwrap();
        let (frequency, power) = peak(&spectrum);
        assert_eq!(frequency, 105.0 * RATE / 1024.0);
        assert!(
            (power - 2.0).abs() < 1e-9,
            "{window:?} read {power} for a tone whose power is 2.0"
        );
    }
}

#[test]
fn a_flat_top_taper_reads_an_off_bin_tone_from_one_bin() {
    // The peak bin of a flat-top window gives the tone's amplitude even between
    // bin centers.
    let mut options = SpectrumOptions::new(RATE, 1024);
    options.window = Window::FlatTop;
    options.scaling = Scaling::Spectrum;
    options.detrend = Detrend::None;
    // Half a bin off center is the worst case.
    let frequency = 100.0 + 0.5 * RATE / 1024.0;
    let signal = tone(frequency, 1.5, 8192, 0.0);
    let (_, power) = peak(&welch(&signal, &options).unwrap());
    let expected = 1.5 * 1.5 / 2.0;
    assert!(
        (power / expected - 1.0).abs() < 0.005,
        "flat-top read {power} against {expected}"
    );
}

#[test]
fn a_periodogram_is_welch_with_one_segment() {
    let signal = noise(4096, 5150);
    let options = SpectrumOptions::new(RATE, 4096);
    let direct = welch(&signal, &options).unwrap();
    let whole = periodogram(&signal, &SpectrumOptions::new(RATE, 64)).unwrap();
    assert_eq!(whole.averages, 1);
    assert_eq!(direct.power, whole.power);
}

#[test]
fn detrending_removes_the_low_frequency_power_of_a_ramp() {
    // Without detrending, a ramp shows up as strong power across the
    // bottom of the band.
    let length = 8192;
    let drift: Vec<f64> = tone(60.0, 1.0, length, 0.0)
        .iter()
        .enumerate()
        .map(|(index, value)| value + 40.0 * index as f64 / length as f64)
        .collect();

    let mut options = SpectrumOptions::new(RATE, 1024);
    options.detrend = Detrend::None;
    let raw = welch(&drift, &options).unwrap();
    options.detrend = Detrend::Linear;
    let flat = welch(&drift, &options).unwrap();

    assert!(
        flat.power[0] < raw.power[0] / 1e6,
        "DC went from {} to {}",
        raw.power[0],
        flat.power[0]
    );
    // Neither setting changes the 60 Hz tone.
    let bin = (60.0 / raw.resolution).round() as usize;
    assert!((flat.power[bin] / raw.power[bin] - 1.0).abs() < 1e-6);
}

#[test]
fn the_median_is_less_affected_by_contaminated_segments_than_the_mean() {
    // A few segments hold an offset hundreds of times larger than the signal.
    let length = 1 << 16;
    let segment = 1024;
    let mut signal = noise(length, 4242);
    for index in 0..(3 * segment) {
        signal[10 * segment + index] += 300.0;
    }

    let mut options = SpectrumOptions::new(RATE, segment);
    let mean = welch(&signal, &options).unwrap();
    options.average = Average::Median;
    let middle = welch(&signal, &options).unwrap();

    // Averaged across the band. With 127 segments a bin's own estimator
    // noise is around a tenth, which would dominate a worst-bin check.
    let clean = 2.0 / RATE;
    let band = 40..80;
    let width = band.len() as f64;
    let departure = |spectrum: &Spectrum| {
        band.clone()
            .map(|bin| (spectrum.power[bin] / clean - 1.0).abs())
            .sum::<f64>()
            / width
    };
    let mean_error = departure(&mean);
    let median_error = departure(&middle);
    println!("WELCH_ARTIFACT mean={mean_error:.3} median={median_error:.3}");
    assert!(
        median_error < 0.15,
        "the median was still {median_error} from clean"
    );
    assert!(
        median_error * 10.0 < mean_error,
        "median off by {median_error}, mean off by {mean_error}"
    );
}

#[test]
fn the_two_estimators_agree_when_every_segment_is_clean() {
    // On clean noise the median average matches the mean only when its bias
    // correction is right.
    let signal = noise(1 << 17, 31337);
    let mut options = SpectrumOptions::new(RATE, 512);
    let mean = welch(&signal, &options).unwrap();
    options.average = Average::Median;
    let middle = welch(&signal, &options).unwrap();
    let ratio: f64 = mean
        .power
        .iter()
        .zip(&middle.power)
        .map(|(left, right)| right / left)
        .sum::<f64>()
        / mean.power.len() as f64;
    assert!(
        (ratio - 1.0).abs() < 0.02,
        "the median sat at {ratio} of the mean"
    );
}

#[test]
fn zero_padding_refines_the_axis_without_changing_the_power() {
    // Zero padding interpolates the spectrum and keeps its total power.
    let signal = tone(77.0, 1.0, 8192, 0.9);
    let mut options = SpectrumOptions::new(RATE, 512);
    options.detrend = Detrend::None;
    let plain = welch(&signal, &options).unwrap();
    options.padded_length = Some(2048);
    let padded = welch(&signal, &options).unwrap();

    assert_eq!(padded.power.len(), 1025);
    assert!((padded.resolution - plain.resolution / 4.0).abs() < 1e-12);
    let plain_area: f64 = plain.power.iter().sum::<f64>() * plain.resolution;
    let padded_area: f64 = padded.power.iter().sum::<f64>() * padded.resolution;
    assert!(
        (padded_area / plain_area - 1.0).abs() < 0.01,
        "{plain_area} became {padded_area}"
    );
}

#[test]
fn the_noise_bandwidth_converts_a_density_into_a_bin_power() {
    // Checks the documented use of the reported bandwidth.
    let signal = noise(1 << 16, 808);
    let mut options = SpectrumOptions::new(RATE, 1024);
    let density = welch(&signal, &options).unwrap();
    options.scaling = Scaling::Spectrum;
    let power = welch(&signal, &options).unwrap();
    for (left, right) in density.power.iter().zip(&power.power) {
        let converted = left * density.noise_bandwidth;
        assert!(
            (converted - right).abs() <= 1e-12 * right.abs().max(1e-30),
            "{converted} against {right}"
        );
    }
    // The noise bandwidth of a Hann taper is 1.5 bins.
    assert!((density.noise_bandwidth / density.resolution - 1.5).abs() < 1e-12);
}

#[test]
fn malformed_requests_are_rejected() {
    let signal = noise(1024, 1);
    let mut options = SpectrumOptions::new(RATE, 4096);
    // Too few samples for a 4096-sample segment.
    assert!(welch(&signal, &options).is_err());

    options.segment = 256;
    options.overlap = 256;
    assert!(welch(&signal, &options).is_err());

    options.overlap = 128;
    options.padded_length = Some(128);
    assert!(welch(&signal, &options).is_err());

    options.padded_length = None;
    options.rate = 0.0;
    assert!(welch(&signal, &options).is_err());

    options.rate = RATE;
    assert!(welch(&[f64::NAN; 1024], &options).is_err());
    assert!(periodogram(&[], &options).is_err());
}
