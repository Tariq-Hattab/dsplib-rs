// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Cross-spectral density between channels, averaged over epochs, by Fourier,
//! multitaper and Morlet estimates. The conventions follow MNE-Python.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::{DspError, Result, Sampling};
use dsplib_core::invalid;
use dsplib_tapers::dpss_sampled;
use dsplib_time_frequency::Convolver;
use dsplib_wavelets::continuous::morlet::morlet;

type C = Complex<f64>;

/// The mean cross-spectral density over epochs for every channel pair.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossSpectralMatrix {
    /// Channel count.
    pub n_channels: usize,
    /// The frequencies in hertz.
    pub frequencies: Vec<f64>,
    /// One row per pair `(i, j)` with `i <= j`, each over `frequencies`. The
    /// pairs run over `j` for each `i` in turn. The value is `X_i conj(X_j)`.
    pub data: Vec<C>,
}

/// The frequency settings of the Fourier and multitaper estimates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CrossSpectralMatrixOptions {
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// Lower bound in hertz, default 0. The estimate always excludes zero frequency.
    #[serde(default)]
    pub fmin: f64,
    /// Upper bound in hertz. `None` keeps frequencies up to Nyquist.
    #[serde(default)]
    pub fmax: Option<f64>,
    /// Transform length, at least the epoch length. `None` takes the epoch length.
    #[serde(default)]
    pub n_fft: Option<usize>,
}

fn layout(epochs: &[f64], n_epochs: usize, n_channels: usize) -> Result<usize> {
    if n_epochs == 0 || n_channels == 0 || !epochs.len().is_multiple_of(n_epochs * n_channels) {
        return Err(invalid(
            "the data length must be a multiple of the epochs times the channels, both above zero",
        ));
    }
    if epochs.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("cross-spectral density input"));
    }
    let n_times = epochs.len() / (n_epochs * n_channels);
    if n_times == 0 {
        return Err(invalid("an epoch needs at least one sample"));
    }
    Ok(n_times)
}

/// The settings of the adaptive taper weights.
struct Adaptive<'a> {
    /// Each kept taper's concentration.
    eigvals: &'a [f64],
    max_iter: usize,
    tolerance: f64,
}

/// The power at each frequency over the first `tapers` tapers of `x`, which
/// holds `n_freqs` values per taper.
fn psd_from_mt(
    x: &[C],
    n_freqs: usize,
    tapers: usize,
    weight: impl Fn(usize, usize) -> f64,
) -> Vec<f64> {
    (0..n_freqs)
        .map(|f| {
            let (mut power, mut total) = (0.0, 0.0);
            for k in 0..tapers {
                let w = weight(k, f);
                power += (x[k * n_freqs + f] * w).norm_sqr();
                total += w * w;
            }
            power * (2.0 / total)
        })
        .collect()
}

/// Thomson's adaptive weights for one signal: `n_freqs` per taper.
fn adaptive_weights(x: &[C], n_freqs: usize, var: f64, adaptive: &Adaptive<'_>) -> Vec<f64> {
    let eigvals = adaptive.eigvals;
    let n_tapers = eigvals.len();
    let root: Vec<f64> = eigvals.iter().map(|value| value.sqrt()).collect();
    let mut psd = psd_from_mt(x, n_freqs, 2, |k, _| root[k]);
    let mut previous = vec![0.0; n_tapers * n_freqs];
    let mut d = vec![0.0; n_tapers * n_freqs];
    for _ in 0..adaptive.max_iter {
        for k in 0..n_tapers {
            for f in 0..n_freqs {
                d[k * n_freqs + f] =
                    psd[f] / (eigvals[k] * psd[f] + (1.0 - eigvals[k]) * var) * root[k];
            }
        }
        let change = (0..n_freqs)
            .map(|f| {
                let squares: f64 = (0..n_tapers)
                    .map(|k| (previous[k * n_freqs + f] - d[k * n_freqs + f]).powi(2))
                    .sum();
                squares / n_tapers as f64
            })
            .fold(f64::NEG_INFINITY, f64::max);
        if change < adaptive.tolerance {
            break;
        }
        psd = psd_from_mt(x, n_freqs, n_tapers, |k, f| d[k * n_freqs + f]);
        previous.copy_from_slice(&d);
    }
    d
}

/// The tapers of an estimate and how their products are weighted.
struct Tapering<'a> {
    tapers: &'a [Vec<f64>],
    /// The fixed weight of each taper.
    weights: &'a [f64],
    scale: f64,
    /// Weights from the data. `None` keeps the fixed ones.
    adaptive: Option<Adaptive<'a>>,
}

/// The mean over epochs of the weighted taper products.
fn tapered_csd(
    epochs: &[f64],
    n_epochs: usize,
    n_channels: usize,
    options: &CrossSpectralMatrixOptions,
    tapering: &Tapering<'_>,
) -> Result<CrossSpectralMatrix> {
    let Tapering {
        tapers,
        weights,
        scale,
        adaptive,
    } = tapering;
    let scale = *scale;
    let n_times = layout(epochs, n_epochs, n_channels)?;
    let n_fft = options.n_fft.unwrap_or(n_times);
    if n_fft < n_times {
        return Err(invalid(format!(
            "a transform length of {n_fft} cannot hold {n_times} samples"
        )));
    }
    let resolution = 1.0 / (n_fft as f64 * (1.0 / options.sample_rate_hz));
    let highest = options.fmax.unwrap_or(f64::INFINITY);
    let bins: Vec<usize> = (1..=n_fft / 2)
        .filter(|bin| {
            let frequency = *bin as f64 * resolution;
            frequency >= options.fmin && frequency <= highest
        })
        .collect();
    if bins.is_empty() {
        return Err(invalid(
            "the given frequency window is too small: no frequency lies in it",
        ));
    }
    let fft = FftPlanner::<f64>::new().plan_fft_forward(n_fft);
    let pairs = n_channels * (n_channels + 1) / 2;
    let (n_tapers, n_freqs) = (tapers.len(), bins.len());
    let total: f64 = weights.iter().map(|weight| weight * weight).sum();
    let mut data = vec![Complex::new(0.0, 0.0); pairs * n_freqs];
    let mut spectra = vec![Complex::new(0.0, 0.0); n_channels * n_tapers * n_freqs];
    let mut buffer = vec![Complex::new(0.0, 0.0); n_fft];
    let root = 2.0_f64.sqrt();
    // Adaptive: the fixed-weight estimate on the whole grid, and each channel's weights.
    let grid = n_fft / 2 + 1;
    let mut estimate = vec![0.0; if adaptive.is_some() { grid } else { 0 }];
    let mut fitted = vec![
        0.0;
        if adaptive.is_some() {
            n_channels * n_tapers * n_freqs
        } else {
            0
        }
    ];
    for epoch in 0..n_epochs {
        for channel in 0..n_channels {
            let at = (epoch * n_channels + channel) * n_times;
            let row = &epochs[at..at + n_times];
            let mean = row.iter().sum::<f64>() / n_times as f64;
            estimate.fill(0.0);
            for (order, taper) in tapers.iter().enumerate() {
                buffer.fill(Complex::new(0.0, 0.0));
                for ((slot, value), weight) in buffer.iter_mut().zip(row).zip(taper) {
                    slot.re = (value - mean) * weight;
                }
                fft.process(&mut buffer);
                let out = &mut spectra[(channel * n_tapers + order) * n_freqs..][..n_freqs];
                for (slot, bin) in out.iter_mut().zip(&bins) {
                    // The Nyquist bin of an even transform has no mirrored
                    // partner, so its power is halved.
                    let nyquist = n_fft.is_multiple_of(2) && *bin == n_fft / 2;
                    *slot = if nyquist {
                        buffer[*bin] / root
                    } else {
                        buffer[*bin]
                    };
                }
                for (bin, slot) in estimate.iter_mut().enumerate() {
                    // The zero and Nyquist bins have no mirrored partner, so
                    // their power is halved.
                    let edge = bin == 0 || (n_fft.is_multiple_of(2) && bin == n_fft / 2);
                    let value = if edge {
                        buffer[bin] / root
                    } else {
                        buffer[bin]
                    };
                    *slot += (value * weights[order]).norm_sqr();
                }
            }
            if let Some(adaptive) = adaptive {
                // The variance, by the trapezoid rule over the fixed-weight estimate.
                let dx = std::f64::consts::PI / grid as f64;
                let gain = 2.0 / total;
                let area: f64 = estimate
                    .windows(2)
                    .map(|pair| dx * (pair[1] * gain + pair[0] * gain) / 2.0)
                    .sum();
                let var = area / (2.0 * std::f64::consts::PI);
                let x = &spectra[channel * n_tapers * n_freqs..][..n_tapers * n_freqs];
                fitted[channel * n_tapers * n_freqs..][..n_tapers * n_freqs]
                    .copy_from_slice(&adaptive_weights(x, n_freqs, var, adaptive));
            }
        }
        if adaptive.is_some() {
            let mut pair = 0;
            for a in 0..n_channels {
                for b in a..n_channels {
                    let (xa, wa) = (
                        &spectra[a * n_tapers * n_freqs..],
                        &fitted[a * n_tapers * n_freqs..],
                    );
                    let (xb, wb) = (
                        &spectra[b * n_tapers * n_freqs..],
                        &fitted[b * n_tapers * n_freqs..],
                    );
                    for freq in 0..n_freqs {
                        let mut sum = Complex::new(0.0, 0.0);
                        let (mut total_a, mut total_b) = (0.0, 0.0);
                        for order in 0..n_tapers {
                            let at = order * n_freqs + freq;
                            sum += (xa[at] * wa[at]) * (xb[at] * wb[at]).conj();
                            total_a += wa[at] * wa[at];
                            total_b += wb[at] * wb[at];
                        }
                        data[pair * n_freqs + freq] +=
                            sum * (2.0 / (total_a.sqrt() * total_b.sqrt())) * scale;
                    }
                    pair += 1;
                }
            }
            continue;
        }
        let mut pair = 0;
        for a in 0..n_channels {
            for b in a..n_channels {
                for (order, weight) in weights.iter().enumerate() {
                    let xa = &spectra[(a * n_tapers + order) * n_freqs..][..n_freqs];
                    let xb = &spectra[(b * n_tapers + order) * n_freqs..][..n_freqs];
                    let out = &mut data[pair * n_freqs..(pair + 1) * n_freqs];
                    for ((slot, x), y) in out.iter_mut().zip(xa).zip(xb) {
                        *slot += (x * weight) * (y * weight).conj() * (2.0 / total) * scale;
                    }
                }
                pair += 1;
            }
        }
    }
    data.iter_mut().for_each(|value| *value /= n_epochs as f64);
    Ok(CrossSpectralMatrix {
        n_channels,
        frequencies: bins.iter().map(|bin| *bin as f64 * resolution).collect(),
        data,
    })
}

/// Computes the cross-spectral density of Hann-windowed epochs laid out
/// `(epochs, channels, times)`. Matches MNE's `csd_array_fourier`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the layout does not match `epochs`,
/// when `n_fft` is below the epoch length, or when no positive frequency
/// lies in the range. Returns [`DspError::NonFinite`] when a value is NaN or
/// infinite.
pub fn cross_spectral_matrix_fourier(
    epochs: &[f64],
    n_epochs: usize,
    n_channels: usize,
    options: &CrossSpectralMatrixOptions,
) -> Result<CrossSpectralMatrix> {
    let n_times = layout(epochs, n_epochs, n_channels)?;
    // A symmetric Hann window.
    let hann: Vec<f64> = (0..n_times)
        .map(|index| {
            if n_times == 1 {
                1.0
            } else {
                let turn = 2.0 * std::f64::consts::PI * index as f64 / (n_times as f64 - 1.0);
                0.5 - 0.5 * turn.cos()
            }
        })
        .collect();
    let tapering = Tapering {
        tapers: &[hann],
        weights: &[1.0],
        scale: 8.0 / 3.0 / n_times as f64 / options.sample_rate_hz,
        adaptive: None,
    };
    tapered_csd(epochs, n_epochs, n_channels, options, &tapering)
}

/// The taper settings of [`cross_spectral_matrix_multitaper_with`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CrossSpectralMatrixMultitaperOptions {
    /// The full band in hertz. `None` gives a time-bandwidth product of 4.
    #[serde(default)]
    pub bandwidth: Option<f64>,
    /// Thomson's adaptive weights. With fewer than three tapers the fixed
    /// weights apply. The default is false.
    #[serde(default)]
    pub adaptive: bool,
    /// Keep only the tapers concentrated above `low_bias_threshold`, or the first
    /// taper when none is. The default is true.
    #[serde(default = "default_low_bias")]
    pub low_bias: bool,
    /// Maximum number of updates to the adaptive weights. The default is 250.
    #[serde(default = "csd_max_iter")]
    pub max_iter: usize,
    /// The concentration a taper must exceed under `low_bias`. The default is 0.9.
    #[serde(default = "low_bias_threshold")]
    pub low_bias_threshold: f64,
    /// The adaptive weights stop once their largest mean square change falls
    /// below this. The default is 1e-10.
    #[serde(default = "adaptive_tolerance")]
    pub adaptive_tolerance: f64,
    /// How the tapers are sampled. The default is [`Sampling::Periodic`].
    #[serde(default = "periodic")]
    pub sampling: Sampling,
}

fn default_low_bias() -> bool {
    true
}

fn csd_max_iter() -> usize {
    250
}

fn low_bias_threshold() -> f64 {
    0.9
}

fn adaptive_tolerance() -> f64 {
    1e-10
}

fn periodic() -> Sampling {
    Sampling::Periodic
}

impl Default for CrossSpectralMatrixMultitaperOptions {
    fn default() -> Self {
        Self {
            bandwidth: None,
            adaptive: false,
            low_bias: true,
            max_iter: csd_max_iter(),
            low_bias_threshold: low_bias_threshold(),
            adaptive_tolerance: adaptive_tolerance(),
            sampling: Sampling::Periodic,
        }
    }
}

/// Computes the multitaper cross-spectral density of epochs laid out `(epochs, channels, times)`.
///
/// `bandwidth` is the full band in hertz, and `None` gives a time-bandwidth product of 4.
/// `low_bias` keeps tapers concentrated above 0.9. Matches MNE's `csd_array_multitaper`.
///
/// # Errors
///
/// Returns the errors of [`cross_spectral_matrix_multitaper_with`], which has more settings.
pub fn cross_spectral_matrix_multitaper(
    epochs: &[f64],
    n_epochs: usize,
    n_channels: usize,
    options: &CrossSpectralMatrixOptions,
    bandwidth: Option<f64>,
    low_bias: bool,
) -> Result<CrossSpectralMatrix> {
    let multitaper = CrossSpectralMatrixMultitaperOptions {
        bandwidth,
        low_bias,
        ..CrossSpectralMatrixMultitaperOptions::default()
    };
    cross_spectral_matrix_multitaper_with(epochs, n_epochs, n_channels, options, &multitaper)
}

/// Computes the multitaper cross-spectral density of epochs laid out
/// `(epochs, channels, times)`, with every taper setting.
///
/// # Errors
///
/// The conditions of [`cross_spectral_matrix_fourier`], the errors of [`dpss_sampled`],
/// and [`DspError::Invalid`] when the time-bandwidth product is below 0.5 or
/// adaptive weighting has no passes.
pub fn cross_spectral_matrix_multitaper_with(
    epochs: &[f64],
    n_epochs: usize,
    n_channels: usize,
    options: &CrossSpectralMatrixOptions,
    multitaper: &CrossSpectralMatrixMultitaperOptions,
) -> Result<CrossSpectralMatrix> {
    let CrossSpectralMatrixMultitaperOptions {
        bandwidth,
        low_bias,
        ..
    } = *multitaper;
    if multitaper.adaptive && multitaper.max_iter == 0 {
        return Err(invalid("adaptive weighting needs at least one pass"));
    }
    let n_times = layout(epochs, n_epochs, n_channels)?;
    let half_nbw = bandwidth.map_or(4.0, |hz| {
        hz * n_times as f64 / (2.0 * options.sample_rate_hz)
    });
    if half_nbw.is_nan() || half_nbw < 0.5 {
        return Err(invalid(
            "bandwidth is too small for the epoch length: the time-bandwidth product must be at \
             least 0.5",
        ));
    }
    let set = dpss_sampled(
        n_times,
        half_nbw,
        (2.0 * half_nbw) as usize,
        multitaper.sampling,
    )?;
    let mut kept: Vec<usize> = (0..set.count())
        .filter(|order| !low_bias || set.concentrations()[*order] > multitaper.low_bias_threshold)
        .collect();
    if kept.is_empty() {
        kept.push(0);
    }
    let tapers: Vec<Vec<f64>> = kept
        .iter()
        .filter_map(|order| set.taper(*order).map(<[f64]>::to_vec))
        .collect();
    let weights: Vec<f64> = kept
        .iter()
        .map(|order| set.concentrations()[*order].sqrt())
        .collect();
    let eigvals: Vec<f64> = kept
        .iter()
        .map(|order| set.concentrations()[*order])
        .collect();
    let tapering = Tapering {
        tapers: &tapers,
        weights: &weights,
        scale: 1.0 / options.sample_rate_hz,
        // Fewer than three tapers keep the fixed weights.
        adaptive: (multitaper.adaptive && kept.len() >= 3).then_some(Adaptive {
            eigvals: &eigvals,
            max_iter: multitaper.max_iter,
            tolerance: multitaper.adaptive_tolerance,
        }),
    };
    tapered_csd(epochs, n_epochs, n_channels, options, &tapering)
}

/// The settings of [`cross_spectral_matrix_morlet`].
///
/// MNE's defaults are 7 cycles, convolution through the fast Fourier transform
/// (FFT) and no decimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CrossSpectralMatrixMorletOptions {
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// The frequencies in hertz, each above zero.
    pub frequencies: Vec<f64>,
    /// Cycles per wavelet: one value or one per frequency.
    pub n_cycles: Vec<f64>,
    /// Convolve through the FFT.
    pub use_fft: bool,
    /// Keep one sample in every `decim` before the time average.
    pub decim: usize,
}

/// Computes the Morlet cross-spectral density of epochs laid out `(epochs, channels, times)`.
///
/// It is the time average of the coefficient products at each frequency. Matches
/// MNE's `csd_array_morlet`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the layout does not match `epochs`,
/// when `decim` is zero, when a wavelet is longer than the epoch without
/// `use_fft`, or on the conditions of [`morlet`].
pub fn cross_spectral_matrix_morlet(
    epochs: &[f64],
    n_epochs: usize,
    n_channels: usize,
    options: &CrossSpectralMatrixMorletOptions,
) -> Result<CrossSpectralMatrix> {
    let n_times = layout(epochs, n_epochs, n_channels)?;
    let (sample_rate_hz, frequencies, decim) =
        (options.sample_rate_hz, &options.frequencies, options.decim);
    if decim == 0 {
        return Err(invalid("a decimation step must be at least 1"));
    }
    let wavelets = morlet(sample_rate_hz, frequencies, &options.n_cycles, None, false)?;
    let convolver = Convolver::new(&wavelets, n_times, options.use_fft)?;
    let kept: Vec<usize> = (0..n_times).step_by(decim).collect();
    let (n_freqs, n_out) = (frequencies.len(), kept.len());
    let pairs = n_channels * (n_channels + 1) / 2;
    let mut data = vec![Complex::new(0.0, 0.0); pairs * n_freqs];
    let mut coefficients = vec![Complex::new(0.0, 0.0); n_channels * n_freqs * n_out];
    for epoch in 0..n_epochs {
        for (channel, out) in coefficients.chunks_exact_mut(n_freqs * n_out).enumerate() {
            let at = (epoch * n_channels + channel) * n_times;
            convolver.same(&epochs[at..at + n_times], &kept, out)?;
        }
        let mut pair = 0;
        for a in 0..n_channels {
            for b in a..n_channels {
                for freq in 0..n_freqs {
                    let xa = &coefficients[(a * n_freqs + freq) * n_out..][..n_out];
                    let xb = &coefficients[(b * n_freqs + freq) * n_out..][..n_out];
                    let sum: C = xa.iter().zip(xb).map(|(x, y)| x * y.conj()).sum();
                    data[pair * n_freqs + freq] += sum / n_out as f64 / sample_rate_hz;
                }
                pair += 1;
            }
        }
    }
    data.iter_mut().for_each(|value| *value /= n_epochs as f64);
    Ok(CrossSpectralMatrix {
        n_channels,
        frequencies: frequencies.clone(),
        data,
    })
}
