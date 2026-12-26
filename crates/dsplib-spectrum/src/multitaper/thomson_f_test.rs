// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thomson's F test for sinusoids at every frequency of the Fourier transform. It follows
//! nitime's `detect_lines`.

use realfft::RealFftPlanner;
use rustfft::num_complex::Complex64 as Complex;

use super::harmonic_f::tapered_transform;
use crate::Result;
use crate::{DspError, Planar};
use dsplib_core::invalid;
use dsplib_tapers::dpss;

/// The tapers of [`thomson_f_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThomsonFTestTapers<'a> {
    /// These tapers, one per row, each as long as the signal.
    Given(Planar<'a>),
    /// The `count` most concentrated Slepian sequences.
    Slepian {
        /// The time-bandwidth product `NW`, without a unit.
        time_bandwidth: f64,
        /// How many tapers, `K`.
        count: usize,
        /// Keep only the tapers with more than 0.9 of their energy inside the band.
        low_bias: bool,
    },
}

/// The degrees of freedom of the residual, in the threshold of [`thomson_f_test`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThomsonFTestFreedom {
    /// `K - 1`. nitime uses it, and it gives the higher threshold.
    OnePerTaper,
    /// `2K - 2`, the degrees of freedom of Thomson's statistic.
    TwoPerTaper,
}

/// The settings of [`thomson_f_test`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThomsonFTestOptions<'a> {
    /// The tapers.
    pub tapers: ThomsonFTestTapers<'a>,
    /// The length of the Fourier transform. `None`, or less than the signal length, takes the
    /// signal length.
    pub nfft: Option<usize>,
    /// The false-positive rate of each frequency. `None` is one over the transform length.
    pub p_value: Option<f64>,
    /// The degrees of freedom of the residual, in the threshold.
    pub freedom: ThomsonFTestFreedom,
}

impl ThomsonFTestOptions<'_> {
    /// `count` Slepian tapers of the time-bandwidth product `time_bandwidth`, and nitime's
    /// defaults for the rest.
    #[must_use]
    pub fn new(time_bandwidth: f64, count: usize) -> Self {
        Self {
            tapers: ThomsonFTestTapers::Slepian {
                time_bandwidth,
                count,
                low_bias: false,
            },
            nfft: None,
            p_value: None,
            freedom: ThomsonFTestFreedom::OnePerTaper,
        }
    }
}

/// A sinusoid that [`thomson_f_test`] found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectedSinusoid {
    /// Its index in the Fourier transform.
    pub bin: usize,
    /// Its frequency in cycles per sample, from 0 to 0.5.
    pub frequency: f64,
    /// Its complex amplitude `mu`, in the unit of the signal. The sinusoid is
    /// `2 Re(mu exp(2 pi i frequency n))` at sample `n`.
    pub beta: Complex,
    /// Its F statistic.
    pub f_statistic: f64,
}

/// The result of [`thomson_f_test`].
#[derive(Debug, Clone, PartialEq)]
pub struct ThomsonFTest {
    /// The sinusoids, by rising frequency.
    pub sinusoids: Vec<DetectedSinusoid>,
    /// The F statistic that a detection exceeds.
    pub threshold: f64,
    /// The length of the Fourier transform.
    pub nfft: usize,
    /// The number of tapers used.
    pub tapers: usize,
}

/// Finds sinusoids in `signal` by Thomson's F test at every frequency of the Fourier transform.
/// Matches nitime's `detect_lines`.
///
/// # Method
///
/// The mean of the signal is removed. A sinusoid appears in the transform of each tapered copy
/// of the signal in proportion to the sum of that taper. The amplitude `mu` is the
/// least-squares fit of that proportion. The statistic compares the power that the fit explains
/// with the power it leaves:
///
/// ```text
/// mu(f) = sum_k U_k Y_k(f) / sum_k U_k^2
/// F(f)  = (K - 1) |mu(f)|^2 sum_k U_k^2 / sum_k |Y_k(f) - mu(f) U_k|^2
/// ```
///
/// where:
///
/// * `f` is the frequency, in cycles per sample.
/// * `k` counts the `K` tapers from 0.
/// * `Y_k(f)` is the Fourier transform of the signal times taper `k`, in the unit of the signal.
/// * `U_k` is the sum of the samples of taper `k`, without a unit.
/// * `mu(f)` is the complex amplitude, in the unit of the signal.
/// * `F(f)` is the statistic, without a unit.
///
/// A frequency is a detection when `F` exceeds the value that an F-distributed variable with 2
/// and `K - 1` or `2K - 2` degrees of freedom exceeds with probability `p`:
///
/// ```text
/// threshold = (d / 2) (p^(-2 / d) - 1)
/// ```
///
/// where:
///
/// * `d` is the second number of degrees of freedom, from [`ThomsonFTestFreedom`].
/// * `p` is the false-positive rate of one frequency, from 0 to 1.
///
/// # Special cases
///
/// * Group consecutive detections separated by fewer than `K` bins. Keep the first detection
///   with the largest amplitude in each group.
/// * Zero frequency is never in the result. Its statistic counts as 1, so a threshold below 1
///   can join it to the detections next to it.
/// * [`harmonic_f`](fn@crate::harmonic_f) computes the same statistic for one frequency, but takes
///   the sums of the odd-order tapers as zero, which holds for Slepian tapers up to rounding.
///   Here every sum enters the fit, so given tapers can have any shape. A residual of zero gives
///   infinity in both when the amplitude is not zero.
///
/// # Reference
///
/// Thomson (1982), "Spectrum estimation and harmonic analysis", Proceedings of the IEEE 70(9),
/// pp. 1055-1096, section XIII. The settings, the threshold and the choice of one detection per
/// run follow `detect_lines` of nitime 0.12.1.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the signal is empty, when given tapers are not as long as
/// the signal, when fewer than two tapers are left, when every taper sums to zero, or when
/// `p_value` is not strictly between 0 and 1. Returns [`DspError::NonFinite`] when a sample is
/// not finite, and [`DspError::Kernel`] when a Fourier transform fails. Also returns the errors
/// of [`dpss`].
///
/// # Examples
///
/// ```
/// use dsplib_spectrum::{ThomsonFTestOptions, thomson_f_test};
///
/// let signal: Vec<f64> = (0..500)
///     .map(|n| {
///         let noise = ((n * n * 7919) % 1009) as f64 / 1009.0 - 0.5;
///         2.0 * (std::f64::consts::TAU * 0.1 * n as f64).cos() + noise
///     })
///     .collect();
/// let found = thomson_f_test(&signal, &ThomsonFTestOptions::new(4.0, 7))?;
/// assert!(found.sinusoids.iter().any(|sinusoid| sinusoid.frequency == 0.1));
/// # Ok::<(), dsplib_spectrum::DspError>(())
/// ```
pub fn thomson_f_test(signal: &[f64], options: &ThomsonFTestOptions<'_>) -> Result<ThomsonFTest> {
    let length = signal.len();
    if length == 0 {
        return Err(invalid("no samples to test for sinusoids"));
    }
    if !signal.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("Thomson F-test input"));
    }
    let tapers: Vec<Vec<f64>> = match options.tapers {
        ThomsonFTestTapers::Given(given) => {
            if given.frames() != length {
                return Err(invalid("given tapers must be as long as the signal"));
            }
            given.rows().map(<[f64]>::to_vec).collect()
        }
        ThomsonFTestTapers::Slepian {
            time_bandwidth,
            count,
            low_bias,
        } => {
            let set = dpss(length, time_bandwidth, count)?;
            set.tapers()
                .zip(set.concentrations())
                .filter(|(_, concentration)| !low_bias || **concentration > 0.9)
                .map(|(taper, _)| taper.to_vec())
                .collect()
        }
    };
    let count = tapers.len();
    if count < 2 {
        return Err(invalid("the Thomson F test needs at least two tapers"));
    }
    let nfft = options.nfft.map_or(length, |nfft| nfft.max(length));
    let p_value = options.p_value.unwrap_or(1.0 / nfft as f64);
    if !(p_value > 0.0 && p_value < 1.0) {
        return Err(invalid(
            "the false-positive rate of the Thomson F test must lie strictly between zero and one",
        ));
    }
    let gains: Vec<f64> = tapers.iter().map(|taper| taper.iter().sum()).collect();
    let energy: f64 = gains.iter().map(|gain| gain * gain).sum();
    if energy <= 0.0 || energy.is_nan() {
        return Err(invalid(
            "every taper sums to zero, so no sinusoid can be fitted",
        ));
    }
    let freedom = match options.freedom {
        ThomsonFTestFreedom::OnePerTaper => count as f64 - 1.0,
        ThomsonFTestFreedom::TwoPerTaper => 2.0 * count as f64 - 2.0,
    };
    let threshold = 0.5 * freedom * (p_value.powf(-2.0 / freedom) - 1.0);

    let mean = signal.iter().sum::<f64>() / length as f64;
    let centered: Vec<f64> = signal.iter().map(|value| value - mean).collect();
    let forward = RealFftPlanner::<f64>::new().plan_fft_forward(nfft);
    let mut buffer = forward.make_input_vec();
    let mut spectrum = forward.make_output_vec();
    let bins = spectrum.len();
    let mut spectra = vec![Complex::new(0.0, 0.0); bins * count];
    for (order, taper) in tapers.iter().enumerate() {
        tapered_transform(
            forward.as_ref(),
            &centered,
            taper,
            &mut buffer,
            &mut spectrum,
        )?;
        for (bin, value) in spectrum.iter().enumerate() {
            spectra[bin * count + order] = *value;
        }
    }
    let detected: Vec<DetectedSinusoid> = (0..bins)
        .map(|bin| {
            let (f_statistic, beta) =
                bin_statistic(&spectra[bin * count..(bin + 1) * count], &gains, energy);
            DetectedSinusoid {
                bin,
                frequency: bin as f64 / nfft as f64,
                beta,
                // nitime sets the statistic at zero frequency to one.
                f_statistic: if bin == 0 { 1.0 } else { f_statistic },
            }
        })
        .filter(|found| found.f_statistic > threshold)
        .collect();
    // Keep the first maximum in each run whose neighboring detections are under `count` bins apart.
    let sinusoids = detected
        .chunk_by(|left, right| right.bin - left.bin < count)
        .filter_map(|run| {
            run.iter().copied().reduce(|best, next| {
                if next.beta.norm() > best.beta.norm() {
                    next
                } else {
                    best
                }
            })
        })
        .filter(|found| found.bin > 0)
        .collect();
    Ok(ThomsonFTest {
        sinusoids,
        threshold,
        nfft,
        tapers: count,
    })
}

/// The F statistic and the amplitude at one frequency, from the transform `values` and the sums
/// `gains` of the tapers. `energy` is the sum of the squared `gains`.
fn bin_statistic(values: &[Complex], gains: &[f64], energy: f64) -> (f64, Complex) {
    let amplitude = values
        .iter()
        .zip(gains)
        .map(|(value, gain)| value * *gain)
        .sum::<Complex>()
        / energy;
    let residual = values
        .iter()
        .zip(gains)
        .map(|(value, gain)| (value - amplitude * *gain).norm_sqr())
        .sum::<f64>()
        / (2.0 * values.len() as f64 - 2.0);
    (0.5 * amplitude.norm_sqr() * energy / residual, amplitude)
}
