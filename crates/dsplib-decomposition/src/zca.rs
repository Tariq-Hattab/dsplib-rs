// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zero-phase component analysis (ZCA), the whitening that stays closest to the data.

use faer::Mat;

use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::invalid;

/// A fitted ZCA whitening of planar samples. [`zca`] makes it.
#[derive(Debug, Clone, PartialEq)]
pub struct Zca {
    /// The mean of each channel over the fitted samples.
    pub mean: Vec<f64>,
    /// The whitening matrix, `channels` square, symmetric and row-major.
    pub whitening: Vec<f64>,
    /// The number of independent directions in the fitted samples. The whitened samples have the
    /// identity covariance only when it equals the number of channels.
    pub rank: usize,
}

/// Fits a ZCA whitening to `samples`. [`Zca::transform`] applies it.
///
/// # Method
///
/// Whitening makes the channels uncorrelated with a variance of 1. Every rotation of whitened data
/// is white too. ZCA is the one with a symmetric matrix, whose output is as close as possible to
/// the centered input. Each output channel therefore still belongs to its input channel:
///
/// ```text
/// z(t) = W (x(t) - m),   W = C^(-1/2) = U D^(-1/2) U'
/// ```
///
/// where:
///
/// * `x(t)` holds sample `t` of every channel, in the unit of the data.
/// * `m` holds the mean of every channel, in the same unit.
/// * `C` is the covariance over `N - 1` for `N` samples, in the unit of the data squared.
/// * `U` holds the eigenvectors of `C`, one per column, and `D` the eigenvalues on its diagonal.
/// * `W` is the whitening matrix, in one over the unit of the data.
/// * `z(t)` holds the whitened samples, without a unit.
///
/// The singular values of the centered samples give `D`, so small variances keep their accuracy.
///
/// # Special cases
///
/// * Uncorrelated channels are only centered and scaled.
/// * In rank-deficient data, some directions have no variance, as after an average reference, with
///   a constant channel, or with fewer samples than channels. `W` is zero there, as in a
///   pseudoinverse, and [`Zca::rank`] counts the other directions. The output then has the
///   covariance `U_r U_r'`, where `U_r` holds the eigenvectors with variance. That is the identity
///   within those directions and zero outside them.
/// * A direction counts as empty when its standard deviation is below the largest one times the
///   larger of `N` and the number of channels, times `2.2e-16`.
/// * [`FittedPca`](crate::FittedPca) with `whiten` gives the same data in the axes of the
///   eigenvectors.
///
/// # Reference
///
/// Bell and Sejnowski (1997), "The 'independent components' of natural scenes are edge filters",
/// Vision Research 37(23), pp. 3327-3338. Kessy, Lewin and Strimmer (2018), "Optimal Whitening and
/// Decorrelation", The American Statistician 72(4), pp. 309-314, show the closeness to the input.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when there are fewer than two samples or no direction has
/// variance, [`DspError::NonFinite`] when a sample or the result is not finite, and
/// [`DspError::Kernel`] when the singular value decomposition fails.
///
/// # Examples
///
/// ```
/// use dsplib_decomposition::{Planar, zca};
///
/// let samples = [1.0, 2.0, 3.0, 4.0, 1.0, 3.0, 2.0, 6.0];
/// let samples = Planar::new(&samples, 2)?;
/// let fitted = zca(samples)?;
/// let white = fitted.transform(samples)?;
/// let product = |a: usize, b: usize| -> f64 {
///     let pairs = white.channel(a).iter().zip(white.channel(b));
///     pairs.map(|(x, y)| x * y).sum::<f64>() / 3.0
/// };
/// assert!((product(0, 0) - 1.0).abs() < 1e-13);
/// assert!(product(0, 1).abs() < 1e-13);
/// # Ok::<(), dsplib_decomposition::DspError>(())
/// ```
pub fn zca(samples: Planar<'_>) -> Result<Zca> {
    let (channels, frames) = (samples.channels(), samples.frames());
    if frames < 2 {
        return Err(invalid("ZCA needs two samples or more"));
    }
    if samples.samples().iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("ZCA input"));
    }
    let mean: Vec<f64> = samples
        .rows()
        .map(|row| row.iter().sum::<f64>() / frames as f64)
        .collect();
    let centered = Mat::from_fn(channels, frames, |c, t| samples.channel(c)[t] - mean[c]);
    let svd = centered
        .thin_svd()
        .map_err(|error| DspError::Kernel(format!("ZCA decomposition failed: {error:?}")))?;
    let (vectors, values) = (svd.U(), svd.S().column_vector());
    let limit = values[0] * channels.max(frames) as f64 * f64::EPSILON;
    let rank = values.iter().take_while(|value| **value > limit).count();
    if rank == 0 {
        return Err(invalid("ZCA needs a channel with variance"));
    }
    let gain = (frames as f64 - 1.0).sqrt();
    let mut whitening = vec![0.0; channels * channels];
    for r in 0..channels {
        for c in 0..=r {
            let value: f64 = (0..rank)
                .map(|k| vectors[(r, k)] * (gain / values[k]) * vectors[(c, k)])
                .sum();
            whitening[r * channels + c] = value;
            whitening[c * channels + r] = value;
        }
    }
    if whitening
        .iter()
        .chain(&mean)
        .any(|value| !value.is_finite())
    {
        return Err(DspError::NonFinite("ZCA whitening matrix"));
    }
    Ok(Zca {
        mean,
        whitening,
        rank,
    })
}

impl Zca {
    /// Whitens `samples` with the fitted mean and matrix. They can differ from the fitted samples
    /// but must have the same channels.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the number of channels differs from the fit, and
    /// [`DspError::NonFinite`] when an output sample is not finite.
    pub fn transform(&self, samples: Planar<'_>) -> Result<PlanarBuf> {
        let channels = self.mean.len();
        if samples.channels() != channels {
            return Err(invalid(format!(
                "the ZCA fit has {channels} channels, the samples {}",
                samples.channels()
            )));
        }
        let mut output = PlanarBuf::zeros(channels, samples.frames())?;
        for (out, weights) in output.rows_mut().zip(self.whitening.chunks_exact(channels)) {
            for ((row, mean), weight) in samples.rows().zip(&self.mean).zip(weights) {
                for (sum, value) in out.iter_mut().zip(row) {
                    *sum += weight * (value - mean);
                }
            }
        }
        if output.samples().iter().any(|value| !value.is_finite()) {
            return Err(DspError::NonFinite("ZCA output"));
        }
        Ok(output)
    }
}
