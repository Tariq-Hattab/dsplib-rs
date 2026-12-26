// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! One entry point for every covariance estimator.

use super::empirical::{
    correlation::correlation, sample::sample_covariance, sample::unbiased_covariance,
};
use super::robust::{huber::huber, mcd::fast_mcd, student_t::student_t, tyler::tyler};
use super::shrinkage::{ledoit_wolf::ledoit_wolf, oas::oas, schaefer_strimmer::schaefer_strimmer};
use super::{CovarianceEstimator, CovarianceEstimatorOptions, matrix};
use crate::{DspError, Result};
use dsplib_core::{Planar, invalid};
use dsplib_utils::MersenneTwister;

/// Estimates the covariance matrix of the channels of `data`, `channels` by `channels` and
/// row-major. Matches pyriemann's `covariances` on one matrix.
///
/// # Sample covariance: `Cov`, `Scm` and `Corr`
///
/// Subtract each channel mean and sum the products of the centered samples.
/// For `Scm` with `assume_centered`, use zero for both means.
///
/// ```text
/// S(i, j) = (1 / m) sum_t (x_i(t) - mean_i) (x_j(t) - mean_j)
/// ```
///
/// where:
///
/// * `x_i(t)` is sample `t` of channel `i`, in the unit of the data. `mean_i` is its mean.
/// * `m` is `n - 1` for `Cov` and `n` for `Scm`, with `n` the number of samples.
/// * `S(i, j)` is the covariance, in the square of the unit of the data.
///
/// `Corr` divides `S(i, j)` by `sqrt(S(i, i) S(j, j))` and has no unit.
///
/// # Shrinkage: `Lwf`, `Oas` and `Sch`
///
/// A weighted mean of the sample covariance and a simpler target can reduce error when
/// samples are few.
///
/// ```text
/// C = (1 - g) S + g T
/// ```
///
/// where:
///
/// * `C` is the estimate and `S` the sample covariance, over `n - 1` for `Sch` and over `n` for
///   the others.
/// * `T` is the target: the diagonal of `S` for `Sch`, and the mean variance times the identity
///   for the others.
/// * `g` is the weight from 0 to 1, without a unit. Each method estimates it from the data.
///
/// # M-estimators: `Hub`, `Stu` and `Tyl`
///
/// A covariance in which distant samples weigh less. It is the fixed point of
///
/// ```text
/// C = (1 / n) sum_t w(d_t) x(t) x(t)',   d_t = x(t)' C^-1 x(t)
/// ```
///
/// where:
///
/// * `x(t)` holds sample `t` of each channel. Subtract the channel means unless
///   `assume_centered` is set.
/// * `d_t` is the squared Mahalanobis distance of the sample, without a unit.
/// * `w` is the weight, without a unit, with `p` channels: `min(1, h / d) / b` for `Hub`,
///   `(2 p + v) / (v + 2 d)` for `Stu` and `p / d` for `Tyl`.
/// * `h` is half the chi-square quantile of `p` degrees of freedom at `huber_fraction`, and `b`
///   makes the estimate consistent for Gaussian data.
/// * `v` is `student_freedom`.
///
/// The steps start from the sample covariance. They stop at `tolerance` or after
/// `max_iterations`, and the last step is the result in both cases.
/// With `huber_fraction = 1`, every sample has unit weight and `Hub` returns `Scm`.
///
/// # Minimum covariance determinant: `Mcd`
///
/// The search looks for `m` samples whose covariance has the smallest determinant.
/// `support_fraction` sets `m`. The covariance uses divisor `m`. For several channels,
/// the search starts from random subsets chosen with `seed`.
///
/// # Special cases
///
/// * `Lwf`, `Oas` and `Sch` return the variance of a single channel without shrinkage.
/// * At the center of the data, `Tyl` divides by zero when computing the weight and fails.
///
/// # References
///
/// * `Lwf`: Ledoit and Wolf (2004), Journal of Multivariate Analysis 88(2), pp. 365-411.
/// * `Oas`: Chen, Wiesel, Eldar and Hero (2010), IEEE Transactions on Signal Processing 58(10),
///   pp. 5016-5029.
/// * `Sch`: Schaefer and Strimmer (2005), Statistical Applications in Genetics and Molecular
///   Biology 4(1), article 32.
/// * `Tyl`: Tyler (1987), The Annals of Statistics 15(1), pp. 234-251.
/// * `Mcd`: Rousseeuw and Van Driessen (1999), Technometrics 41(3), pp. 212-223.
///
/// # Errors
///
/// Returns [`DspError::NonFinite`] when a sample is not finite. Returns the errors of
/// [`CovarianceEstimatorOptions::check`]. Returns [`DspError::Invalid`] when `Mcd` gets fewer
/// than two samples or an empty support, or when the result is not finite, as for one sample
/// with `Cov`. Returns [`DspError::Kernel`] when an eigendecomposition fails.
///
/// # Examples
///
/// ```
/// use dsplib_core::PlanarBuf;
/// use dsplib_stats::covariance::{
///     CovarianceEstimator, CovarianceEstimatorOptions, covariances,
/// };
///
/// let data = PlanarBuf::from_rows([[1.0, 2.0, 4.0], [2.0, 0.0, 1.0]])?;
/// let options = CovarianceEstimatorOptions::default();
/// let covariance = covariances(data.view(), CovarianceEstimator::Cov, &options)?;
/// assert!((covariance[0] - 7.0 / 3.0).abs() < 1e-15);
/// assert_eq!(covariance[1], covariance[2]);
/// # Ok::<(), dsplib_stats::DspError>(())
/// ```
pub fn covariances(
    data: Planar<'_>,
    estimator: CovarianceEstimator,
    options: &CovarianceEstimatorOptions,
) -> Result<Vec<f64>> {
    options.check(estimator)?;
    if !data.samples().iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("covariance input"));
    }
    let frames = data.frames();
    let own = |center: bool| -> Vec<Vec<f64>> {
        data.rows()
            .map(|row| {
                let mean = if center {
                    row.iter().sum::<f64>() / frames as f64
                } else {
                    0.0
                };
                row.iter().map(|v| v - mean).collect()
            })
            .collect()
    };
    let centered = !options.assume_centered;
    let matrix = match estimator {
        CovarianceEstimator::Cov => unbiased_covariance(&own(true)),
        CovarianceEstimator::Corr => correlation(&unbiased_covariance(&own(true))),
        CovarianceEstimator::Scm => sample_covariance(data, centered),
        CovarianceEstimator::Lwf => ledoit_wolf(&own(centered)),
        CovarianceEstimator::Oas => oas(&own(centered)),
        CovarianceEstimator::Sch => schaefer_strimmer(&own(true)),
        // At a clean fraction of one the cutoff is infinite and all weights are one.
        // Use the limiting covariance directly to avoid multiplying infinity by zero.
        CovarianceEstimator::Hub if options.huber_fraction == 1.0 => {
            sample_covariance(data, centered)
        }
        CovarianceEstimator::Hub => huber(&own(centered), options)?,
        CovarianceEstimator::Stu => student_t(&own(centered), options)?,
        CovarianceEstimator::Tyl => tyler(&own(centered), options)?,
        CovarianceEstimator::Mcd => {
            if frames < 2 {
                return Err(invalid(
                    "the minimum covariance determinant needs two samples or more",
                ));
            }
            let mut generator = MersenneTwister::new(options.seed);
            fast_mcd(&own(false), options.support_fraction, &mut generator)?
        }
    };
    if !matrix::is_finite(&matrix) {
        return Err(invalid(
            "the covariance estimate isn't finite: the data has a constant channel, too few samples, or a sample at the center of an M-estimator",
        ));
    }
    let size = matrix.nrows();
    Ok((0..size * size)
        .map(|i| matrix[(i / size, i % size)])
        .collect())
}
