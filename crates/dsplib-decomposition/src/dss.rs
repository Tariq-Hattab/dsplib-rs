// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2019 nbara
// SPDX-FileCopyrightText: Alain de Cheveigné
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Denoising source separation (DSS) ranks spatial components by the fraction of power a biased
//! copy retains (de Cheveigné and Simon, 2008). [`DssWhitening`] gives filters and patterns.
//! [`dss_from_covariances`] and [`dss_from_trials`] give a normalized rotation.

use faer::{Mat, Side};

use crate::products::channel_gram;
use crate::{DspError, Planar, Result};
use dsplib_core::invalid;

/// The covariance of a set of series and the whitening of its kept principal
/// components. One value serves every biased copy of the same series.
pub struct DssWhitening {
    covariance: Mat<f64>,
    whitener: Mat<f64>,
}

/// The spatial components of a set of series, largest score first.
pub struct DssSeparation {
    /// Spatial filters, one column per component.
    pub filters: Mat<f64>,
    /// The spatial patterns equal the covariance of the series times the filters. Column `j`
    /// gives the contribution of a unit activation of component `j` to each series.
    pub patterns: Mat<f64>,
    /// The fraction of each component's power that the biased copy keeps.
    pub scores: Vec<f64>,
}

/// Returns `scale * (matrix + matrixᵀ) / 2`. An eigensolver then gets an exactly
/// symmetric covariance.
#[must_use]
pub fn symmetric_part(matrix: &Mat<f64>, scale: f64) -> Mat<f64> {
    let size = matrix.nrows();
    Mat::from_fn(size, size, |row, col| {
        0.5 * scale * (matrix[(row, col)] + matrix[(col, row)])
    })
}

fn eigen_kernel(error: impl std::fmt::Debug) -> DspError {
    DspError::Kernel(format!("eigendecomposition failed: {error:?}"))
}

impl DssWhitening {
    /// Whitens the channels of `series`. A principal component is dropped when its
    /// eigenvalue is at most `rank_tolerance` times the largest. At most `keep`
    /// principal components are kept.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `series` is empty or carries no power,
    /// and [`DspError::Kernel`] when the eigendecomposition fails.
    pub fn new(series: Planar<'_>, rank_tolerance: f64, keep: Option<usize>) -> Result<Self> {
        let length = series.frames();
        if length == 0 {
            return Err(invalid("DSS needs series of one nonzero length"));
        }
        let covariance = symmetric_part(&channel_gram(series)?, 1.0 / length as f64);
        Self::from_covariance(covariance, rank_tolerance, keep)
    }

    /// Whitens as [`DssWhitening::new`] does, from the covariance of the series
    /// over time. It serves series that arrive in pieces.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`DssWhitening::new`] that follow from the covariance.
    pub fn from_covariance(
        covariance: Mat<f64>,
        rank_tolerance: f64,
        keep: Option<usize>,
    ) -> Result<Self> {
        let count = covariance.nrows();
        let first = covariance
            .self_adjoint_eigen(Side::Lower)
            .map_err(eigen_kernel)?;
        let first_values: Vec<f64> = first.S().column_vector().iter().copied().collect();
        let first_vectors = first.U().to_owned();
        let largest = first_values.iter().copied().fold(0.0_f64, f64::max);
        if !(largest.is_finite() && largest > 0.0) {
            return Err(invalid(
                "the DSS covariance has no positive finite eigenvalue",
            ));
        }
        let kept: Vec<usize> = (0..count)
            .rev()
            .filter(|&index| first_values[index] > rank_tolerance * largest)
            .take(keep.unwrap_or(count))
            .collect();
        let rank = kept.len();
        let whitener = Mat::from_fn(count, rank, |row, col| {
            let index = kept[col];
            first_vectors[(row, index)] / first_values[index].sqrt()
        });
        Ok(Self {
            covariance,
            whitener,
        })
    }

    /// Ranks the whitened components by the fraction of their power that a biased
    /// copy of the series keeps. `biased` is the covariance of that copy over time,
    /// with one row and one column per series.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `biased` has another size, and
    /// [`DspError::Kernel`] when the eigendecomposition fails.
    pub fn separate(&self, biased: &Mat<f64>) -> Result<DssSeparation> {
        let Self {
            covariance,
            whitener,
        } = self;
        if biased.nrows() != whitener.nrows() || biased.ncols() != whitener.nrows() {
            return Err(invalid(
                "the biased covariance needs one row and one column per series",
            ));
        }
        let rank = whitener.ncols();
        let whitened_bias = whitener.transpose() * biased * whitener;
        let whitened_bias = symmetric_part(&whitened_bias, 1.0);
        let second = whitened_bias
            .self_adjoint_eigen(Side::Lower)
            .map_err(eigen_kernel)?;
        let second_values: Vec<f64> = second.S().column_vector().iter().copied().collect();
        let second_vectors = second.U().to_owned();
        // The eigenvalues ascend. The scores descend.
        let scores: Vec<f64> = second_values.iter().rev().copied().collect();
        let order = Mat::from_fn(rank, rank, |row, col| second_vectors[(row, rank - 1 - col)]);
        let filters = whitener * &order;
        let patterns = covariance * &filters;
        Ok(DssSeparation {
            filters,
            patterns,
            scores,
        })
    }
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2019 nbara
// SPDX-SnippetCopyrightText: Alain de Cheveigné
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

/// Settings of [`dss_from_covariances`]. They are the arguments of meegkit's `dss0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DssOptions {
    /// Both decompositions keep at most this many principal components. `None`
    /// keeps every one above the threshold. This is meegkit's `keep1`.
    pub keep: Option<usize>,
    /// Both decompositions drop the principal components at or below this share of
    /// the largest eigenvalue. The default is 1e-9. This is meegkit's `keep2`.
    pub threshold: f64,
    /// Whether to return [`DssRotation::rotation_inverse`]. This is meegkit's
    /// `return_unmixing`.
    pub unmixing: bool,
}

impl Default for DssOptions {
    /// Every component, a threshold of 1e-9 and the inverse rotation. These are
    /// meegkit's defaults.
    fn default() -> Self {
        Self {
            keep: None,
            threshold: 1e-9,
            unmixing: true,
        }
    }
}

/// The result of [`dss_from_covariances`] and [`dss_from_trials`]. It holds what
/// meegkit's `dss0` returns.
#[derive(Debug, Clone, PartialEq)]
pub struct DssRotation {
    /// The rotation of the channels to normalized DSS components, one column each.
    pub rotation: Mat<f64>,
    /// The pseudoinverse of [`Self::rotation`], when [`DssOptions::unmixing`] is set.
    pub rotation_inverse: Option<Mat<f64>>,
    /// The column norms of `c0 * rotation`.
    pub series_power: Vec<f64>,
    /// The column norms of `c1 * rotation`.
    pub biased_power: Vec<f64>,
}

/// The eigenvalues and eigenvectors of a symmetric matrix, largest eigenvalue first.
/// It keeps those above `threshold` of the largest, then at most `keep` of them
/// (meegkit's `pca`).
fn sorted_eigen(
    matrix: &Mat<f64>,
    threshold: f64,
    keep: Option<usize>,
) -> Result<(Vec<f64>, Mat<f64>)> {
    let decomposition = symmetric_part(matrix, 1.0)
        .self_adjoint_eigen(Side::Lower)
        .map_err(eigen_kernel)?;
    let values: Vec<f64> = decomposition.S().column_vector().iter().copied().collect();
    let vectors = decomposition.U();
    let n = values.len();
    let largest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let kept: Vec<usize> = (0..n)
        .rev()
        .filter(|&i| values[i] / largest > threshold)
        .take(keep.unwrap_or(n))
        .collect();
    Ok((
        kept.iter().map(|&i| values[i]).collect(),
        Mat::from_fn(n, kept.len(), |r, c| vectors[(r, kept[c])]),
    ))
}

/// Separates sources from the covariance `c0` of the series and the covariance
/// `c1` of their biased copy. The means are not removed. The function follows
/// meegkit's `dss0`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the matrices are not square and of one size,
/// when a value is NaN or infinite, or when the threshold is outside 0 to 1.
/// Returns [`DspError::Kernel`] when a decomposition fails.
pub fn dss_from_covariances(
    c0: &Mat<f64>,
    c1: &Mat<f64>,
    options: &DssOptions,
) -> Result<DssRotation> {
    let size = c0.nrows();
    if c0.ncols() != size || c1.nrows() != size || c1.ncols() != size {
        return Err(invalid("c0 and c1 must be square and of one size"));
    }
    let all_finite = |matrix: &Mat<f64>| {
        (0..size).all(|column| (0..size).all(|row| matrix[(row, column)].is_finite()))
    };
    if !(all_finite(c0) && all_finite(c1)) {
        return Err(invalid("NaN or infinity in a DSS covariance"));
    }
    if !(0.0..=1.0).contains(&options.threshold) {
        return Err(invalid("the DSS threshold must be between 0 and 1"));
    }
    let (values0, vectors0) = sorted_eigen(c0, options.threshold, options.keep)?;
    let whitener = Mat::from_fn(size, values0.len(), |r, c| {
        vectors0[(r, c)] / values0[c].sqrt()
    });
    let c2 = whitener.transpose() * c1 * &whitener;
    let (_, vectors2) = sorted_eigen(&c2, options.threshold, options.keep)?;
    let mut rotation = &whitener * &vectors2;
    let norms = rotation.transpose() * c0 * &rotation;
    for c in 0..rotation.ncols() {
        let norm = norms[(c, c)].sqrt();
        for r in 0..rotation.nrows() {
            rotation[(r, c)] /= norm;
        }
    }
    let power = |covariance: &Mat<f64>| -> Vec<f64> {
        let product = covariance * &rotation;
        (0..product.ncols())
            .map(|c| {
                (0..product.nrows())
                    .map(|r| product[(r, c)].powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect()
    };
    let (series_power, biased_power) = (power(c0), power(c1));
    let rotation_inverse = if options.unmixing && rotation.ncols() > 0 {
        Some(rotation.thin_svd().map_err(eigen_kernel)?.pseudoinverse())
    } else {
        None
    };
    Ok(DssRotation {
        rotation,
        rotation_inverse,
        series_power,
        biased_power,
    })
}

/// Separates the sources that repeat over `trials`. The trial mean is the biased
/// copy. The function follows meegkit's `dss1`.
/// `keep` and `threshold` work as in [`DssOptions`].
///
/// # Correspondence with meegkit
///
/// `keep` and `threshold` are meegkit's `keep1` and `keep2`. A threshold of 1e-12 is
/// meegkit's default. The covariance of the trial mean has meegkit 0.2's scale,
/// `channels^2 / (frames * channels - 1)`. That scale also sets
/// [`DssRotation::biased_power`].
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when there is no trial, when the trials differ
/// in shape or have fewer than two samples, and the errors of [`dss_from_covariances`].
///
/// # Examples
///
/// Align samples across trials before taking their mean. Here channel zero repeats and
/// channel one reverses sign. Only the first survives averaging.
///
/// ```
/// use dsplib_decomposition::{Planar, dss_from_trials};
///
/// let first = Planar::new(&[1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0], 2)?;
/// let second = Planar::new(&[1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0], 2)?;
/// let fit = dss_from_trials(&[first, second], None, 1e-12)?;
/// assert_eq!(fit.rotation.ncols(), 1);
/// assert!(fit.rotation[(1, 0)].abs() < 1e-12);
/// # Ok::<(), dsplib_decomposition::DspError>(())
/// ```
pub fn dss_from_trials(
    trials: &[Planar<'_>],
    keep: Option<usize>,
    threshold: f64,
) -> Result<DssRotation> {
    let Some(head) = trials.first() else {
        return Err(invalid("DSS over trials needs at least one trial"));
    };
    let (channels, frames) = (head.channels(), head.frames());
    if frames < 2
        || trials
            .iter()
            .any(|trial| (trial.channels(), trial.frames()) != (channels, frames))
    {
        return Err(invalid(
            "DSS over trials needs trials of one shape with two or more samples",
        ));
    }
    let mut c0 = Mat::<f64>::zeros(channels, channels);
    let mut mean = vec![0.0; channels * frames];
    for trial in trials {
        let gram = channel_gram(*trial)?;
        c0 = Mat::from_fn(channels, channels, |r, c| c0[(r, c)] + gram[(r, c)]);
        for (sum, value) in mean.iter_mut().zip(trial.samples()) {
            *sum += value;
        }
    }
    let count = trials.len() as f64;
    mean.iter_mut().for_each(|value| *value /= count);
    let c0 = Mat::from_fn(channels, channels, |r, c| {
        c0[(r, c)] / (count * (frames as f64 - 1.0))
    });
    let gram = channel_gram(Planar::new(&mean, channels)?)?;
    let scale = (channels * channels) as f64 / ((frames * channels) as f64 - 1.0);
    let c1 = Mat::from_fn(channels, channels, |r, c| gram[(r, c)] * scale);
    dss_from_covariances(
        &c0,
        &c1,
        &DssOptions {
            keep,
            threshold,
            unmixing: true,
        },
    )
}

// SPDX-SnippetEnd
