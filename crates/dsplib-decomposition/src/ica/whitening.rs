// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2016 Picard
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Centering, reduction by principal component analysis (PCA) and the whitening of
//! each method of independent component analysis (ICA).

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::svd::{ComputeSvdVectors, svd, svd_scratch};
use faer::{Mat, MatRef, Par, Spec};

use super::orthogonalization::{all_finite, eigen};
use super::{WhitenSolver, WhiteningSign};
use crate::products::{centered_rows, channel_gram, column_gram, left_product, row_means};
use crate::{DspError, PlanarBuf, Result};
use dsplib_core::execution::workers::each_row;
use dsplib_core::invalid;

/// The channels reduced to `k` dimensions, and the map that reduces them.
pub(super) struct Prepared {
    pub(super) mean: Vec<f64>,
    /// The reduced channels, `k × length`. The principal components are not scaled.
    pub(super) data: Mat<f64>,
    /// The `k × channels` matrix that maps the centered channels to `data`.
    pub(super) projection: Mat<f64>,
    /// `Σ x(t) x(t)ᵀ` of the centered channels.
    pub(super) gram: Mat<f64>,
}

/// Reduces the channels to their `components` leading principal components. Subtracts
/// each channel's mean first when `center` is set. `None` keeps the channels as they are.
pub(super) fn prepare(
    channels: &[&[f64]],
    components: Option<usize>,
    center: bool,
) -> Result<Prepared> {
    let count = channels.len();
    let length = channels[0].len();
    if count < 2 || length <= count {
        return Err(invalid(
            "ICA needs two or more channels, each longer than the channel count",
        ));
    }
    if channels.iter().any(|c| c.iter().any(|v| !v.is_finite())) {
        return Err(DspError::NonFinite("ICA input"));
    }
    let k = components.unwrap_or(count);
    if k == 0 || k > count {
        return Err(invalid(
            "ICA components must be between 1 and the channel count",
        ));
    }
    let mean: Vec<f64> = if center {
        channels
            .iter()
            .map(|c| c.iter().sum::<f64>() / length as f64)
            .collect()
    } else {
        vec![0.0; count]
    };
    let mut centered = PlanarBuf::zeros(count, length)?;
    each_row(&mut centered, |channel, row| -> Result<()> {
        for (slot, value) in row.iter_mut().zip(channels[channel]) {
            *slot = value - mean[channel];
        }
        Ok(())
    })?;
    let gram = channel_gram(centered.view())?;
    if !all_finite(&gram) {
        return Err(DspError::NonFinite("ICA channel Gram matrix"));
    }
    let projection = if k == count {
        Mat::<f64>::identity(count, count)
    } else {
        let (_, vectors) = eigen(&gram)?;
        Mat::from_fn(k, count, |r, c| vectors[(c, count - 1 - r)])
    };
    let view = MatRef::from_column_major_slice(centered.samples(), length, count);
    let data = left_product(projection.as_ref(), view.transpose())?;
    Ok(Prepared {
        mean,
        data,
        projection,
        gram,
    })
}

/// Returns `scale · C^{-1/2}`, with the covariance `C` of the rows over `n - 1`.
pub(super) fn sphering(data: &Mat<f64>, scale: f64) -> Result<Mat<f64>> {
    let (k, length) = (data.nrows(), data.ncols());
    let means = row_means(data.as_ref())?;
    let centered = centered_rows(data.as_ref(), &means)?;
    let covariance = column_gram(centered.as_ref())? * faer::Scale(1.0 / (length as f64 - 1.0));
    let (values, vectors) = eigen(&covariance)?;
    if values.iter().any(|v| *v <= 0.0) {
        return Err(invalid(
            "ICA cannot whiten rank-deficient data. Reduce the component count",
        ));
    }
    Ok(Mat::from_fn(k, k, |r, c| {
        (0..k)
            .map(|j| scale * vectors[(r, j)] * vectors[(c, j)] / values[j].sqrt())
            .sum::<f64>()
    }))
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2016 Picard
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

/// PCA whitening uses `K = (u / d)ᵀ √T`. Each column of `u` is a principal direction, `d` holds
/// the singular values and `T` counts samples. `center` removes the mean. `sign` sets each
/// direction's sign after mapping it to channels through `projection`.
pub(super) fn pca_whitening(
    data: &Mat<f64>,
    projection: &Mat<f64>,
    sign: WhiteningSign,
    center: bool,
    solver: WhitenSolver,
) -> Result<Mat<f64>> {
    let (k, length) = (data.nrows(), data.ncols());
    let centered = if center {
        let means = row_means(data.as_ref())?;
        centered_rows(data.as_ref(), &means)?
    } else {
        data.clone()
    };
    // Column `r` of `directions` is the `r`-th principal direction, and
    // `singular[r]` its singular value, largest first.
    let (singular, directions) = match solver {
        WhitenSolver::Eigh => {
            let (values, vectors) = eigen(&column_gram(centered.as_ref())?)?;
            if values.iter().any(|v| *v <= 0.0) {
                return Err(invalid(
                    "ICA cannot whiten rank-deficient data. Reduce the component count",
                ));
            }
            let singular: Vec<f64> = (0..k).map(|r| values[k - 1 - r].sqrt()).collect();
            (singular, Mat::from_fn(k, k, |c, r| vectors[(c, k - 1 - r)]))
        }
        WhitenSolver::Svd => {
            // A downstream crate can enable faer's Rayon feature. Fix the
            // reduction order here even then, and skip the unused time vectors.
            let mut singular = vec![0.0; k];
            let mut directions = Mat::zeros(k, k);
            let params = Spec::default();
            let mut buffer = MemBuffer::new(svd_scratch::<f64>(
                k,
                length,
                ComputeSvdVectors::Thin,
                ComputeSvdVectors::No,
                Par::Seq,
                params,
            ));
            svd(
                centered.as_ref(),
                DiagMut::from_slice_mut(&mut singular),
                Some(directions.as_mut()),
                None,
                Par::Seq,
                MemStack::new(&mut buffer),
                params,
            )
            .map_err(|error| DspError::Kernel(format!("ICA whitening SVD failed: {error:?}")))?;
            if singular.iter().any(|v| !v.is_finite()) {
                return Err(DspError::NonFinite("ICA singular values"));
            }
            if singular.iter().any(|v| *v <= 0.0) {
                return Err(invalid(
                    "ICA cannot whiten rank-deficient data. Reduce the component count",
                ));
            }
            (singular, directions)
        }
    };
    drop(centered);
    let mut whitening = Mat::from_fn(k, k, |r, c| {
        directions[(c, r)] / singular[r] * (length as f64).sqrt()
    });
    for r in 0..k {
        let negative = match sign {
            WhiteningSign::FirstChannel => {
                (0..k)
                    .map(|c| projection[(c, 0)] * directions[(c, r)])
                    .sum::<f64>()
                    < 0.0
            }
            WhiteningSign::LargestEntry => {
                // The largest entry of the row on the channels sets the sign.
                let entry = |c: usize| {
                    (0..k)
                        .map(|j| whitening[(r, j)] * projection[(j, c)])
                        .sum::<f64>()
                };
                let (_, value) = (0..projection.ncols()).fold((0.0_f64, 0.0_f64), |best, c| {
                    let value = entry(c);
                    if value.abs() > best.0 {
                        (value.abs(), value)
                    } else {
                        best
                    }
                });
                value < 0.0
            }
        };
        if negative {
            for c in 0..k {
                whitening[(r, c)] = -whitening[(r, c)];
            }
        }
    }
    Ok(whitening)
}

// SPDX-SnippetEnd
