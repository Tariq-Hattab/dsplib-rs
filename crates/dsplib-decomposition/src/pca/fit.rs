// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The fit of a principal component analysis (PCA) through Linfa and the
//! projection of blocks onto its components.

use std::sync::atomic::AtomicBool;

use linfa::DatasetBase;
use linfa::traits::{Fit, Predict};
use linfa_reduction::Pca as LinfaPca;
use ndarray::{Array2, ArrayView2, Axis};

use super::plan::{checkpoint, checkpoint_index};
use super::{PcaBlock, PcaModel, PcaPlan, PcaResult, PcaScaling, PcaTransformPlan};
use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::invalid;

/// Fits and applies PCA or whitening on planar samples.
///
/// Cancellation is checked before and after fit and projection. Each component's largest-magnitude
/// projection weight is positive. [`FittedPca`](super::FittedPca) takes sample rows.
///
/// # Errors
///
/// - [`DspError::Cancelled`] when `cancel` is set.
/// - [`DspError::Invalid`] when `samples` differs from the plan's shape, the
///   samples hold fewer components with variance than the plan requests, or the
///   fit returns projection weights of the wrong shape.
/// - [`DspError::NonFinite`] when a sample, an eigenvalue, a mean, a
///   projection weight or a score is NaN or infinite.
/// - [`DspError::Kernel`] when the fit fails.
pub fn pca(samples: Planar<'_>, plan: &PcaPlan, cancel: &AtomicBool) -> Result<PcaResult> {
    checkpoint(cancel)?;
    check_shape(samples, plan.channels, plan.frames, "PCA samples")?;
    validate_finite(samples.samples(), "PCA input", cancel)?;

    let records = input_records(samples)?;
    let dataset = DatasetBase::from(records);
    checkpoint(cancel)?;
    let fitted = LinfaPca::params(plan.components)
        .whiten(plan.scaling == PcaScaling::Whiten)
        .fit(&dataset)
        .map_err(|error| DspError::Kernel(format!("PCA fit failed: {error}")))?;
    checkpoint(cancel)?;

    if fitted.singular_values().len() != plan.components {
        return Err(invalid(format!(
            "the data hold {} components with variance, fewer than the requested {}",
            fitted.singular_values().len(),
            plan.components
        )));
    }
    // Linfa 0.8.1 divides by the component count minus one in `explained_variance()`. For the
    // sample covariance, divide each squared singular value by the frame count minus one.
    let covariance_divisor = (plan.frames - 1) as f64;
    let eigenvalues = fitted
        .singular_values()
        .iter()
        .map(|singular_value| singular_value * singular_value / covariance_divisor)
        .collect::<Vec<_>>();
    if eigenvalues.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("PCA singular values"));
    }
    let means = fitted.mean().iter().copied().collect::<Vec<_>>();
    if means.len() != plan.channels || means.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("PCA means"));
    }
    let projection_weights = fitted_projection_weights(&fitted, plan)?;
    let (projection_weights, canonical_signs) =
        canonicalize_projection_weights(projection_weights, cancel)?;

    checkpoint(cancel)?;
    let predicted = fitted.predict(&records);
    checkpoint(cancel)?;
    let scores = canonical_component_major_scores(predicted, &canonical_signs, cancel)?;

    Ok(PcaResult {
        model: PcaModel {
            plan: *plan,
            fitted,
            means,
            eigenvalues,
            projection_weights,
            canonical_signs,
        },
        scores,
    })
}

/// Applies the fitted PCA model to another planar block.
///
/// The matrix product cannot be interrupted. Cancellation is checked before and
/// after it.
///
/// # Errors
///
/// - [`DspError::Cancelled`] when `cancel` is set.
/// - [`DspError::Invalid`] when `plan` channels, components or scaling
///   differ from the model's, or `samples` differs from the plan's shape.
/// - [`DspError::NonFinite`] when a sample or an output score is NaN
///   or infinite.
pub fn transform_pca(
    samples: Planar<'_>,
    model: &PcaModel,
    plan: &PcaTransformPlan,
    cancel: &AtomicBool,
) -> Result<PcaBlock> {
    checkpoint(cancel)?;
    if plan.channels != model.plan.channels
        || plan.components != model.plan.components
        || plan.scaling != model.plan.scaling
    {
        return Err(invalid(
            "PCA transform plan does not match the fitted model",
        ));
    }
    check_shape(samples, plan.channels, plan.frames, "PCA transform input")?;
    validate_finite(samples.samples(), "PCA transform input", cancel)?;
    let records = input_records(samples)?;
    checkpoint(cancel)?;
    let predicted = model.fitted.predict(&records);
    checkpoint(cancel)?;
    let scores = canonical_component_major_scores(predicted, &model.canonical_signs, cancel)?;
    Ok(PcaBlock {
        plan: *plan,
        scores,
    })
}

fn check_shape(samples: Planar<'_>, channels: usize, frames: usize, what: &str) -> Result<()> {
    if (samples.channels(), samples.frames()) != (channels, frames) {
        return Err(invalid(format!(
            "{what} holds {} channels of {} frames, the plan {channels} of {frames}",
            samples.channels(),
            samples.frames()
        )));
    }
    Ok(())
}

fn input_records(samples: Planar<'_>) -> Result<ArrayView2<'_, f64>> {
    ArrayView2::from_shape((samples.channels(), samples.frames()), samples.samples())
        .map(ArrayView2::reversed_axes)
        .map_err(|error| invalid(format!("PCA input layout is invalid: {error}")))
}

fn validate_finite(samples: &[f64], label: &'static str, cancel: &AtomicBool) -> Result<()> {
    for (index, sample) in samples.iter().enumerate() {
        checkpoint_index(index, cancel)?;
        if !sample.is_finite() {
            return Err(DspError::NonFinite(label));
        }
    }
    Ok(())
}

fn fitted_projection_weights(fitted: &LinfaPca<f64>, plan: &PcaPlan) -> Result<Array2<f64>> {
    let weights = fitted.components().to_owned();
    if weights.shape() != [plan.components, plan.channels] {
        return Err(invalid(format!(
            "the PCA fit returned component shape {:?}, expected [{}, {}]",
            weights.shape(),
            plan.components,
            plan.channels
        )));
    }
    Ok(weights)
}

fn canonicalize_projection_weights(
    mut weights: Array2<f64>,
    cancel: &AtomicBool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut signs = Vec::new();
    signs
        .try_reserve_exact(weights.nrows())
        .map_err(|error| invalid(format!("PCA sign allocation failed: {error}")))?;
    for (component, mut row) in weights.axis_iter_mut(Axis(0)).enumerate() {
        checkpoint(cancel)?;
        let mut pivot_value = 0.0_f64;
        let mut pivot_magnitude = 0.0_f64;
        for (channel, value) in row.iter().copied().enumerate() {
            checkpoint_index(channel, cancel)?;
            if !value.is_finite() {
                return Err(DspError::NonFinite("PCA projection weights"));
            }
            let magnitude = value.abs();
            if magnitude > pivot_magnitude {
                pivot_value = value;
                pivot_magnitude = magnitude;
            }
        }
        let sign = if pivot_value < 0.0 { -1.0 } else { 1.0 };
        row *= sign;
        signs.push(sign);
        checkpoint_index(component, cancel)?;
    }
    Ok((weights.iter().copied().collect(), signs))
}

fn canonical_component_major_scores(
    mut scores: Array2<f64>,
    signs: &[f64],
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    if scores.ncols() != signs.len() {
        return Err(invalid(
            "the PCA scores do not match the component count of the fitted model",
        ));
    }
    for (component, (mut column, sign)) in scores
        .axis_iter_mut(Axis(1))
        .zip(signs.iter().copied())
        .enumerate()
    {
        checkpoint(cancel)?;
        column *= sign;
        checkpoint_index(component, cancel)?;
    }
    if scores.iter().any(|value| !value.is_finite()) {
        return Err(DspError::NonFinite("PCA scores"));
    }
    PlanarBuf::new(
        scores.reversed_axes().iter().copied().collect(),
        signs.len(),
    )
}
