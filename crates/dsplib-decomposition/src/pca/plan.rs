// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Requests and checked plans of a principal component analysis (PCA) on
//! planar blocks, with the size and cancellation checks.

use std::mem::size_of;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::{Deserialize, Serialize};

use super::PcaModel;
use crate::{DspError, Result};
use dsplib_core::invalid;

/// The scaling of the component scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PcaScaling {
    /// Component scores retain their covariance eigenvalues as variances.
    Scores,
    /// Component scores have unit variance.
    Whiten,
}

/// The shape, scaling and size limits of one PCA fit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PcaRequest {
    /// Number of planar rows in the sample block.
    pub channels: usize,
    /// Number of frames in every channel row.
    pub frames: usize,
    /// Number of leading components to retain.
    pub components: usize,
    /// Whether the fit is ordinary or whitened.
    pub scaling: PcaScaling,
    /// Maximum channel count.
    pub max_channels: usize,
    /// Maximum frame count per channel.
    pub max_frames: usize,
    /// Maximum retained component count.
    pub max_components: usize,
    /// Maximum bytes in each input, score, projection, mean or component array,
    /// checked per array. The dimension limits bound the work memory of the fit.
    pub max_block_bytes: u64,
}

/// A checked plan of one PCA or whitening fit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct PcaPlan {
    pub(super) channels: usize,
    pub(super) frames: usize,
    pub(super) components: usize,
    pub(super) scaling: PcaScaling,
}

impl PcaPlan {
    /// Number of planar rows in the sample block.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Number of frames in every channel row.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Number of leading components retained.
    pub fn components(&self) -> usize {
        self.components
    }

    /// Whether the fit is ordinary or whitened.
    pub fn scaling(&self) -> PcaScaling {
        self.scaling
    }
}

/// Limits and scaling for applying an existing fitted model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PcaTransformRequest {
    /// Frames per channel in the new planar block.
    pub frames: usize,
    /// Must match the scaling used when the model was fitted.
    pub scaling: PcaScaling,
    /// Maximum frame count.
    pub max_frames: usize,
    /// Maximum bytes in each input, score or fitted-model array independently.
    pub max_block_bytes: u64,
}

/// A checked plan to apply one PCA model to another block.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct PcaTransformPlan {
    pub(super) channels: usize,
    pub(super) frames: usize,
    pub(super) components: usize,
    pub(super) scaling: PcaScaling,
}

impl PcaTransformPlan {
    /// Number of planar rows in the new block, from the fitted model.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Number of frames in every channel row of the new block.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Number of components the model produces.
    pub fn components(&self) -> usize {
        self.components
    }

    /// The scaling the model was fitted with.
    pub fn scaling(&self) -> PcaScaling {
        self.scaling
    }
}

/// Checks the PCA shape and the byte limit of each array.
///
/// # Errors
///
/// - [`DspError::Cancelled`] when `cancel` is set.
/// - [`DspError::Invalid`] when `channels` is zero, `frames` is below
///   two, `components` is zero, above `channels` or above `frames - 1`, a
///   count exceeds its configured maximum, a size overflows, or the sample,
///   score or model arrays exceed `max_block_bytes`.
pub fn plan_pca(request: &PcaRequest, cancel: &AtomicBool) -> Result<PcaPlan> {
    checkpoint(cancel)?;
    if request.channels == 0 {
        return Err(invalid("PCA requires at least one channel"));
    }
    if request.frames < 2 {
        return Err(invalid("PCA requires at least two frames"));
    }
    if request.components == 0 || request.components > request.channels {
        return Err(invalid(
            "PCA component count must be between one and the channel count",
        ));
    }
    if request.components > request.frames - 1 {
        return Err(invalid(
            "PCA cannot retain more components than centered-data rank",
        ));
    }
    if request.channels > request.max_channels {
        return Err(invalid("PCA channel count exceeds the configured maximum"));
    }
    if request.frames > request.max_frames {
        return Err(invalid("PCA frame count exceeds the configured maximum"));
    }
    if request.components > request.max_components {
        return Err(invalid(
            "PCA component count exceeds the configured maximum",
        ));
    }
    let sample_values = checked_product(request.channels, request.frames, "PCA samples")?;
    let score_values = checked_product(request.components, request.frames, "PCA scores")?;
    check_numeric_block(sample_values, request.max_block_bytes, "PCA samples")?;
    check_numeric_block(score_values, request.max_block_bytes, "PCA scores")?;
    validate_model_blocks(
        request.channels,
        request.components,
        request.max_block_bytes,
    )?;

    Ok(PcaPlan {
        channels: request.channels,
        frames: request.frames,
        components: request.components,
        scaling: request.scaling,
    })
}

/// Checks and plans the application of an already fitted model, without refitting.
///
/// # Errors
///
/// - [`DspError::Cancelled`] when `cancel` is set.
/// - [`DspError::Invalid`] when `request.frames` is zero or above
///   `max_frames`, `request.scaling` differs from the model's scaling, a
///   size overflows, or the input, score or model arrays exceed
///   `max_block_bytes`.
pub fn plan_pca_transform(
    model: &PcaModel,
    request: &PcaTransformRequest,
    cancel: &AtomicBool,
) -> Result<PcaTransformPlan> {
    checkpoint(cancel)?;
    if request.frames == 0 {
        return Err(invalid("PCA transform requires at least one frame"));
    }
    if request.frames > request.max_frames {
        return Err(invalid(
            "PCA transform frame count exceeds the configured maximum",
        ));
    }
    if request.scaling != model.plan.scaling {
        return Err(invalid("PCA transform scaling must match the fitted model"));
    }
    let input_values = checked_product(model.plan.channels, request.frames, "PCA transform input")?;
    let output_values = checked_product(
        model.plan.components,
        request.frames,
        "PCA transform output",
    )?;
    check_numeric_block(input_values, request.max_block_bytes, "PCA transform input")?;
    check_numeric_block(
        output_values,
        request.max_block_bytes,
        "PCA transform output",
    )?;
    validate_model_blocks(
        model.plan.channels,
        model.plan.components,
        request.max_block_bytes,
    )?;

    Ok(PcaTransformPlan {
        channels: model.plan.channels,
        frames: request.frames,
        components: model.plan.components,
        scaling: request.scaling,
    })
}

pub(super) fn checkpoint(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(DspError::Cancelled)
    } else {
        Ok(())
    }
}

pub(super) fn checkpoint_index(index: usize, cancel: &AtomicBool) -> Result<()> {
    const CHECK_INTERVAL: usize = 65_536;
    if index.is_multiple_of(CHECK_INTERVAL) {
        checkpoint(cancel)?;
    }
    Ok(())
}

fn checked_product(left: usize, right: usize, what: &str) -> Result<usize> {
    left.checked_mul(right)
        .ok_or_else(|| invalid(format!("{what} shape overflows usize")))
}

fn bytes_for_f64(values: usize, what: &str) -> Result<u64> {
    u64::try_from(values)
        .ok()
        .and_then(|count| count.checked_mul(size_of::<f64>() as u64))
        .ok_or_else(|| invalid(format!("{what} byte count overflows u64")))
}

fn check_numeric_block(values: usize, maximum: u64, what: &str) -> Result<()> {
    if bytes_for_f64(values, what)? > maximum {
        return Err(invalid(format!(
            "{what} block exceeds the configured maximum"
        )));
    }
    Ok(())
}

fn validate_model_blocks(channels: usize, components: usize, maximum: u64) -> Result<()> {
    let weights = checked_product(components, channels, "PCA model projection weights")?;
    check_numeric_block(weights, maximum, "PCA projection weights")?;
    check_numeric_block(channels, maximum, "PCA channel means")?;
    check_numeric_block(components, maximum, "PCA component vectors")
}
