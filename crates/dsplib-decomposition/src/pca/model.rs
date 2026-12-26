// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The fitted model of a principal component analysis (PCA) and its scores.

use linfa_reduction::Pca as LinfaPca;
use serde::Serialize;

use super::{PcaPlan, PcaTransformPlan};
use crate::{Planar, PlanarBuf};

/// A fitted principal component analysis (PCA) model projects new samples onto the same axes.
#[derive(Debug, Clone, PartialEq)]
pub struct PcaModel {
    pub(super) plan: PcaPlan,
    pub(super) fitted: LinfaPca<f64>,
    pub(super) means: Vec<f64>,
    pub(super) eigenvalues: Vec<f64>,
    pub(super) projection_weights: Vec<f64>,
    pub(super) canonical_signs: Vec<f64>,
}

/// The fitted model and the training scores, one row per component.
#[derive(Debug, Clone, PartialEq)]
pub struct PcaResult {
    pub(super) model: PcaModel,
    pub(super) scores: PlanarBuf,
}

impl PcaModel {
    /// Returns the plan used to fit this model.
    pub fn plan(&self) -> &PcaPlan {
        &self.plan
    }

    /// The mean of each channel over the fitted samples.
    pub fn means(&self) -> &[f64] {
        &self.means
    }

    /// Retained covariance eigenvalues in descending order.
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Returns weights in `[component][channel]` order. Each row projects a centered sample
    /// onto one component. In ordinary PCA each row is a unit right singular vector.
    /// With whitening, the weights also scale the scores to unit variance.
    pub fn projection_weights(&self) -> &[f64] {
        &self.projection_weights
    }
}

impl PcaResult {
    /// The fitted model, for use on later blocks.
    pub fn model(&self) -> &PcaModel {
        &self.model
    }

    /// The fitted model, without the training scores.
    pub fn into_model(self) -> PcaModel {
        self.model
    }

    /// The plan the model was fitted with. See [`PcaModel::plan`].
    pub fn plan(&self) -> &PcaPlan {
        self.model.plan()
    }

    /// Per-channel means. See [`PcaModel::means`].
    pub fn means(&self) -> &[f64] {
        self.model.means()
    }

    /// Retained eigenvalues in descending order. See [`PcaModel::eigenvalues`].
    pub fn eigenvalues(&self) -> &[f64] {
        self.model.eigenvalues()
    }

    /// Projection rows. See [`PcaModel::projection_weights`].
    pub fn projection_weights(&self) -> &[f64] {
        self.model.projection_weights()
    }

    /// The transformed samples, one row per component.
    pub fn scores(&self) -> Planar<'_> {
        self.scores.view()
    }
}

/// Scores from a fitted model, one row per component.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct PcaBlock {
    pub(super) plan: PcaTransformPlan,
    pub(super) scores: PlanarBuf,
}

impl PcaBlock {
    /// The plan that produced these scores.
    pub fn plan(&self) -> &PcaTransformPlan {
        &self.plan
    }

    /// The transformed samples, one row per component.
    pub fn scores(&self) -> Planar<'_> {
        self.scores.view()
    }
}
