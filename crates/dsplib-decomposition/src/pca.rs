// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Principal component analysis (PCA) and whitening of planar blocks, with
//! limits on the block size. The fit runs through Linfa.
//! [`FittedPca`] works on sample rows with a choice of solvers.

#[cfg(feature = "arpack")]
mod arpack;
mod fit;
mod model;
mod plan;
pub(crate) mod solvers;

pub use fit::{pca, transform_pca};
pub use model::{PcaBlock, PcaModel, PcaResult};
pub use plan::{
    PcaPlan, PcaRequest, PcaScaling, PcaTransformPlan, PcaTransformRequest, plan_pca,
    plan_pca_transform,
};
pub use solvers::{
    FittedPca, IncrementalPca, PcaComponents, PcaOptions, PcaSolver, PowerIterationNormalizer,
};
