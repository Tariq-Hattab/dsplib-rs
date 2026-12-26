// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Pearson or Spearman correlations in row blocks on the CPU, or on an NVIDIA GPU
//! with the `cuda` feature. Each block yields products, row statistics or sparse edges.
//!
#![doc = include_str!("../docs/correlation.md")]

mod backend;
mod cpu;
#[cfg(feature = "cuda")]
mod cuda;
mod edges;
mod partial;
mod projection;
mod row_statistics;
mod rows;

pub use backend::{BlockCorrelation, PRODUCT_COLUMNS};
pub use cpu::CpuCorrelation;
#[cfg(feature = "cuda")]
pub use cuda::{
    CudaCorrelation, CudaCorrelationOptions, CudaCorrelationReport, CudaDesignMatrix,
    SourceTargetRows,
};
pub use edges::{EdgeMask, EdgeRule, SparseRows};
pub use partial::partial_correlation;
pub use projection::{Fisher, Projection, Term, Transform};
pub use row_statistics::{RowCut, RowLists, RowStatistics, RowSummary};
pub use rows::{CorrelationMethod, CorrelationRows, UnitRows};
