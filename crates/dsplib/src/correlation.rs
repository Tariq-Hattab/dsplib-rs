// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Pearson or Spearman correlations in row blocks on the CPU, or on an NVIDIA GPU
//! with the `cuda` feature. Each block yields products, row statistics or sparse edges.
//!
#![doc = include_str!("../docs/correlation.md")]

#[doc(inline)]
pub use dsplib_stats::PRODUCT_COLUMNS;
#[doc(inline)]
pub use dsplib_stats::{
    BlockCorrelation, CorrelationMethod, CorrelationRows, CpuCorrelation, EdgeMask, EdgeRule,
    Fisher, Projection, RowCut, RowLists, RowStatistics, RowSummary, SparseRows, Term, Transform,
    UnitRows, partial_correlation,
};
#[cfg(feature = "cuda")]
#[doc(inline)]
pub use dsplib_stats::{
    CudaCorrelation, CudaCorrelationOptions, CudaCorrelationReport, CudaDesignMatrix,
    SourceTargetRows,
};
