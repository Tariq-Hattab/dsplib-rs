// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The interface that the CPU and GPU backends share.

use super::{
    CorrelationRows, EdgeMask, EdgeRule, Projection, RowStatistics, RowSummary, SparseRows,
};
use crate::Result;

/// Number of correlation columns per partial product. Products use float32 and
/// their sum uses float64.
pub const PRODUCT_COLUMNS: usize = 256;

/// A backend that computes correlations in row blocks.
pub trait BlockCorrelation {
    /// Computes the products of [`Projection`]. Returns a row-major matrix with one
    /// row per series row and the term columns side by side.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] for inconsistent shapes or settings.
    /// Returns [`crate::DspError::NonFinite`] for a NaN or infinite input.
    /// A GPU backend returns [`crate::DspError::Kernel`] when a device call fails.
    fn project(
        &mut self,
        rows: &CorrelationRows<'_>,
        projection: &Projection<'_>,
    ) -> Result<Vec<f64>>;

    /// Computes the counts and sums of [`RowStatistics`].
    ///
    /// # Errors
    ///
    /// Returns the errors of [`BlockCorrelation::project`].
    fn row_statistics(
        &mut self,
        rows: &CorrelationRows<'_>,
        statistics: &RowStatistics<'_>,
    ) -> Result<RowSummary>;

    /// Returns the edges of each row under `rule`.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`BlockCorrelation::project`].
    fn edges(&mut self, rows: &CorrelationRows<'_>, rule: EdgeRule) -> Result<SparseRows> {
        self.masked_edges(rows, rule, None)
    }

    /// Removes excluded pairs before applying the edge rule.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`BlockCorrelation::project`]. Returns
    /// [`crate::DspError::Invalid`] when a row has fewer eligible neighbors than
    /// the rank, or when a mask comes with a cut of negative infinity.
    fn masked_edges(
        &mut self,
        rows: &CorrelationRows<'_>,
        rule: EdgeRule,
        mask: Option<EdgeMask<'_>>,
    ) -> Result<SparseRows>;
}
