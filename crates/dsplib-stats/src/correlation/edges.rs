// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The sparse edges that each row of correlations keeps.

use super::RowLists;
use crate::Result;
use dsplib_core::invalid;

/// The edges each row keeps. A row never keeps itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EdgeRule {
    /// Keep the `k` largest values. Ties go to the lower column index.
    /// `k` must be positive and less than the number of rows.
    Largest(usize),
    /// Keep values at or above the limit. The limit must not be NaN.
    AtLeast(f32),
}

impl EdgeRule {
    pub(super) fn validate(self, n: usize) -> Result<()> {
        match self {
            Self::Largest(k) if k == 0 || k >= n => Err(invalid(
                "the edge count must lie between one and the row count less one",
            )),
            Self::AtLeast(v) if v.is_nan() => Err(invalid("the edge limit must not be NaN")),
            _ => Ok(()),
        }
    }
}

/// Compressed sparse rows with ascending columns in each row.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SparseRows {
    /// Start index of each row in `columns` and `values`, followed by the total entry count.
    pub offsets: Vec<usize>,
    /// The column of each entry.
    pub columns: Vec<u32>,
    /// The correlation of each entry.
    pub values: Vec<f32>,
}

/// Pairs to remove before thresholding or ranking correlations.
#[derive(Clone, Copy, Debug)]
pub struct EdgeMask<'a> {
    /// Column indices to remove in each row.
    pub excluded: RowLists<'a>,
    /// A nonzero entry marks a node. Edges between two marked nodes are excluded.
    pub marked: &'a [u8],
}

impl EdgeMask<'_> {
    pub(super) fn check(&self, n: usize, rule: EdgeRule) -> Result<()> {
        self.excluded.validate(n)?;
        if self.marked.len() != n || rule == EdgeRule::AtLeast(f32::NEG_INFINITY) {
            return Err(invalid(
                "edge masking requires one flag per node and a cut above negative infinity",
            ));
        }
        Ok(())
    }
}

impl SparseRows {
    pub(super) fn check_edges(self) -> Result<Self> {
        if self.values.iter().any(|v| !v.is_finite()) {
            return Err(invalid("too few eligible edges or a nonfinite correlation"));
        }
        Ok(self)
    }
}
