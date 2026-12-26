// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Counts and sums of the correlations at or above a cut in each row.

use rayon::prelude::*;

use crate::Result;
use dsplib_core::invalid;

/// The cut of each row in [`RowStatistics`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RowCut {
    /// The k-th smallest value of the row, with k counted from one.
    Smallest(usize),
    /// Use the same threshold for every row. The threshold must not be NaN.
    AtLeast(f32),
}

/// Stores column indices row by row in strictly increasing order within each row.
#[derive(Debug, Clone, Copy)]
pub struct RowLists<'a> {
    /// Start index of each row in `members`, followed by `members.len()`.
    pub offsets: &'a [usize],
    /// The listed columns.
    pub members: &'a [u32],
}

impl RowLists<'_> {
    pub(super) fn validate(&self, n: usize) -> Result<()> {
        let o = self.offsets;
        if o.len() != n + 1
            || o[0] != 0
            || o[n] != self.members.len()
            || o.windows(2).any(|p| p[0] > p[1])
        {
            return Err(invalid(
                "row lists need ascending offsets that end at the member count",
            ));
        }
        let sorted = o.par_windows(2).all(|p| {
            let row = &self.members[p[0]..p[1]];
            row.windows(2).all(|q| q[0] < q[1]) && row.last().is_none_or(|&b| (b as usize) < n)
        });
        if !sorted {
            return Err(invalid(
                "each row list needs strictly ascending columns below the row count",
            ));
        }
        Ok(())
    }

    pub(super) fn of(&self, a: usize) -> &[u32] {
        &self.members[self.offsets[a]..self.offsets[a + 1]]
    }
}

/// Counts and sums of the values at or above a cut in each row.
/// Group `j` takes only the columns whose bit `j` is set in `groups`.
#[derive(Debug, Clone, Copy)]
pub struct RowStatistics<'a> {
    /// The cut of each row.
    pub cut: RowCut,
    /// One bit mask per column. Empty when `group_count` is zero.
    pub groups: &'a [u32],
    /// The number of group bits. At most 32.
    pub group_count: usize,
    /// Columns left out of the counts and sums of each row. The cut still ranks
    /// the whole row.
    pub exclude: Option<RowLists<'a>>,
}

impl RowStatistics<'_> {
    pub(super) fn validate(&self, n: usize) -> Result<()> {
        match self.cut {
            RowCut::Smallest(k) if k == 0 || k > n => {
                return Err(invalid(
                    "the cut rank must lie between one and the row count",
                ));
            }
            RowCut::AtLeast(v) if v.is_nan() => return Err(invalid("the cut must not be NaN")),
            _ => {}
        }
        if self.group_count > 32 {
            return Err(invalid("row statistics take at most 32 groups"));
        }
        let expected = if self.group_count == 0 { 0 } else { n };
        let spare = !((1u64 << self.group_count) - 1) as u32;
        if self.groups.len() != expected || self.groups.iter().any(|g| g & spare != 0) {
            return Err(invalid(
                "groups need one mask per column within the group bits",
            ));
        }
        if let Some(lists) = &self.exclude {
            lists.validate(n)?;
        }
        Ok(())
    }
}

/// The result of [`RowStatistics`].
#[derive(Debug, Clone, PartialEq)]
pub struct RowSummary {
    /// The cut of each row.
    pub cut: Vec<f32>,
    /// The number of values at or above the cut.
    pub count: Vec<u32>,
    /// The sum of the values at or above the cut.
    pub sum: Vec<f64>,
    /// The number of groups.
    pub group_count: usize,
    /// Row-major counts with `group_count` values per row.
    pub group_counts: Vec<u32>,
    /// Row-major sums with `group_count` values per row.
    pub group_sums: Vec<f64>,
}
