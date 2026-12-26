// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Correlations in blocks on the CPU.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};
use rayon::prelude::*;

use super::{
    BlockCorrelation, CorrelationRows, EdgeMask, EdgeRule, PRODUCT_COLUMNS, Projection, RowCut,
    RowStatistics, RowSummary, SparseRows, Transform,
};
use crate::Result;
use dsplib_core::execution::workers::in_worker_pool;
use dsplib_core::invalid;

/// Correlations on the CPU in the caller's worker pool.
#[derive(Debug, Clone, Copy)]
pub struct CpuCorrelation {
    /// Maximum rows per block for each worker. Must be positive. The default is 128.
    pub block_rows: usize,
}

impl Default for CpuCorrelation {
    fn default() -> Self {
        Self { block_rows: 128 }
    }
}

/// Buffers one worker keeps from block to block.
struct Scratch {
    block: Mat<f32>,
    fisher: Mat<f32>,
    part: Mat<f32>,
    row: Vec<f32>,
}

impl CpuCorrelation {
    /// Runs `job` on each block of rows with its first row and its correlations.
    /// Column `i` of the matrix holds the correlations of row `first + i`.
    fn blocks<T, F>(
        &self,
        rows: &CorrelationRows<'_>,
        out: &mut [T],
        width: usize,
        job: F,
    ) -> Result<()>
    where
        T: Send,
        F: Fn(&mut Scratch, usize, &mut [T]) + Sync,
    {
        if self.block_rows == 0 {
            return Err(invalid("CPU correlation blocks need at least one row"));
        }
        let n = rows.rows();
        let t = rows.frames;
        let weighted = rows.weighted();
        let x = MatRef::from_column_major_slice(rows.values, t, n);
        let xw = MatRef::from_column_major_slice(weighted.as_deref().unwrap_or(rows.values), t, n);
        let size = self.block_rows.min(n);
        in_worker_pool(|| {
            out.par_chunks_mut(size * width).enumerate().for_each_init(
                || Scratch {
                    block: Mat::zeros(n, size),
                    fisher: Mat::zeros(0, 0),
                    part: Mat::zeros(0, 0),
                    row: vec![0.0; n],
                },
                |scratch, (c, chunk)| {
                    let first = c * size;
                    let count = chunk.len() / width;
                    matmul(
                        scratch.block.as_mut().submatrix_mut(0, 0, n, count),
                        Accum::Replace,
                        x.transpose(),
                        xw.subcols(first, count),
                        1.0,
                        Par::Seq,
                    );
                    for i in 0..count {
                        let a = first + i;
                        for (b, v) in scratch.block.col_mut(i).iter_mut().enumerate() {
                            *v = rows.correlation(*v, a, b);
                        }
                    }
                    job(scratch, first, chunk);
                },
            );
        })
    }
}

impl BlockCorrelation for CpuCorrelation {
    fn project(
        &mut self,
        rows: &CorrelationRows<'_>,
        projection: &Projection<'_>,
    ) -> Result<Vec<f64>> {
        let n = rows.validate()?;
        let width = projection.validate(n)?;
        let fisher = projection.fisher;
        let needs_fisher = projection
            .terms
            .iter()
            .any(|t| t.transform != Transform::Correlation);
        let mut out = vec![0f64; n * width];
        self.blocks(rows, &mut out, width, |scratch, first, chunk| {
            let count = chunk.len() / width;
            if needs_fisher {
                scratch.fisher.resize_with(n, count, |_, _| 0.0);
                for i in 0..count {
                    let a = first + i;
                    for b in 0..n {
                        scratch.fisher[(b, i)] = fisher.of(rows, scratch.block[(b, i)], a, b);
                    }
                }
            }
            let mut col0 = 0;
            for term in projection.terms {
                let p = term.columns;
                let w = MatRef::from_column_major_slice(term.matrix, n, p);
                let squared;
                let source = match term.transform {
                    Transform::Correlation => scratch.block.as_ref().submatrix(0, 0, n, count),
                    Transform::Fisher => scratch.fisher.as_ref(),
                    Transform::FisherSquared => {
                        squared = Mat::from_fn(n, count, |b, i| {
                            scratch.fisher[(b, i)] * scratch.fisher[(b, i)]
                        });
                        squared.as_ref()
                    }
                };
                scratch.part.resize_with(count, p, |_, _| 0.0);
                for c0 in (0..n).step_by(PRODUCT_COLUMNS) {
                    let len = PRODUCT_COLUMNS.min(n - c0);
                    matmul(
                        scratch.part.as_mut(),
                        Accum::Replace,
                        source.subrows(c0, len).transpose(),
                        w.subrows(c0, len),
                        1.0,
                        Par::Seq,
                    );
                    for i in 0..count {
                        let dst = &mut chunk[i * width + col0..i * width + col0 + p];
                        for (j, d) in dst.iter_mut().enumerate() {
                            *d += f64::from(scratch.part[(i, j)]);
                        }
                    }
                }
                col0 += p;
            }
        })?;
        Ok(out)
    }

    fn row_statistics(
        &mut self,
        rows: &CorrelationRows<'_>,
        statistics: &RowStatistics<'_>,
    ) -> Result<RowSummary> {
        let n = rows.validate()?;
        statistics.validate(n)?;
        let g = statistics.group_count;
        // One record per row: the cut, the count, the sum, the group counts and
        // the group sums.
        let mut records = vec![(0f32, 0u32, 0f64, vec![0u32; g], vec![0f64; g]); n];
        self.blocks(rows, &mut records, 1, |scratch, first, chunk| {
            for (i, record) in chunk.iter_mut().enumerate() {
                let a = first + i;
                let row = scratch.block.col_as_slice(i);
                let cut = match statistics.cut {
                    RowCut::Smallest(k) => {
                        scratch.row.copy_from_slice(row);
                        *scratch.row.select_nth_unstable_by(k - 1, f32::total_cmp).1
                    }
                    RowCut::AtLeast(v) => v,
                };
                let key = order_key(cut);
                let (mut count, mut sum) = (0i64, 0f64);
                let mut counts = vec![0i64; g];
                let mut sums = vec![0f64; g];
                let mut add = |b: usize, sign: i64| {
                    let v = row[b];
                    if order_key(v) >= key {
                        count += sign;
                        sum += sign as f64 * f64::from(v);
                        if g > 0 {
                            let mut mask = statistics.groups[b];
                            while mask != 0 {
                                let j = mask.trailing_zeros() as usize;
                                counts[j] += sign;
                                sums[j] += sign as f64 * f64::from(v);
                                mask &= mask - 1;
                            }
                        }
                    }
                };
                for b in 0..n {
                    add(b, 1);
                }
                if let Some(lists) = &statistics.exclude {
                    for &b in lists.of(a) {
                        add(b as usize, -1);
                    }
                }
                *record = (
                    cut,
                    count as u32,
                    sum,
                    counts.iter().map(|&c| c as u32).collect(),
                    sums,
                );
            }
        })?;
        let mut summary = RowSummary {
            cut: Vec::with_capacity(n),
            count: Vec::with_capacity(n),
            sum: Vec::with_capacity(n),
            group_count: g,
            group_counts: Vec::with_capacity(n * g),
            group_sums: Vec::with_capacity(n * g),
        };
        for (cut, count, sum, counts, sums) in records {
            summary.cut.push(cut);
            summary.count.push(count);
            summary.sum.push(sum);
            summary.group_counts.extend(counts);
            summary.group_sums.extend(sums);
        }
        Ok(summary)
    }

    fn masked_edges(
        &mut self,
        rows: &CorrelationRows<'_>,
        rule: EdgeRule,
        mask: Option<EdgeMask<'_>>,
    ) -> Result<SparseRows> {
        let n = rows.validate()?;
        rule.validate(n)?;
        if let Some(m) = mask {
            m.check(n, rule)?;
        }
        let mut kept: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
        self.blocks(rows, &mut kept, 1, |scratch, first, chunk| {
            for (i, list) in chunk.iter_mut().enumerate() {
                let a = first + i;
                let row = scratch.block.col_as_slice_mut(i);
                if let Some(m) = mask {
                    for &b in m.excluded.of(a) {
                        row[b as usize] = f32::NEG_INFINITY;
                    }
                    if m.marked[a] != 0 {
                        for (v, &flag) in row.iter_mut().zip(m.marked) {
                            if flag != 0 {
                                *v = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
                *list = row_edges(row, a, rule, &mut scratch.row);
            }
        })?;
        let mut sparse = SparseRows {
            offsets: Vec::with_capacity(n + 1),
            columns: Vec::with_capacity(kept.iter().map(Vec::len).sum()),
            values: Vec::new(),
        };
        sparse.values.reserve(sparse.columns.capacity());
        sparse.offsets.push(0);
        for list in kept {
            for (b, v) in list {
                sparse.columns.push(b);
                sparse.values.push(v);
            }
            sparse.offsets.push(sparse.columns.len());
        }
        sparse.check_edges()
    }
}

/// The edges of row `a` with correlations `row` under `rule` in column order.
fn row_edges(row: &[f32], a: usize, rule: EdgeRule, scratch: &mut Vec<f32>) -> Vec<(u32, f32)> {
    let off = |b: usize| b != a;
    match rule {
        EdgeRule::Largest(k) => {
            scratch.clear();
            scratch.extend(
                row.iter()
                    .enumerate()
                    .filter(|&(b, _)| off(b))
                    .map(|(_, &v)| v),
            );
            let rank = scratch.len() - k;
            let key = order_key(*scratch.select_nth_unstable_by(rank, f32::total_cmp).1);
            let above = row
                .iter()
                .enumerate()
                .filter(|&(b, &v)| off(b) && order_key(v) > key)
                .count();
            let mut ties = k - above;
            row.iter()
                .enumerate()
                .filter(|&(b, &v)| {
                    let kk = order_key(v);
                    if !off(b) || kk < key {
                        false
                    } else if kk > key {
                        true
                    } else if ties > 0 {
                        ties -= 1;
                        true
                    } else {
                        false
                    }
                })
                .map(|(b, &v)| (b as u32, v))
                .collect()
        }
        EdgeRule::AtLeast(limit) => {
            let key = order_key(limit);
            row.iter()
                .enumerate()
                .filter(|&(b, &v)| off(b) && order_key(v) >= key)
                .map(|(b, &v)| (b as u32, v))
                .collect()
        }
    }
}

/// Returns a key whose unsigned order is the total order of `f32::total_cmp`.
#[must_use]
pub(crate) fn order_key(v: f32) -> u32 {
    let u = v.to_bits();
    if u & 0x8000_0000 == 0 {
        u | 0x8000_0000
    } else {
        !u
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_capacity_can_exceed_the_row_count() {
        let rows = CorrelationRows {
            values: &[0.5, 0.5, -0.5, -0.5, -0.5, -0.5, 0.5, 0.5],
            frames: 4,
            weights: None,
            norms: None,
        };
        let mut cpu = CpuCorrelation {
            block_rows: usize::MAX,
        };
        let result = cpu.edges(&rows, EdgeRule::Largest(1)).unwrap();
        assert_eq!(result.columns, [1, 0]);
        assert_eq!(result.values, [-1.0, -1.0]);
    }

    #[test]
    fn order_keys_follow_total_order() {
        let values = [
            f32::NEG_INFINITY,
            -2.5,
            -0.0,
            0.0,
            1e-30,
            0.75,
            f32::INFINITY,
        ];
        for pair in values.windows(2) {
            assert!(order_key(pair[0]) < order_key(pair[1]), "{pair:?}");
        }
    }

    #[test]
    fn largest_edges_break_ties_by_column() {
        let row = [0.5, 1.0, 0.5, 0.2, 0.5];
        let mut scratch = Vec::new();
        let got = row_edges(&row, 1, EdgeRule::Largest(2), &mut scratch);
        assert_eq!(got, [(0, 0.5), (2, 0.5)]);
        let got = row_edges(&row, 1, EdgeRule::AtLeast(0.5), &mut scratch);
        assert_eq!(got, [(0, 0.5), (2, 0.5), (4, 0.5)]);
    }
}
