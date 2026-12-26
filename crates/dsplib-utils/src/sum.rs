// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compensated and pairwise summation.

/// Returns the pairwise sum of `values`, in blocks of 8192 added in turn.
///
/// The bits equal those of NumPy's `sum` on a contiguous array.
#[must_use]
pub fn blocked_pairwise_sum(values: &[f64]) -> f64 {
    values
        .chunks(8192)
        .fold(0.0, |sum, block| sum + pairwise_sum(block))
}

/// Returns the [`blocked_pairwise_sum`] of `map` applied to each value.
///
/// The blocks run on the caller's pool and still add in turn. The result has the same bits as
/// `blocked_pairwise_sum` of the mapped values.
///
/// # Errors
///
/// Returns [`DspError::Kernel`](crate::DspError::Kernel) when no pool starts.
pub fn blocked_pairwise_sum_mapped<F>(values: &[f64], map: F) -> crate::Result<f64>
where
    F: Fn(f64) -> f64 + Sync,
{
    let blocks: Vec<&[f64]> = values.chunks(8192).collect();
    let sums = dsplib_core::map_parallel(&blocks, |block| -> crate::Result<f64> {
        let mapped: Vec<f64> = block.iter().map(|&value| map(value)).collect();
        Ok(pairwise_sum(&mapped))
    })?;
    Ok(sums.into_iter().fold(0.0, |sum, block| sum + block))
}

/// Returns the pairwise sum of one block.
fn pairwise_sum(values: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    let n = values.len();
    if n < 8 {
        return values.iter().fold(0.0, |sum, value| sum + value);
    }
    if n <= BLOCK {
        let mut partial = [0.0; 8];
        partial.copy_from_slice(&values[..8]);
        let (chunks, tail) = values[8..].as_chunks::<8>();
        for chunk in chunks {
            for (sum, value) in partial.iter_mut().zip(chunk) {
                *sum += value;
            }
        }
        let mut sum = ((partial[0] + partial[1]) + (partial[2] + partial[3]))
            + ((partial[4] + partial[5]) + (partial[6] + partial[7]));
        for value in tail {
            sum += value;
        }
        return sum;
    }
    let half = n / 2;
    let half = half - half % 8;
    pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
}

/// Compensated summation.
///
/// Keeps the rounding error of the sum. The linear fit adds `index * value`
/// terms that cancel about the center, with indices in the millions.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sum {
    total: f64,
    correction: f64,
}

impl Sum {
    /// Adds `value` to the sum.
    pub fn add(&mut self, value: f64) {
        let sum = self.total + value;
        self.correction += if self.total.abs() >= value.abs() {
            (self.total - sum) + value
        } else {
            (value - sum) + self.total
        };
        self.total = sum;
    }

    /// Returns the compensated total.
    #[must_use]
    pub fn value(self) -> f64 {
        self.total + self.correction
    }
}
