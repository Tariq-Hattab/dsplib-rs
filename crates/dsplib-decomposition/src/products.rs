// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Computes matrix products over time from planar samples in place.
//! The split into cache-sized jobs stays fixed across worker counts.

use faer::linalg::matmul::{matmul, triangular};
use faer::{Accum, Mat, MatMut, MatRef, Par};

use crate::{Planar, Result};
use dsplib_core::execution::workers::{in_worker_pool, job_frames, limited_join, split_reduce};
use dsplib_core::invalid;

/// Adds `left * rightᵀ` to the lower triangle of `target`.
pub fn add_lower_product(target: MatMut<'_, f64>, left: MatRef<'_, f64>, right: MatRef<'_, f64>) {
    triangular::matmul(
        target,
        triangular::BlockStructure::TriangularLower,
        Accum::Add,
        left,
        triangular::BlockStructure::Rectangular,
        right.transpose(),
        triangular::BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
}

/// Copies the lower triangle of `matrix` over its upper triangle.
pub fn mirror_lower(matrix: &mut Mat<f64>) {
    for column in 1..matrix.ncols() {
        for row in 0..column {
            matrix[(row, column)] = matrix[(column, row)];
        }
    }
}

/// Samples in time per job of a product that adds to a `rows` by `columns` sum.
/// Each job writes every entry of the sum, so a job holds at least four samples per side.
fn product_frames(rows: usize, columns: usize) -> usize {
    job_frames(rows + columns).max(4 * rows.max(columns))
}

fn add_matrices(mut left: Mat<f64>, right: Mat<f64>) -> Mat<f64> {
    left += &right;
    left
}

/// Runs `job(first column, part)` over parts of `output` on the caller's pool.
/// A part has at most `piece` columns.
///
/// # Errors
///
/// Returns [`crate::DspError::Kernel`] when no pool starts.
pub fn each_column_part<F>(output: MatMut<'_, f64>, piece: usize, job: F) -> Result<()>
where
    F: Fn(usize, MatMut<'_, f64>) + Sync,
{
    fn split<F>(output: MatMut<'_, f64>, first: usize, piece: usize, job: &F)
    where
        F: Fn(usize, MatMut<'_, f64>) + Sync,
    {
        if output.ncols() <= piece {
            job(first, output);
            return;
        }
        let middle = output.ncols().div_ceil(2 * piece) * piece;
        let (near, far) = output.split_at_col_mut(middle);
        limited_join(
            || split(near, first, piece, job),
            || split(far, first + middle, piece, job),
        );
    }
    in_worker_pool(|| split(output, 0, piece.max(1), &job))
}

/// Returns the mean of each row of `matrix`.
///
/// # Errors
///
/// Returns [`crate::DspError::Kernel`] when no pool starts.
pub fn row_means(matrix: MatRef<'_, f64>) -> Result<Vec<f64>> {
    let rows = matrix.nrows();
    let mut sums = split_reduce(
        0..matrix.ncols(),
        job_frames(rows),
        |range| {
            let mut sums = vec![0.0; rows];
            for column in range {
                for (sum, value) in sums.iter_mut().zip(matrix.col(column).iter()) {
                    *sum += value;
                }
            }
            sums
        },
        |mut left: Vec<f64>, right| {
            left.iter_mut().zip(&right).for_each(|(a, b)| *a += b);
            left
        },
    )?;
    sums.iter_mut()
        .for_each(|sum| *sum /= matrix.ncols() as f64);
    Ok(sums)
}

/// Returns `matrix` with `means` subtracted from its rows.
///
/// # Errors
///
/// Returns [`crate::DspError::Kernel`] when no pool starts.
pub fn centered_rows(matrix: MatRef<'_, f64>, means: &[f64]) -> Result<Mat<f64>> {
    let mut output = Mat::zeros(matrix.nrows(), matrix.ncols());
    each_column_part(
        output.as_mut(),
        job_frames(2 * matrix.nrows()),
        |first, mut part| {
            for column in 0..part.ncols() {
                for (row, mean) in means.iter().enumerate() {
                    part[(row, column)] = matrix[(row, first + column)] - mean;
                }
            }
        },
    )?;
    Ok(output)
}

/// Computes `x yᵀ` for matrices with one column per moment in time.
///
/// # Errors
///
/// Returns [`crate::DspError::Kernel`] when no pool starts.
pub fn column_product(x: MatRef<'_, f64>, y: MatRef<'_, f64>) -> Result<Mat<f64>> {
    time_product(x.transpose(), y.transpose())
}

/// Computes `x xᵀ` for a matrix with one column per moment in time.
///
/// # Errors
///
/// Returns [`crate::DspError::Kernel`] when no pool starts.
pub fn column_gram(x: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let rows = x.nrows();
    let mut gram = split_reduce(
        0..x.ncols(),
        product_frames(rows, rows),
        |range| {
            let part = x.subcols(range.start, range.len());
            let mut sum = Mat::zeros(rows, rows);
            add_lower_product(sum.as_mut(), part, part);
            sum
        },
        add_matrices,
    )?;
    mirror_lower(&mut gram);
    Ok(gram)
}

/// Computes [`column_gram`] of each of `matrices` in one pass over their columns.
/// The matrices share one shape. Each result has the bits of a separate [`column_gram`].
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the shapes differ, and
/// [`crate::DspError::Kernel`] when no pool starts.
pub fn column_grams(matrices: &[MatRef<'_, f64>]) -> Result<Vec<Mat<f64>>> {
    let Some(head) = matrices.first() else {
        return Ok(Vec::new());
    };
    let (rows, columns) = (head.nrows(), head.ncols());
    if matrices
        .iter()
        .any(|matrix| (matrix.nrows(), matrix.ncols()) != (rows, columns))
    {
        return Err(invalid("Gram matrices in one pass need one shape"));
    }
    let mut grams = split_reduce(
        0..columns,
        product_frames(rows, rows),
        |range| {
            matrices
                .iter()
                .map(|matrix| {
                    let mut sum = Mat::zeros(rows, rows);
                    let part = matrix.subcols(range.start, range.len());
                    add_lower_product(sum.as_mut(), part, part);
                    sum
                })
                .collect::<Vec<_>>()
        },
        |left, right| {
            left.into_iter()
                .zip(right)
                .map(|(a, b)| add_matrices(a, b))
                .collect()
        },
    )?;
    grams.iter_mut().for_each(mirror_lower);
    Ok(grams)
}

/// Computes `Σ x(t) x(t)ᵀ` over time, with one row and column per channel.
///
/// # Errors
///
/// Returns [`crate::DspError::Kernel`] when no pool starts.
pub fn channel_gram(series: Planar<'_>) -> Result<Mat<f64>> {
    let (channels, frames) = (series.channels(), series.frames());
    column_gram(MatRef::from_column_major_slice(series.samples(), frames, channels).transpose())
}

/// Computes `xᵀ y` for matrices with one row per moment in time.
///
/// # Errors
///
/// Returns [`crate::DspError::Kernel`] when no pool starts.
pub fn time_product(x: MatRef<'_, f64>, y: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let (rows, columns) = (x.ncols(), y.ncols());
    split_reduce(
        0..x.nrows(),
        product_frames(rows, columns),
        |range| {
            let mut sum = Mat::zeros(rows, columns);
            matmul(
                sum.as_mut(),
                Accum::Replace,
                x.subrows(range.start, range.len()).transpose(),
                y.subrows(range.start, range.len()),
                1.0,
                Par::Seq,
            );
            sum
        },
        add_matrices,
    )
}

/// Computes `left * right` for a small `left` and a `right` with many columns.
/// The columns are split among the workers.
///
/// # Errors
///
/// Returns [`crate::DspError::Kernel`] when no pool starts.
pub fn left_product(left: MatRef<'_, f64>, right: MatRef<'_, f64>) -> Result<Mat<f64>> {
    fn split(output: MatMut<'_, f64>, left: MatRef<'_, f64>, right: MatRef<'_, f64>, piece: usize) {
        if output.ncols() <= piece {
            matmul(output, Accum::Replace, left, right, 1.0, Par::Seq);
            return;
        }
        let middle = output.ncols() / 2;
        let (first, second) = output.split_at_col_mut(middle);
        let (near, far) = right.split_at_col(middle);
        limited_join(
            || split(first, left, near, piece),
            || split(second, left, far, piece),
        );
    }
    let mut output = Mat::zeros(left.nrows(), right.ncols());
    let piece = job_frames(left.nrows() + right.nrows());
    in_worker_pool(|| split(output.as_mut(), left, right, piece))?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PlanarBuf;

    fn wave(index: usize, channel: usize) -> f64 {
        ((index * (channel + 3)) as f64 * 0.013).sin() + channel as f64
    }

    #[test]
    fn the_products_equal_their_definitions() {
        let (channels, frames) = (5, 20_011);
        let samples: Vec<f64> = (0..channels)
            .flat_map(|channel| (0..frames).map(move |index| wave(index, channel)))
            .collect();
        let series = PlanarBuf::new(samples, channels).unwrap();
        let gram = channel_gram(series.view()).unwrap();
        let matrix = MatRef::from_column_major_slice(series.samples(), frames, channels);
        let plain = matrix.transpose() * matrix;
        let scale = plain[(0, 0)];
        let product = time_product(matrix, matrix).unwrap();
        let transposed = matrix.transpose().to_owned();
        let weights = Mat::from_fn(2, channels, |row, column| (row + 2 * column) as f64);
        let projected = left_product(weights.as_ref(), transposed.as_ref()).unwrap();
        let plain_projected = &weights * &transposed;
        for row in 0..channels {
            for column in 0..channels {
                assert!((gram[(row, column)] - plain[(row, column)]).abs() < 1e-9 * scale);
                assert!((product[(row, column)] - plain[(row, column)]).abs() < 1e-9 * scale);
            }
        }
        for frame in [0, 1, frames / 2, frames - 1] {
            for row in 0..2 {
                assert_eq!(projected[(row, frame)], plain_projected[(row, frame)]);
            }
        }
        let squared = Mat::from_fn(channels, frames, |row, column| {
            matrix[(column, row)] * matrix[(column, row)]
        });
        let grams = column_grams(&[matrix.transpose(), squared.as_ref()]).unwrap();
        let (first, second) = (&grams[0], &grams[1]);
        let alone = column_gram(squared.as_ref()).unwrap();
        for row in 0..channels {
            for column in 0..channels {
                assert_eq!(
                    first[(row, column)].to_bits(),
                    gram[(row, column)].to_bits()
                );
                assert_eq!(
                    second[(row, column)].to_bits(),
                    alone[(row, column)].to_bits()
                );
            }
        }
    }
}
