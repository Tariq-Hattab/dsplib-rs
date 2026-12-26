// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The largest eigenvalues of a symmetric tridiagonal matrix and their eigenvectors. It bisects
//! as LAPACK's `dstebz` does and iterates as its `dstein` does.

use crate::{DspError, Result};

/// How many eigenvalues of a symmetric tridiagonal lie below `shift`: the
/// number of negative pivots of `T - shift I` (Sylvester's law of inertia).
/// A pivot with a magnitude below `floor` becomes `-floor`.
fn count_below(diagonal: &[f64], subdiagonal: &[f64], shift: f64, floor: f64) -> usize {
    let mut below = 0;
    let mut pivot = diagonal[0] - shift;
    if pivot.abs() < floor {
        pivot = -floor;
    }
    if pivot < 0.0 {
        below += 1;
    }
    for (value, coupling) in diagonal[1..].iter().zip(subdiagonal) {
        pivot = value - shift - coupling * coupling / pivot;
        if pivot.abs() < floor {
            pivot = -floor;
        }
        if pivot < 0.0 {
            below += 1;
        }
    }
    below
}

/// The `count` largest eigenvalues of a symmetric tridiagonal, descending, by
/// Sturm-sequence bisection to full precision. Each eigenvalue takes at most
/// `steps` halvings, and each halving takes O(n) operations.
pub(super) fn largest_tridiagonal_eigenvalues(
    diagonal: &[f64],
    subdiagonal: &[f64],
    count: usize,
    steps: usize,
) -> Result<Vec<f64>> {
    let length = diagonal.len();
    // Gershgorin's discs bound every eigenvalue.
    let radius = |index: usize| {
        let before = if index > 0 {
            subdiagonal[index - 1].abs()
        } else {
            0.0
        };
        let after = if index + 1 < length {
            subdiagonal[index].abs()
        } else {
            0.0
        };
        before + after
    };
    let mut lowest = f64::INFINITY;
    let mut highest = f64::NEG_INFINITY;
    for (index, value) in diagonal.iter().enumerate() {
        lowest = lowest.min(value - radius(index));
        highest = highest.max(value + radius(index));
    }
    let largest_coupling = subdiagonal.iter().fold(1.0_f64, |m, v| m.max(v * v));
    let floor = f64::MIN_POSITIVE * largest_coupling;
    let mut eigenvalues = Vec::with_capacity(count);
    for order in 0..count {
        // Ascending position of the wanted eigenvalue.
        let target = length - 1 - order;
        let (mut low, mut high) = (lowest, highest);
        for _ in 0..steps {
            let width = high - low;
            if width <= 2.0 * f64::EPSILON * low.abs().max(high.abs()) + floor {
                break;
            }
            let middle = low + 0.5 * width;
            if middle <= low || middle >= high {
                break;
            }
            if count_below(diagonal, subdiagonal, middle, floor) <= target {
                low = middle;
            } else {
                high = middle;
            }
        }
        eigenvalues.push(0.5 * (low + high));
    }
    if !eigenvalues.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("Slepian eigenvalues"));
    }
    Ok(eigenvalues)
}

/// A tridiagonal matrix factorized as `P L U`, ready to solve against.
///
/// Partial pivoting adds a second superdiagonal, `second`. Inverse iteration shifts
/// by an eigenvalue, and pivoting prevents a zero divisor in that case.
struct Factorization {
    lower: Vec<f64>,
    pivot: Vec<f64>,
    upper: Vec<f64>,
    second: Vec<f64>,
    swapped: Vec<bool>,
}

impl Factorization {
    /// Factorizes `tridiagonal - shift * I`.
    ///
    /// The shift is an eigenvalue, so a pivot can be zero. It becomes the smallest
    /// usable divisor, and the solve returns a large vector along the eigenvector.
    fn new(diagonal: &[f64], subdiagonal: &[f64], shift: f64) -> Self {
        let length = diagonal.len();
        let scale = diagonal
            .iter()
            .chain(subdiagonal)
            .fold(0.0_f64, |worst, value| worst.max(value.abs()));
        let tiny = f64::EPSILON * scale.max(1.0);

        let mut lower = vec![0.0_f64; length.saturating_sub(1)];
        let mut pivot: Vec<f64> = diagonal.iter().map(|value| value - shift).collect();
        let mut upper = subdiagonal.to_vec();
        let mut second = vec![0.0_f64; length.saturating_sub(2)];
        let mut swapped = vec![false; length.saturating_sub(1)];

        for index in 0..length.saturating_sub(1) {
            let below = subdiagonal[index];
            if below == 0.0 || pivot[index].abs() >= below.abs() {
                if pivot[index] != 0.0 {
                    let factor = below / pivot[index];
                    lower[index] = factor;
                    pivot[index + 1] -= factor * upper[index];
                }
            } else {
                // The row below has the larger entry and becomes the pivot row.
                swapped[index] = true;
                let factor = pivot[index] / below;
                pivot[index] = below;
                lower[index] = factor;
                let carried = upper[index];
                upper[index] = pivot[index + 1];
                pivot[index + 1] = carried - factor * pivot[index + 1];
                if index + 2 < length {
                    second[index] = upper[index + 1];
                    upper[index + 1] *= -factor;
                }
            }
        }
        for value in &mut pivot {
            if value.abs() < tiny {
                *value = if *value < 0.0 { -tiny } else { tiny };
            }
        }
        Self {
            lower,
            pivot,
            upper,
            second,
            swapped,
        }
    }

    /// Solves in place.
    fn solve(&self, vector: &mut [f64]) {
        let length = vector.len();
        for index in 0..length.saturating_sub(1) {
            if self.swapped[index] {
                let carried = vector[index] - self.lower[index] * vector[index + 1];
                vector[index] = vector[index + 1];
                vector[index + 1] = carried;
            } else {
                vector[index + 1] -= self.lower[index] * vector[index];
            }
        }
        vector[length - 1] /= self.pivot[length - 1];
        if length > 1 {
            vector[length - 2] = (vector[length - 2] - self.upper[length - 2] * vector[length - 1])
                / self.pivot[length - 2];
        }
        for index in (0..length.saturating_sub(2)).rev() {
            vector[index] = (vector[index]
                - self.upper[index] * vector[index + 1]
                - self.second[index] * vector[index + 2])
                / self.pivot[index];
        }
    }
}

/// The unit eigenvector belonging to `eigenvalue`, by inverse iteration.
///
/// The start is fixed, so results repeat. Each of at most `passes` passes is
/// orthogonalized again against `previous`, the eigenvectors already found, laid end to end.
pub(super) fn inverse_iteration(
    diagonal: &[f64],
    subdiagonal: &[f64],
    eigenvalue: f64,
    previous: &[f64],
    vector: &mut [f64],
    passes: usize,
) -> Result<()> {
    let length = vector.len();
    let factorization = Factorization::new(diagonal, subdiagonal, eigenvalue);

    // A deterministic start with energy spread across the whole vector, so
    // that it overlaps every eigenvector.
    let mut state = 0x9E3779B97F4A7C15_u64;
    for value in vector.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *value = (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5;
    }

    let scale = diagonal
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()))
        .max(1.0);
    // Converged when the residual is at rounding level for the matrix.
    // One more solve then polishes the vector.
    let tolerance = 16.0 * length as f64 * f64::EPSILON * scale;
    let mut polished = false;
    for _ in 0..passes {
        factorization.solve(vector);
        for earlier in previous.chunks_exact(length) {
            let projection: f64 = vector
                .iter()
                .zip(earlier.iter())
                .map(|(value, other)| value * other)
                .sum();
            for (value, other) in vector.iter_mut().zip(earlier.iter()) {
                *value -= projection * other;
            }
        }
        let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(DspError::NonFinite("Slepian inverse iteration"));
        }
        for value in vector.iter_mut() {
            *value /= norm;
        }

        if polished {
            return Ok(());
        }
        let mut residual = 0.0_f64;
        for index in 0..length {
            let mut row = (diagonal[index] - eigenvalue) * vector[index];
            if index > 0 {
                row += subdiagonal[index - 1] * vector[index - 1];
            }
            if index + 1 < length {
                row += subdiagonal[index] * vector[index + 1];
            }
            residual += row * row;
        }
        polished = residual.sqrt() <= tolerance;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dpss::sequences::dpss;

    #[test]
    fn inverse_iteration_agrees_with_a_complete_decomposition() {
        // Inverse iteration depends on the eigenvalue separation, so it is
        // checked against faer decomposing the same tridiagonal completely.
        use dyn_stack::{MemBuffer, MemStack};
        use faer::diag::{DiagMut, DiagRef};
        use faer::linalg::evd::{
            ComputeEigenvectors, self_adjoint_evd_scratch, tridiagonal_self_adjoint_evd,
        };
        use faer::{Mat, Par, Spec};

        for (length, time_bandwidth, count) in [(64, 3.0, 5), (129, 3.5, 6), (256, 4.0, 8)] {
            let half_bandwidth = time_bandwidth / length as f64;
            let center = (length as f64 - 1.0) / 2.0;
            let cosine = (2.0 * std::f64::consts::PI * half_bandwidth).cos();
            let diagonal: Vec<f64> = (0..length)
                .map(|index| {
                    let offset = center - index as f64;
                    offset * offset * cosine
                })
                .collect();
            let subdiagonal: Vec<f64> = (1..length)
                .map(|index| index as f64 * (length - index) as f64 / 2.0)
                .collect();

            let mut eigenvalues = vec![0.0_f64; length];
            let mut eigenvectors = Mat::<f64>::zeros(length, length);
            let params = Spec::default();
            let mut buffer = MemBuffer::new(self_adjoint_evd_scratch::<f64>(
                length,
                ComputeEigenvectors::Yes,
                Par::Seq,
                params,
            ));
            tridiagonal_self_adjoint_evd(
                DiagRef::from_slice(&diagonal),
                DiagRef::from_slice(&subdiagonal),
                DiagMut::from_slice_mut(&mut eigenvalues),
                Some(eigenvectors.as_mut()),
                Par::Seq,
                MemStack::new(&mut buffer),
                params,
            )
            .unwrap();

            // Bisection finds the same largest eigenvalues the complete
            // decomposition does.
            let bisected =
                largest_tridiagonal_eigenvalues(&diagonal, &subdiagonal, count, 256).unwrap();
            for (order, value) in bisected.iter().enumerate() {
                let reference = eigenvalues[length - 1 - order];
                assert!(
                    (value - reference).abs() <= 1e-12 * reference.abs().max(1.0),
                    "eigenvalue {order} at length {length}: {value} against {reference}"
                );
            }

            let set = dpss(length, time_bandwidth, count).unwrap();
            let mut worst = 0.0_f64;
            for (order, taper) in set.tapers().enumerate() {
                let column = length - 1 - order;
                let reference: Vec<f64> = (0..length)
                    .map(|row| *eigenvectors.get(row, column))
                    .collect();
                // An eigenvector is defined up to sign, so compare against
                // whichever orientation the complete decomposition chose.
                let dot: f64 = taper.iter().zip(&reference).map(|(a, b)| a * b).sum();
                let sign = if dot < 0.0 { -1.0 } else { 1.0 };
                for (mine, theirs) in taper.iter().zip(&reference) {
                    worst = worst.max((mine - sign * theirs).abs());
                }
            }
            assert!(
                worst < 1e-9,
                "at length {length} the two decompositions differed by {worst}"
            );
        }
    }
}
