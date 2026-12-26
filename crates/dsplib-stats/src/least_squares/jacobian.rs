// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The residuals and their Jacobian by finite differences, a function or a complex step.
//! Adapted from SciPy 1.17.1 `optimize._lsq` (BSD-3-Clause).

use num_complex::Complex64;
use serde::{Deserialize, Serialize};

use super::dense::Dense;
#[cfg(doc)]
use super::fit::least_squares_with_jacobian;
use super::matrix::Jacobian;
#[cfg(doc)]
use super::options::LeastSquaresOptions;

/// How finite differences estimate the Jacobian.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum JacobianScheme {
    /// Forward differences, the default.
    #[default]
    TwoPoint,
    /// Central differences, one-sided next to a bound.
    ThreePoint,
}

/// The variables that can affect each residual, as in SciPy's `jac_sparsity`.
///
/// # Structure
///
/// A row represents one residual. A column represents one variable.
/// Columns that share no residuals can share a function evaluation.
///
/// The solver stores the listed entries in compressed sparse columns.
/// Both `trf` and `dogbox` use LSMR for this pattern.
///
/// Include every possible nonzero derivative, even when it vanishes at the
/// starting point. Missing entries count as exact zeros throughout the fit.
#[derive(Debug, Clone)]
pub struct JacobianSparsity {
    pub(super) residuals: usize,
    pub(super) offsets: Vec<usize>,
    pub(super) rows: Vec<usize>,
    groups: Vec<Vec<usize>>,
}

impl JacobianSparsity {
    /// Builds a finite-difference schedule from compressed sparse row (CSR) indices.
    ///
    /// Supply one more offset than the number of residuals. Row `i` uses
    /// `columns[offsets[i]..offsets[i + 1]]`. Column indices start at zero.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) for an empty dimension,
    /// decreasing offsets, an incomplete index range or an out-of-range column.
    /// Each row must list its columns in strictly increasing order.
    ///
    /// # Examples
    ///
    /// The first residual depends on both variables. The second depends only on the second variable.
    ///
    /// ```
    /// use dsplib_stats::least_squares::JacobianSparsity;
    ///
    /// let pattern = JacobianSparsity::from_csr(2, &[0, 2, 3], &[0, 1, 1])?;
    /// assert_eq!(pattern.group_count(), 2);
    /// # Ok::<(), dsplib_stats::DspError>(())
    /// ```
    pub fn from_csr(variables: usize, offsets: &[usize], columns: &[usize]) -> crate::Result<Self> {
        use dsplib_core::invalid;

        if variables == 0
            || offsets.len() < 2
            || offsets[0] != 0
            || offsets.last() != Some(&columns.len())
            || offsets.windows(2).any(|w| w[0] > w[1])
        {
            return Err(invalid("invalid Jacobian shape or row offsets"));
        }
        let residuals = offsets.len() - 1;
        let mut starts = Vec::new();
        starts
            .try_reserve_exact(variables.saturating_add(1))
            .map_err(|_| invalid("the Jacobian column count exceeds available memory"))?;
        starts.resize(variables + 1, 0usize);
        for range in offsets.windows(2) {
            let indices = &columns[range[0]..range[1]];
            if indices.windows(2).any(|w| w[0] >= w[1])
                || indices.last().is_some_and(|&c| c >= variables)
            {
                return Err(invalid(
                    "Jacobian column indices must increase within each row and fit the variable count",
                ));
            }
            for &column in indices {
                starts[column + 1] += 1;
            }
        }
        for i in 0..variables {
            starts[i + 1] += starts[i];
        }
        let mut rows = vec![0; columns.len()];
        let mut cursor = starts[..variables].to_vec();
        for (row, range) in offsets.windows(2).enumerate() {
            for &column in &columns[range[0]..range[1]] {
                rows[cursor[column]] = row;
                cursor[column] += 1;
            }
        }

        // Assign the first group unused by all the rows of this column.
        // Track each row's first gap so a wide row can skip its occupied prefix.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut first_gap = vec![0; residuals];
        let mut occupied = std::collections::HashSet::new();
        for (column, range) in starts.windows(2).enumerate() {
            let indices = &rows[range[0]..range[1]];
            let Some(mut group) = indices.iter().map(|&r| first_gap[r]).max() else {
                continue;
            };
            while indices.iter().any(|&r| occupied.contains(&(r, group))) {
                group += 1;
            }
            if group == groups.len() {
                groups.push(Vec::new());
            }
            groups[group].push(column);
            for &r in indices {
                if first_gap[r] == group {
                    first_gap[r] += 1;
                    while occupied.remove(&(r, first_gap[r])) {
                        first_gap[r] += 1;
                    }
                } else {
                    occupied.insert((r, group));
                }
            }
        }
        Ok(Self {
            residuals,
            offsets: starts,
            rows,
            groups,
        })
    }

    /// Returns the number of residual evaluations per two-point Jacobian.
    /// Three-point differences take twice as many. Both counts exclude the base point.
    #[must_use]
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    pub(super) fn matches(&self, rows: usize, columns: usize) -> bool {
        self.residuals == rows && self.offsets.len() - 1 == columns
    }
}

/// Where [`least_squares_with_jacobian`] takes the Jacobian from.
#[non_exhaustive]
pub enum JacobianSource<'a> {
    /// Finite differences of the residuals by [`LeastSquaresOptions::jacobian`].
    FiniteDifference,
    /// Group independent columns and solve with LSMR in `trf` or `dogbox`.
    SparseFiniteDifference(&'a JacobianSparsity),
    /// A function that writes the derivative of each residual by each variable, row by
    /// row. The entry of residual `i` and variable `j` is at `i * n + j`.
    Analytic(&'a mut dyn FnMut(&[f64], &mut [f64])),
    /// Complex-step differentiation. The function writes the residuals at a complex
    /// point, whose imaginary parts give the derivative. The bounds do not limit the step.
    ComplexStep(&'a mut dyn FnMut(&[Complex64], &mut [Complex64])),
}

impl std::fmt::Debug for JacobianSource<'_> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::FiniteDifference => "FiniteDifference",
            Self::SparseFiniteDifference(_) => "SparseFiniteDifference",
            Self::Analytic(_) => "Analytic",
            Self::ComplexStep(_) => "ComplexStep",
        })
    }
}

/// Square root of machine epsilon, the relative forward-difference step.
const DIFF_STEP: f64 = 1.490_116_119_384_765_6e-8;

/// The residual function, bounds and source of the Jacobian.
pub(super) struct Problem<'a, 's, F> {
    pub(super) fun: F,
    pub(super) source: JacobianSource<'s>,
    pub(super) m: usize,
    pub(super) lb: &'a [f64],
    pub(super) ub: &'a [f64],
    pub(super) scheme: JacobianScheme,
    pub(super) diff_step: Option<f64>,
}

impl<'s, F: FnMut(&[f64], &mut [f64])> Problem<'_, 's, F> {
    pub(super) fn jacobian(&mut self, x: &[f64], f0: &[f64]) -> Result<Jacobian<'s>, &'static str> {
        if let JacobianSource::SparseFiniteDifference(pattern) = self.source {
            let values = self.sparse_differences(pattern, x, f0);
            if !dsplib_core::all_finite(&values) {
                return Err("nonfinite Jacobian");
            }
            Ok(Jacobian::Sparse { pattern, values })
        } else {
            self.dense_jacobian(x, f0).map(Jacobian::Dense)
        }
    }

    pub(super) fn dense_jacobian(&mut self, x: &[f64], f0: &[f64]) -> Result<Dense, &'static str> {
        let mut values = Vec::with_capacity(self.m * x.len());
        self.jacobian_into(x, f0, &mut values);
        if !dsplib_core::all_finite(&values) {
            return Err("nonfinite Jacobian");
        }
        Ok(Dense {
            rows: self.m,
            cols: x.len(),
            values,
        })
    }

    /// Writes derivatives in column-major order into the solver's storage.
    pub(super) fn jacobian_into(&mut self, x: &[f64], f0: &[f64], values: &mut impl Extend<f64>) {
        let (m, n) = (self.m, x.len());
        let steps: Vec<f64> = match self.source {
            JacobianSource::ComplexStep(_) => {
                x.iter().map(|value| self.absolute_step(*value)).collect()
            }
            _ => Vec::new(),
        };
        match &mut self.source {
            JacobianSource::FiniteDifference => self.finite_differences(x, f0, values),
            JacobianSource::SparseFiniteDifference(_) => {
                unreachable!("sparse derivatives use compressed columns")
            }
            JacobianSource::Analytic(jacobian) => {
                let mut rows = vec![0.0; m * n];
                jacobian(x, &mut rows);
                for col in 0..n {
                    values.extend(rows.chunks_exact(n).map(|row| row[col]));
                }
            }
            JacobianSource::ComplexStep(fun) => {
                let mut point: Vec<Complex64> =
                    x.iter().map(|value| Complex64::new(*value, 0.0)).collect();
                let mut out = vec![Complex64::new(0.0, 0.0); m];
                for (index, step) in steps.iter().enumerate() {
                    point[index].im = *step;
                    fun(&point, &mut out);
                    values.extend(out.iter().map(|value| value.im / step));
                    point[index].im = 0.0;
                }
            }
        }
    }

    pub(super) fn residuals(&mut self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.m];
        (self.fun)(x, &mut out);
        out
    }

    /// Scales the current value by `diff_step`. If the step is absent or too small to change
    /// the value, use the scheme's relative step times `max(1, |x|)` with the sign of `x`.
    fn absolute_step(&self, value: f64) -> f64 {
        let sign = if value >= 0.0 { 1.0 } else { -1.0 };
        let relative = match (&self.source, self.scheme) {
            (JacobianSource::ComplexStep(_), _) | (_, JacobianScheme::TwoPoint) => DIFF_STEP,
            (_, JacobianScheme::ThreePoint) => f64::EPSILON.powf(1.0 / 3.0),
        };
        let default = relative * sign * value.abs().max(1.0);
        match self.diff_step {
            Some(fraction) => {
                let step = fraction * sign * value.abs();
                if (value + step) - value == 0.0 {
                    default
                } else {
                    step
                }
            }
            None => default,
        }
    }

    fn stencil(&self, i: usize, value: f64) -> Stencil {
        let step = self.absolute_step(value);
        if self.scheme == JacobianScheme::TwoPoint {
            let h = one_sided_step(value, step, self.lb[i], self.ub[i]);
            return Stencil::Forward(value + h);
        }
        let (h, one_sided) = two_sided_step(step.abs(), value - self.lb[i], self.ub[i] - value);
        if one_sided {
            Stencil::OneSided(value + h, value + 2.0 * h)
        } else {
            Stencil::Centered(value - h, value + h)
        }
    }

    fn finite_differences(&mut self, x: &[f64], f0: &[f64], values: &mut impl Extend<f64>) {
        let mut moved = x.to_vec();
        for (index, &value) in x.iter().enumerate() {
            let step = self.stencil(index, value);
            moved[index] = step.first();
            let f1 = self.residuals(&moved);
            let f2 = step.second().map(|second| {
                moved[index] = second;
                self.residuals(&moved)
            });
            values.extend(
                (0..self.m).map(|r| {
                    step.derivative(value, f0[r], f1[r], f2.as_ref().map_or(0.0, |f| f[r]))
                }),
            );
            moved[index] = value;
        }
    }

    fn sparse_differences(
        &mut self,
        pattern: &JacobianSparsity,
        x: &[f64],
        f0: &[f64],
    ) -> Vec<f64> {
        let mut values = vec![0.0; pattern.rows.len()];
        let steps: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, &v)| self.stencil(i, v))
            .collect();
        let mut point = x.to_vec();
        let mut f1 = vec![0.0; self.m];
        let mut f2 = vec![0.0; self.m];
        for group in &pattern.groups {
            for &i in group {
                point[i] = steps[i].first();
            }
            (self.fun)(&point, &mut f1);
            if self.scheme == JacobianScheme::ThreePoint {
                for &i in group {
                    if let Some(value) = steps[i].second() {
                        point[i] = value;
                    }
                }
                (self.fun)(&point, &mut f2);
            }
            for &i in group {
                point[i] = x[i];
                let range = pattern.offsets[i]..pattern.offsets[i + 1];
                for (v, &r) in values[range.clone()].iter_mut().zip(&pattern.rows[range]) {
                    *v = steps[i].derivative(x[i], f0[r], f1[r], f2[r]);
                }
            }
        }
        values
    }
}

/// Evaluation points after rounding and adjustment to the variable's bounds.
#[derive(Clone, Copy)]
enum Stencil {
    Forward(f64),
    OneSided(f64, f64),
    Centered(f64, f64),
}

impl Stencil {
    fn first(self) -> f64 {
        match self {
            Self::Forward(a) | Self::OneSided(a, _) | Self::Centered(a, _) => a,
        }
    }

    fn second(self) -> Option<f64> {
        match self {
            Self::Forward(_) => None,
            Self::OneSided(_, b) | Self::Centered(_, b) => Some(b),
        }
    }

    fn derivative(self, x: f64, base: f64, first: f64, second: f64) -> f64 {
        match self {
            Self::Forward(a) => (first - base) / (a - x),
            // Rounding in 3 * base can give a spurious slope for a constant residual.
            Self::OneSided(_, b) if base == first && base == second && b != x => 0.0,
            Self::OneSided(_, b) => (-3.0 * base + 4.0 * first - second) / (b - x),
            Self::Centered(a, b) => (second - first) / (b - a),
        }
    }
}

/// Returns the one-sided step, reversed or shortened to stay inside the bounds.
fn one_sided_step(value: f64, h: f64, low: f64, high: f64) -> f64 {
    let (lower_dist, upper_dist) = (value - low, high - value);
    let fitting = h.abs() <= lower_dist.max(upper_dist);
    let violated = value + h < low || value + h > high;
    if violated && fitting {
        -h
    } else if !fitting {
        if upper_dist >= lower_dist {
            upper_dist
        } else {
            -lower_dist
        }
    } else {
        h
    }
}

/// Returns the two-sided step, and whether both points lie on one side.
fn two_sided_step(h: f64, lower_dist: f64, upper_dist: f64) -> (f64, bool) {
    if lower_dist >= h && upper_dist >= h {
        return (h, false);
    }
    let adjusted = if upper_dist >= lower_dist {
        h.min(0.5 * upper_dist)
    } else {
        -h.min(0.5 * lower_dist)
    };
    let nearest = upper_dist.min(lower_dist);
    if adjusted.abs() <= nearest {
        (nearest, false)
    } else {
        (adjusted, true)
    }
}
