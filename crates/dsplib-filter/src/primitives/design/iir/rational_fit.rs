// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Fits `B(z) / A(z)` by Prony's method (Parks and Burrus, Digital Filter Design,
//! Wiley, 1987, §7.5) or the Steiglitz-McBride iteration (IEEE Transactions
//! on Automatic Control 10, 1965, pp. 461–464).

use faer::Mat;
use serde::{Deserialize, Serialize};

use crate::primitives::apply::lfilter::lfilter;
use crate::{DspError, Result};
use dsplib_core::invalid;

/// A transfer function `B(z) / A(z)`, as [`lfilter`] takes it.
#[derive(Debug, Clone, PartialEq)]
pub struct RationalFit {
    /// The numerator `b`: one coefficient more than its order.
    pub numerator: Vec<f64>,
    /// The denominator `a`: one coefficient more than its order, the first 1.
    pub denominator: Vec<f64>,
}

/// The denominator the first Steiglitz-McBride pass filters by.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SteiglitzMcBrideStart {
    /// `[1]`: the first pass is the plain equation-error fit.
    #[default]
    Unit,
    /// The denominator of [`prony`] on the output with a numerator of order
    /// zero.
    Prony,
    /// This denominator. Its first coefficient must not be zero.
    Given(Vec<f64>),
}

/// The settings of [`steiglitz_mcbride`]. The default is five passes from
/// [`SteiglitzMcBrideStart::Unit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct SteiglitzMcBrideOptions {
    /// The number of prefiltered least-squares passes. One or more.
    pub iterations: usize,
    /// The denominator the first pass filters by.
    pub start: SteiglitzMcBrideStart,
}

impl Default for SteiglitzMcBrideOptions {
    fn default() -> Self {
        Self {
            iterations: 5,
            start: SteiglitzMcBrideStart::Unit,
        }
    }
}

/// Solves `design * x = target` by least squares. If the columns are dependent, choose the
/// solution with the smallest norm.
fn least_squares(design: &Mat<f64>, target: &[f64]) -> Result<Vec<f64>> {
    let svd = design
        .thin_svd()
        .map_err(|error| DspError::Kernel(format!("rational fit SVD failed: {error:?}")))?;
    let values: Vec<f64> = svd.S().column_vector().iter().copied().collect();
    let (u, v) = (svd.U(), svd.V());
    // Discard singular values below the rounding threshold set by the largest singular value and
    // the matrix dimensions.
    let floor = f64::EPSILON
        * design.nrows().max(design.ncols()) as f64
        * values.iter().copied().fold(0.0_f64, f64::max);
    let mut solution = vec![0.0; design.ncols()];
    for (index, value) in values.iter().enumerate() {
        if *value <= floor {
            continue;
        }
        let projection: f64 = target
            .iter()
            .enumerate()
            .map(|(row, sample)| u[(row, index)] * sample)
            .sum();
        let weight = projection / value;
        for (column, slot) in solution.iter_mut().enumerate() {
            *slot += v[(column, index)] * weight;
        }
    }
    if solution.iter().all(|value| value.is_finite()) {
        Ok(solution)
    } else {
        Err(DspError::NonFinite("rational fit coefficients"))
    }
}

/// Fits a transfer function to an impulse response by Prony's method.
///
/// The response matches the first `numerator_order + 1` samples exactly and fits the later
/// samples by least squares (Parks and Burrus, 1987, section 7.5).
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the response has fewer than
/// `numerator_order + 1` samples, or, with a denominator order above zero,
/// fewer than `numerator_order + 2`. Returns [`DspError::NonFinite`] when a
/// sample or a coefficient is NaN or infinite, and [`DspError::Kernel`] when
/// the SVD fails.
///
/// # Examples
///
/// ```
/// // The impulse response of 1 / (1 - 0.5 z^-1).
/// let response = [1.0, 0.5, 0.25, 0.125, 0.0625];
/// let fit = dsplib_filter::prony(&response, 0, 1)?;
/// assert!((fit.numerator[0] - 1.0).abs() < 1e-12);
/// assert!((fit.denominator[1] + 0.5).abs() < 1e-12);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn prony(
    impulse_response: &[f64],
    numerator_order: usize,
    denominator_order: usize,
) -> Result<RationalFit> {
    let needed = numerator_order + 1 + usize::from(denominator_order > 0);
    if impulse_response.len() < needed {
        return Err(invalid(format!(
            "Prony's method needs at least {needed} samples for these orders, not {}",
            impulse_response.len()
        )));
    }
    if !impulse_response.iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("Prony impulse response"));
    }
    // Entry (row, column) of the convolution matrix of the response.
    let at = |row: usize, column: usize| {
        if row >= column {
            impulse_response[row - column]
        } else {
            0.0
        }
    };
    let mut denominator = vec![1.0];
    if denominator_order > 0 {
        let first = numerator_order + 1;
        let rows = impulse_response.len() - first;
        let design = Mat::from_fn(rows, denominator_order, |row, column| {
            at(first + row, column + 1)
        });
        let target: Vec<f64> = impulse_response[first..]
            .iter()
            .map(|value| -value)
            .collect();
        denominator.extend(least_squares(&design, &target)?);
    }
    let numerator = (0..=numerator_order)
        .map(|row| {
            denominator
                .iter()
                .enumerate()
                .map(|(column, coefficient)| at(row, column) * coefficient)
                .sum()
        })
        .collect();
    Ok(RationalFit {
        numerator,
        denominator,
    })
}

/// Fits a transfer function whose response to `input` approximates `output` in least
/// squares, by the Steiglitz-McBride iteration (1965).
///
/// Without `input`, the input is a unit impulse and `output` an impulse response.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `output` is empty, when `input` has
/// another length, when `options.iterations` is zero, when a given start is
/// empty or begins with zero, or when [`prony`] rejects `output` for a
/// [`SteiglitzMcBrideStart::Prony`] start. Returns [`DspError::NonFinite`] when a
/// sample or a coefficient is NaN or infinite, and [`DspError::Kernel`] when an SVD
/// fails.
///
/// # Examples
///
/// ```
/// use dsplib_filter::{SteiglitzMcBrideOptions, steiglitz_mcbride};
/// // The impulse response of (1 + 0.5 z^-1) / (1 - 0.5 z^-1).
/// let response = [1.0, 1.0, 0.5, 0.25, 0.125, 0.0625];
/// let fit = steiglitz_mcbride(&response, None, 1, 1, &SteiglitzMcBrideOptions::default())?;
/// assert!((fit.numerator[1] - 0.5).abs() < 1e-12);
/// assert!((fit.denominator[1] + 0.5).abs() < 1e-12);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn steiglitz_mcbride(
    output: &[f64],
    input: Option<&[f64]>,
    numerator_order: usize,
    denominator_order: usize,
    options: &SteiglitzMcBrideOptions,
) -> Result<RationalFit> {
    let count = output.len();
    if count == 0 {
        return Err(invalid("a Steiglitz-McBride fit needs at least one sample"));
    }
    if input.is_some_and(|input| input.len() != count) {
        return Err(invalid(
            "the input and the output of a Steiglitz-McBride fit need one length",
        ));
    }
    if options.iterations == 0 {
        return Err(invalid("a Steiglitz-McBride fit needs at least one pass"));
    }
    if !output
        .iter()
        .chain(input.unwrap_or_default())
        .all(|value| value.is_finite())
    {
        return Err(DspError::NonFinite("Steiglitz-McBride samples"));
    }
    let impulse;
    let input = match input {
        Some(input) => input,
        None => {
            let mut unit = vec![0.0; count];
            unit[0] = 1.0;
            impulse = unit;
            &impulse
        }
    };
    let mut denominator = match &options.start {
        SteiglitzMcBrideStart::Unit => vec![1.0],
        SteiglitzMcBrideStart::Prony => prony(output, 0, denominator_order)?.denominator,
        SteiglitzMcBrideStart::Given(start) => {
            if start.first().is_none_or(|first| *first == 0.0) {
                return Err(invalid(
                    "a given start denominator needs a first coefficient other than zero",
                ));
            }
            if !start.iter().all(|value| value.is_finite()) {
                return Err(DspError::NonFinite("Steiglitz-McBride start"));
            }
            start.clone()
        }
    };
    let mut numerator = Vec::new();
    for _ in 0..options.iterations {
        let filtered_output = lfilter(&[1.0], &denominator, output, None)?.output;
        let filtered_input = lfilter(&[1.0], &denominator, input, None)?.output;
        // Columns: the filtered output at lags 1 to the denominator order,
        // negated, then the filtered input at lags 0 to the numerator order.
        let design = Mat::from_fn(
            count,
            denominator_order + numerator_order + 1,
            |row, column| {
                if column < denominator_order {
                    let lag = column + 1;
                    if row >= lag {
                        -filtered_output[row - lag]
                    } else {
                        0.0
                    }
                } else {
                    let lag = column - denominator_order;
                    if row >= lag {
                        filtered_input[row - lag]
                    } else {
                        0.0
                    }
                }
            },
        );
        let solution = least_squares(&design, &filtered_output)?;
        denominator.clear();
        denominator.push(1.0);
        denominator.extend(&solution[..denominator_order]);
        numerator = solution[denominator_order..].to_vec();
    }
    Ok(RationalFit {
        numerator,
        denominator,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The response of `b`, `a` to `input`.
    fn response(b: &[f64], a: &[f64], input: &[f64]) -> Vec<f64> {
        lfilter(b, a, input, None).unwrap().output
    }

    fn worst(got: &[f64], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        got.iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    const B: [f64; 3] = [0.2, 0.3, 0.1];
    const A: [f64; 3] = [1.0, -1.1, 0.5];

    #[test]
    fn an_exact_rational_response_is_recovered_by_both_methods() {
        let mut pulse = vec![0.0; 40];
        pulse[0] = 1.0;
        let h = response(&B, &A, &pulse);
        let fit = prony(&h, 2, 2).unwrap();
        assert!(worst(&fit.numerator, &B) < 1e-12);
        assert!(worst(&fit.denominator, &A) < 1e-12);
        for start in [SteiglitzMcBrideStart::Unit, SteiglitzMcBrideStart::Prony] {
            let options = SteiglitzMcBrideOptions {
                iterations: 5,
                start,
            };
            let fit = steiglitz_mcbride(&h, None, 2, 2, &options).unwrap();
            assert!(worst(&fit.numerator, &B) < 1e-12, "{options:?}");
            assert!(worst(&fit.denominator, &A) < 1e-12, "{options:?}");
        }
    }

    #[test]
    fn a_system_is_identified_from_its_input_and_output() {
        // A fixed input with energy at every frequency.
        let input: Vec<f64> = (0..200)
            .map(|index| ((index * index) as f64 * 0.37).sin())
            .collect();
        let output = response(&B, &A, &input);
        let fit = steiglitz_mcbride(
            &output,
            Some(&input),
            2,
            2,
            &SteiglitzMcBrideOptions::default(),
        )
        .unwrap();
        assert!(worst(&fit.numerator, &B) < 1e-10);
        assert!(worst(&fit.denominator, &A) < 1e-10);
    }

    #[test]
    fn the_start_and_the_pass_count_are_settings() {
        let mut pulse = vec![0.0; 60];
        pulse[0] = 1.0;
        // No model of these orders fits this response exactly, so the passes differ.
        let h: Vec<f64> = response(&B, &A, &pulse)
            .iter()
            .enumerate()
            .map(|(index, value)| value + 0.01 * (index as f64 * 1.7).sin())
            .collect();
        let default =
            steiglitz_mcbride(&h, None, 2, 2, &SteiglitzMcBrideOptions::default()).unwrap();
        let named = SteiglitzMcBrideOptions {
            iterations: 5,
            start: SteiglitzMcBrideStart::Given(vec![1.0]),
        };
        assert_eq!(steiglitz_mcbride(&h, None, 2, 2, &named).unwrap(), default);
        let one = SteiglitzMcBrideOptions {
            iterations: 1,
            start: SteiglitzMcBrideStart::Unit,
        };
        assert_ne!(steiglitz_mcbride(&h, None, 2, 2, &one).unwrap(), default);
        let from_prony = SteiglitzMcBrideOptions {
            iterations: 1,
            start: SteiglitzMcBrideStart::Prony,
        };
        assert_ne!(
            steiglitz_mcbride(&h, None, 2, 2, &from_prony).unwrap(),
            steiglitz_mcbride(&h, None, 2, 2, &one).unwrap()
        );
    }

    #[test]
    fn requests_without_a_fit_are_rejected() {
        let h = [1.0, 0.5, 0.25, 0.125];
        assert!(prony(&h, 3, 0).is_ok());
        assert!(prony(&h, 3, 1).is_err());
        assert!(prony(&h, 4, 0).is_err());
        assert!(prony(&[1.0, f64::NAN, 0.0], 0, 1).is_err());
        let options = SteiglitzMcBrideOptions::default();
        assert!(steiglitz_mcbride(&[], None, 1, 1, &options).is_err());
        assert!(steiglitz_mcbride(&h, Some(&h[..3]), 1, 1, &options).is_err());
        assert!(steiglitz_mcbride(&[1.0, f64::INFINITY], None, 1, 1, &options).is_err());
        for start in [
            SteiglitzMcBrideStart::Given(Vec::new()),
            SteiglitzMcBrideStart::Given(vec![0.0, 1.0]),
        ] {
            let options = SteiglitzMcBrideOptions {
                iterations: 5,
                start,
            };
            assert!(steiglitz_mcbride(&h, None, 1, 1, &options).is_err());
        }
        let none = SteiglitzMcBrideOptions {
            iterations: 0,
            start: SteiglitzMcBrideStart::Unit,
        };
        assert!(steiglitz_mcbride(&h, None, 1, 1, &none).is_err());
    }
}
