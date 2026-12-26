// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A centered moving average.

use crate::Result;
use dsplib_core::invalid;

/// A window sum and its rounding errors, from smallest to largest. Removing a
/// large sample then recovers even terms smaller than the first rounding error.
#[derive(Default)]
struct WindowSum {
    parts: Vec<f64>,
}

impl WindowSum {
    fn add(&mut self, mut value: f64) {
        let mut kept = 0;
        for index in 0..self.parts.len() {
            let mut term = self.parts[index];
            // FastTwoSum recovers the exact rounding error with the larger operand first.
            if value.abs() < term.abs() {
                std::mem::swap(&mut value, &mut term);
            }
            let sum = value + term;
            let error = term - (sum - value);
            if error != 0.0 {
                self.parts[kept] = error;
                kept += 1;
            }
            value = sum;
        }
        self.parts.truncate(kept);
        if value != 0.0 {
            self.parts.push(value);
        }
    }

    fn value(&self) -> f64 {
        self.parts.iter().sum()
    }
}

/// Computes a centered moving average `period` samples wide. An even or fractional width
/// gives the two edge taps equal partial weights.
///
/// Past each end it reads the sample one period inside, interpolated linearly.
///
/// # Examples
///
/// A four-sample average uses five positions to stay centered. Each outer
/// sample counts half as much as the middle three.
///
/// ```
/// use dsplib_filter::centered_moving_average;
///
/// let signal = [0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0];
/// let smooth = centered_moving_average(&signal, 4.0)?;
/// assert_eq!(smooth.len(), signal.len());
/// assert_eq!(&smooth[2..7], &[1.0, 2.0, 2.0, 2.0, 1.0]);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `period` is nonfinite or
/// less than three samples, or when `signal` has fewer than `period + 2` samples.
/// Returns [`crate::DspError::NonFinite`] when any sample is NaN or infinite.
pub fn centered_moving_average(signal: &[f64], period: f64) -> Result<Vec<f64>> {
    let mut output = vec![0.0; signal.len()];
    centered_moving_average_into(signal, period, &mut output)?;
    Ok(output)
}

/// Writes [`centered_moving_average`] to the first `signal.len()` samples of `output`.
///
/// # Errors
///
/// Returns the errors of [`centered_moving_average`]. A shorter `output` gives
/// [`DspError::Invalid`](crate::DspError::Invalid). An error leaves `output` unchanged.
pub fn centered_moving_average_into(signal: &[f64], period: f64, output: &mut [f64]) -> Result<()> {
    let length = signal.len();
    if output.len() < length {
        return Err(invalid(
            "the moving average output is shorter than the signal",
        ));
    }
    if !(period.is_finite() && period >= 3.0) {
        return Err(invalid(format!(
            "a moving average needs a finite period of three samples or more, not {period}"
        )));
    }
    if (length as f64) < period + 2.0 {
        return Err(invalid(format!(
            "a moving average over {period} samples needs at least two samples more than that, not {length}"
        )));
    }
    let mut peak = 0.0_f64;
    for &value in signal {
        if !value.is_finite() {
            return Err(crate::DspError::NonFinite("moving average input"));
        }
        peak = peak.max(value.abs());
    }
    // A window sum can overflow even when its average is finite. Scale by a power
    // of two to leave room for the full window and both fractional taps.
    let scale = if peak > f64::MAX / (period + 2.0) {
        (period.ceil() as usize + 2).next_power_of_two() as f64
    } else {
        1.0
    };
    let sample = |index: usize| signal[index] / scale;
    // SPDX-SnippetBegin
    // SPDX-SnippetCopyrightText: 2019 nbara
    // SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
    let reach = ((period - 1.0) / 2.0).floor() as usize;
    let edge = (period - (2 * reach + 1) as f64) / 2.0;
    let reach = reach as isize;
    let last = length - 1;
    let at = |position: f64| -> f64 {
        let position = position.clamp(0.0, last as f64);
        let below = position.floor() as usize;
        let above = (below + 1).min(last);
        let fraction = position - below as f64;
        sample(below) * (1.0 - fraction) + sample(above) * fraction
    };
    let extended = |index: isize| -> f64 {
        if index < 0 {
            at(index as f64 + period)
        } else if index as usize > last {
            at(index as f64 - period)
        } else {
            sample(index as usize)
        }
    };
    let mut body = WindowSum::default();
    for index in -reach..=reach {
        body.add(extended(index));
    }
    for (time, slot) in output[..length].iter_mut().enumerate() {
        let center = time as isize;
        if time > 0 {
            body.add(-extended(center - reach - 1));
            body.add(extended(center + reach));
        }
        let sum = if edge > 0.0 {
            let left = edge * extended(center - reach - 1);
            let right = edge * extended(center + reach + 1);
            body.add(left);
            body.add(right);
            let sum = body.value();
            body.add(-right);
            body.add(-left);
            sum
        } else {
            body.value()
        };
        *slot = (sum / period * scale).clamp(-peak, peak);
    }
    // SPDX-SnippetEnd
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    #[test]
    fn invalid_period_and_short_output_leave_the_buffer_untouched() {
        let signal = [1.0; 5];
        let mut out = [2.0; 5];
        assert!(centered_moving_average_into(&signal, f64::MAX, &mut out).is_err());
        assert!(centered_moving_average_into(&signal, 3.0, &mut out[..4]).is_err());
        for value in [f64::NAN, f64::INFINITY] {
            assert!(centered_moving_average_into(&[value; 5], 3.0, &mut out).is_err());
        }
        assert_eq!(out, [2.0; 5]);
    }

    #[test]
    fn a_finite_average_can_have_an_unrepresentable_sum() {
        let input = [f64::MAX, f64::MAX, f64::MAX, 0.0, 0.0, 0.0];
        let average = centered_moving_average(&input, 3.0).unwrap();
        assert_eq!(average[1], f64::MAX);
        assert!(average.iter().all(|value| value.is_finite()));
        assert_eq!(average[4], 0.0);
    }

    #[test]
    fn small_samples_recover_after_a_large_transient() {
        let signal = [1e20, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        for period in [3.0, 3.5, 4.0] {
            let smooth = centered_moving_average(&signal, period).unwrap();
            assert_eq!(&smooth[3..], &[1.0; 4]);
        }
    }

    #[test]
    fn samples_recover_after_transients_at_several_scales() {
        let signal = [1e40, 1e20, 1., 1., 1., 1., 1., 1.];
        for period in [3., 3.5, 4.] {
            let smooth = centered_moving_average(&signal, period).unwrap();
            assert_eq!(&smooth[4..], &[1.; 4]);
            if period == 3. {
                assert_eq!(smooth[3], 1.);
            }
        }
    }

    #[test]
    fn a_moving_average_removes_a_tone_of_its_period() {
        let period = 20.0;
        let tone: Vec<f64> = (0..2000)
            .map(|index| (TAU * index as f64 / period).sin())
            .collect();
        let smooth = centered_moving_average(&tone, period).unwrap();
        let worst = smooth.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            worst < 1e-12,
            "an integer period left {worst}, edges included"
        );
    }

    #[test]
    fn a_moving_average_keeps_a_constant() {
        let flat = vec![2.5; 400];
        let smooth = centered_moving_average(&flat, 16.667).unwrap();
        assert!(smooth.iter().all(|value| (value - 2.5).abs() < 1e-12));
    }
}
