// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wiener noise reduction from the local mean and variance. It matches `scipy.signal`.

use crate::Result;
use dsplib_core::invalid;
use dsplib_utils::blocked_pairwise_sum;

/// Reduces the noise of one channel with an adaptive Wiener filter, from the mean
/// and variance of `size` samples around each sample.
///
/// Samples past either end count as zero. Matches SciPy's `wiener`.
///
/// # Noise
///
/// `noise` is the noise power. `None` takes the mean of the local variances. A window of
/// zero variance under zero noise gives NaN.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the signal is empty
/// or the window size is zero.
pub fn wiener(signal: &[f64], size: usize, noise: Option<f64>) -> Result<Vec<f64>> {
    if signal.is_empty() || size == 0 {
        return Err(invalid("the Wiener filter needs samples and a window"));
    }
    let count = size as f64;
    let length = signal.len();
    // Sum only the overlap with the signal. The denominator includes the padded zeros.
    let local_sum = |values: &dyn Fn(usize) -> f64, index: usize| {
        let start = index.saturating_sub(size / 2);
        let end = index.saturating_add(size.div_ceil(2)).min(length);
        (start..end).map(values).sum::<f64>()
    };
    let means: Vec<f64> = (0..length)
        .map(|index| local_sum(&|at| signal[at], index) / count)
        .collect();
    let variances: Vec<f64> = (0..length)
        .map(|index| {
            let mean = means[index];
            local_sum(&|at| signal[at] * signal[at], index) / count - mean * mean
        })
        .collect();
    let noise = noise.unwrap_or_else(|| blocked_pairwise_sum(&variances) / variances.len() as f64);
    Ok(signal
        .iter()
        .zip(means.iter().zip(&variances))
        .map(|(sample, (mean, variance))| {
            if *variance < noise {
                *mean
            } else {
                (sample - mean) * (1.0 - noise / variance) + mean
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wiener_counts_padding_without_visiting_each_zero() {
        // SciPy 1.17.1 signal.wiener([2., 4., 6.], mysize=8, noise=100.).
        let got = wiener(&[2.0, 4.0, 6.0], 8, Some(100.0)).unwrap();
        assert_eq!(got, [1.5; 3]);

        // With noise above the local variance, the output is the padded mean.
        let wide = wiener(&[1.0], usize::MAX, Some(1.0)).unwrap();
        assert_eq!(wide, [1.0 / usize::MAX as f64]);
    }
}
