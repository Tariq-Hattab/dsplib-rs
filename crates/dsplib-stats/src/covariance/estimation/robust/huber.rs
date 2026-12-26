// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2015-2024 authors of pyRiemann
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Huber's M-estimator.

use faer::Mat;

use super::m_estimator::m_estimator;
use crate::Result;
use crate::covariance::estimation::CovarianceEstimatorOptions;

/// Huber's estimator reduces a sample's weight when its squared Mahalanobis distance
/// exceeds half the chi-square quantile at `huber_fraction`.
pub(in crate::covariance::estimation) fn huber(
    rows: &[Vec<f64>],
    options: &CovarianceEstimatorOptions,
) -> Result<Mat<f64>> {
    let channels = rows.len();
    let half = chi2_ppf(options.huber_fraction, channels) / 2.0;
    let scale = chi2_cdf(2.0 * half, channels + 1)
        + half * (1.0 - options.huber_fraction) / channels as f64;
    m_estimator(rows, |distance| (half / distance).min(1.0) / scale, options)
}

/// `ln(gamma(twice / 2))`, exact to rounding from `gamma(1/2)` or `gamma(1)`.
fn ln_gamma_half(twice: usize) -> f64 {
    let (mut argument, mut log) = if twice % 2 == 1 {
        (0.5, 0.5 * std::f64::consts::PI.ln())
    } else {
        (1.0, 0.0)
    };
    while 2.0 * argument < twice as f64 {
        log += f64::ln(argument);
        argument += 1.0;
    }
    log
}

/// The cumulative chi-square distribution of `freedom` degrees at `x`: the
/// regularized lower incomplete gamma function, by its series below
/// `freedom / 2 + 1` and by its continued fraction above.
fn chi2_cdf(x: f64, freedom: usize) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x.is_infinite() {
        return 1.0;
    }
    let (a, x) = (freedom as f64 / 2.0, x / 2.0);
    let front = (-x + a * x.ln() - ln_gamma_half(freedom)).exp();
    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        for step in 1..10_000 {
            term *= x / (a + f64::from(step));
            sum += term;
            if term < sum * 1e-17 {
                break;
            }
        }
        return front * sum;
    }
    // The modified Lentz evaluation of the upper function's fraction.
    let tiny = 1e-300;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut fraction = d;
    for step in 1..10_000 {
        let step = f64::from(step);
        let numerator = -step * (step - a);
        b += 2.0;
        d = numerator * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + numerator / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let ratio = d * c;
        fraction *= ratio;
        if (ratio - 1.0).abs() < 1e-16 {
            break;
        }
    }
    1.0 - front * fraction
}

/// The chi-square quantile of `freedom` degrees at `probability`, by
/// bisection of [`chi2_cdf`] down to neighboring values.
fn chi2_ppf(probability: f64, freedom: usize) -> f64 {
    if probability >= 1.0 {
        return f64::INFINITY;
    }
    let (mut low, mut high) = (0.0_f64, (freedom as f64).max(1.0));
    while chi2_cdf(high, freedom) < probability {
        low = high;
        high *= 2.0;
    }
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if chi2_cdf(middle, freedom) < probability {
            low = middle;
        } else {
            high = middle;
        }
    }
    0.5 * (low + high)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi_square_matches_scipy() {
        // `scipy.stats.chi2.cdf` and `chi2.ppf` in SciPy 1.17.1.
        let cdf = [
            (0.5, 1, 0.520_499_877_813_046_6),
            (3.0, 2, 0.776_869_839_851_570_2),
            (7.5, 5, 0.813_970_166_397_133),
            (40.0, 6, 0.999_999_544_485_049_5),
            (12.0, 33, 0.000_300_447_567_157_273_04),
            (80.0, 64, 0.914_479_432_744_647_6),
            (0.001, 4, 1.249_583_411_447_917_3e-7),
        ];
        let ppf = [
            (0.9, 4, 7.779_440_339_734_858),
            (0.7, 6, 7.231_135_331_731_982),
            (0.9, 1, 2.705_543_454_095_404),
            (0.5, 2, 1.386_294_361_119_891),
            (0.99, 64, 93.216_859_660_238_43),
            (0.05, 3, 0.351_846_317_749_271_44),
        ];
        let mut worst = (0.0_f64, 0.0_f64);
        for (x, freedom, want) in cdf {
            worst.0 = worst.0.max(((chi2_cdf(x, freedom) - want) / want).abs());
        }
        for (probability, freedom, want) in ppf {
            worst.1 = worst
                .1
                .max(((chi2_ppf(probability, freedom) - want) / want).abs());
        }
        // Measured, relative: cdf 3.8e-15 and ppf 3.5e-15.
        println!("chi2 cdf {:e} ppf {:e}", worst.0, worst.1);
        assert!(worst.0 < 2e-14 && worst.1 < 2e-14, "{worst:?}");
        assert_eq!(chi2_ppf(1.0, 3), f64::INFINITY);
    }
}
