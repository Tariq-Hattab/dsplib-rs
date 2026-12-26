// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

use super::*;

#[test]
fn means_match_python_statistics_after_sum_overflow() {
    // Python 3.11.15 statistics.mean on these binary64 inputs.
    let m = f64::MAX;
    assert_eq!(mean(&[m, m]), m);
    assert_eq!(mean(&[m; 5]), m);
    assert_eq!(mean(&[-m; 7]), -m);
    assert_eq!(mean(&[m, m, -m]), 5.992310449541053e307);
    assert_eq!(mean(&[m, m, m, 1.0, -m, -m, -m]), 1.0 / 7.0);
    let mut tiny = [f64::from_bits(1); 16];
    tiny[..4].copy_from_slice(&[m, m, -m, -m]);
    assert_eq!(mean(&tiny), f64::from_bits(1));
}

#[test]
fn mean_keeps_compensation_and_nonfinite_results() {
    assert_eq!(mean(&[1e16, 1.0, -1e16]), 1.0 / 3.0);
    assert!(mean(&[]).is_nan());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(mean(&[1.0, value]).is_nan());
        assert!(mean(&[f64::MAX, f64::MAX, value]).is_nan());
    }
}

#[test]
fn order_search_separates_extreme_finite_ranges() {
    // The central rank of sorted [-x, 0, x] repeated in equal counts is zero.
    // Use more samples than a search can keep for its final in-memory sort.
    let repeats = order_search::SEARCH_HELD / 3 + 1;
    let rank = repeats * 3 / 2;
    for x in [f64::MAX, f64::from_bits(1)] {
        let mut search = OrderSearch::from_guess(&[rank], (-x, x));
        for value in [-x, 0., x] {
            search.add(&vec![value; repeats as usize]);
        }
        assert!(!search.finish_pass());
        assert_eq!(search.value(rank), 0.0);
    }
}

#[test]
fn extreme_samples_have_finite_middle_values() {
    // Scale NumPy's median and quantile of [1, 1] and [-1, 1] by the largest f64.
    let max = f64::MAX;
    assert_eq!(median(&mut [max, max]), max);
    assert_eq!(median(&mut [-max, -max]), -max);
    let values = [-max, max];
    assert_eq!(quantile_sorted(&values, 0.5), 0.0);
    for method in [
        QuantileMethod::Linear,
        QuantileMethod::Midpoint,
        QuantileMethod::Hazen,
    ] {
        assert_eq!(quantile(&values, 0.5, method), 0.0);
    }
    let mut search = MedianDeviationSearch::new(2, (max, max));
    search.add(&[max, max]);
    assert!(search.finish_pass());
    search.add(&[max, max]);
    assert!(!search.finish_pass());
    assert_eq!(search.value(), Some(0.0));
}

#[test]
fn centered_unit_vectors_match_reference() {
    // (x - x.mean()) / np.linalg.norm(x - x.mean())
    let mut values = [1., 2., 3., 4.];
    center_unit_norm(&mut values).unwrap();
    let expected = [
        -0.6708203932499369,
        -0.22360679774997896,
        0.22360679774997896,
        0.6708203932499369,
    ];
    for (got, reference) in values.into_iter().zip(expected) {
        assert!((got - reference).abs() < 1e-15);
    }
    assert!(center_unit_norm(&mut []).is_err());
    assert!(center_unit_norm(&mut [0.1; 3]).is_err());
    assert!(center_unit_norm(&mut [1., f64::NAN]).is_err());
}

fn search(values: &[f64], ranks: &[u64], piece: usize) -> (Vec<f64>, usize) {
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut search = OrderSearch::new(values.len() as u64, ranks, (low, high));
    let mut passes = 0;
    loop {
        passes += 1;
        for part in values.chunks(piece) {
            search.add(part);
        }
        if !search.finish_pass() {
            break;
        }
    }
    (
        ranks.iter().map(|rank| search.value(*rank)).collect(),
        passes,
    )
}

fn expected(values: &[f64], ranks: &[u64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    ranks.iter().map(|rank| sorted[*rank as usize]).collect()
}

/// A long series of the shapes that decide the passes: smooth, 16-bit, one value
/// with outliers, and few values.
#[test]
fn every_rank_equals_the_sorted_series() {
    let length = 700_001_usize;
    let mut seed = 7_u64;
    let mut uniform = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 11) as f64 / (1_u64 << 53) as f64
    };
    let smooth: Vec<f64> = (0..length)
        .map(|_| {
            let sum: f64 = (0..4).map(|_| uniform() - 0.5).sum();
            sum * sum * sum
        })
        .collect();
    let sixteen_bit: Vec<f64> = smooth
        .iter()
        .map(|value| ((value * 90_000.0).round().clamp(-32768.0, 32767.0)) * 0.03125)
        .collect();
    let mut outliers = vec![0.25; length];
    outliers[17] = 1e12;
    outliers[18] = -1e12;
    outliers[19] = 0.25 + 1e-14;
    let few: Vec<f64> = (0..length).map(|index| (index % 3) as f64).collect();
    let last = length as u64 - 1;
    let ranks = [
        0,
        1,
        last / 4,
        last / 4 + 1,
        last / 2,
        3 * last / 4,
        last - 1,
        last,
    ];
    for (name, series, most) in [
        ("smooth", &smooth, 3),
        ("16-bit", &sixteen_bit, 1),
        ("outliers", &outliers, 2),
        ("few", &few, 1),
    ] {
        let (values, passes) = search(series, &ranks, 65_536);
        assert_eq!(values, expected(series, &ranks), "{name}");
        assert!(passes <= most, "{name} took {passes} passes");
    }
}

/// The two searches that start from a guess give the sorted values, from a guess
/// that holds few of them and from one that holds all of them.
#[test]
fn a_guessed_span_gives_the_sorted_values_in_fewer_passes() {
    let length = 700_001_usize;
    let mut seed = 11_u64;
    let mut uniform = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 11) as f64 / (1_u64 << 53) as f64
    };
    let smooth: Vec<f64> = (0..length)
        .map(|_| {
            let sum: f64 = (0..4).map(|_| uniform() - 0.5).sum();
            sum * sum * sum
        })
        .collect();
    let sixteen_bit: Vec<f64> = smooth
        .iter()
        .map(|value| ((value * 90_000.0).round().clamp(-32768.0, 32767.0)) * 0.03125)
        .collect();
    let mut outliers = vec![0.25; length];
    outliers[17] = 1e12;
    outliers[18] = -1e12;
    outliers[19] = 0.25 + 1e-14;
    let few: Vec<f64> = (0..length).map(|index| (index % 3) as f64).collect();
    let drift: Vec<f64> = smooth
        .iter()
        .enumerate()
        .map(|(index, value)| value + index as f64 * 1e-3)
        .collect();
    for (name, series) in [
        ("smooth", &smooth),
        ("16-bit", &sixteen_bit),
        ("outliers", &outliers),
        ("few", &few),
        ("drift", &drift),
        ("even length", &smooth[..700_000].to_vec()),
    ] {
        let range = |values: &[f64]| {
            values
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
                    (low.min(*value), high.max(*value))
                })
        };
        for guess in [range(&series[..4096]), range(series), (0.25, 0.25)] {
            let count = series.len() as u64;
            let (below, above) = median_ranks(count);
            let center = median(&mut series.clone());
            let spread = median(
                &mut series
                    .iter()
                    .map(|value| (value - center).abs())
                    .collect::<Vec<_>>(),
            );
            let mut search = MedianDeviationSearch::new(count, guess);
            let mut passes = 0;
            loop {
                passes += 1;
                for part in series.chunks(65_536) {
                    search.add(part);
                }
                if !search.finish_pass() {
                    break;
                }
            }
            assert_eq!(search.value(), Some(spread), "{name} {guess:?}");
            let ranks = [0, below, above, count - 1];
            let mut order = OrderSearch::from_guess(&ranks, guess);
            loop {
                for part in series.chunks(65_536) {
                    order.add(part);
                }
                if !order.finish_pass() {
                    break;
                }
            }
            let values: Vec<f64> = ranks.iter().map(|rank| order.value(*rank)).collect();
            assert_eq!(values, expected(series, &ranks), "{name} {guess:?}");
            if name == "smooth" && guess == range(&series[..4096]) {
                assert!(passes <= 2, "{passes} passes from the first read");
            }
        }
    }
}

#[test]
fn the_quantile_ranks_give_the_selecting_quantile() {
    let values: Vec<f64> = (0..1001)
        .map(|index| f64::from(index * index % 257))
        .collect();
    for fraction in [0.25, 0.5, 0.75] {
        let (below, above, weight) = quantile_ranks(values.len() as u64, fraction);
        let (found, _) = search(&values, &[below, above], 100);
        let value = found[0] + (found[1] - found[0]) * weight;
        assert_eq!(value, quantile_selecting(&mut values.clone(), fraction));
    }
    let (below, above) = median_ranks(values.len() as u64);
    assert_eq!(below, above);
    let (below, above) = median_ranks(10);
    assert_eq!((below, above), (4, 5));
}

#[test]
fn a_nan_spreads_except_in_hazen_quantiles() {
    let values = [3.0, f64::NAN, 1.0, 2.0, 5.0];
    // numpy.median, numpy.quantile and MATLAB's median give NaN.
    assert!(median(&mut values.to_vec()).is_nan());
    assert!(mad(&values).is_nan());
    assert!(quantile_selecting(&mut values.to_vec(), 0.5).is_nan());
    assert!(quantile(&values, 0.25, QuantileMethod::Linear).is_nan());
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    assert!(quantile_sorted(&sorted, 0.0).is_nan());
    // MATLAB's quantile leaves NaN out: of [1 2 3 5], the 0.5 quantile
    // is 2.5 and the 0.25 quantile 1.5.
    assert_eq!(quantile(&values, 0.5, QuantileMethod::Hazen), 2.5);
    assert_eq!(quantile(&values, 0.25, QuantileMethod::Hazen), 1.5);
    assert!(quantile(&[f64::NAN, f64::NAN], 0.5, QuantileMethod::Hazen).is_nan());
}

#[test]
fn blocks_of_8192_are_summed_in_turn() {
    // NumPy 1.26.4 `np.sum(1.0 / np.arange(1, n + 1))`.
    for (n, expected) in [
        (9600_u32, 9.746_786_124_786_57_f64),
        (20000, 10.480_728_217_229_329),
    ] {
        let values: Vec<f64> = (1..=n).map(|k| 1.0 / f64::from(k)).collect();
        assert_eq!(
            blocked_pairwise_sum(&values).to_bits(),
            expected.to_bits(),
            "{n}"
        );
    }
}
