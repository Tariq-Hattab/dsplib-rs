// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of the public functions in `dsplib_stats::descriptive`.

use dsplib_stats::descriptive::{
    DeviationCenter, NORMAL_INTERQUARTILE, NORMAL_QUARTILE, NanPolicy, QuantileMethod, iqr, mad,
    median, median_abs_deviation, pearson, quantile, quantile_sorted,
};

#[test]
fn medians_quantiles_and_correlations() {
    assert!(median(&mut []).is_nan());
    assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
    assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
    assert_eq!(quantile_sorted(&[1.0, 2.0, 3.0, 4.0], 0.25), 1.75);
    assert_eq!(quantile_sorted(&[5.0], 0.9), 5.0);
    let unsorted = [4.0, 1.0, 3.0, 2.0];
    assert_eq!(quantile(&unsorted, 0.25, QuantileMethod::Linear), 1.75);
    // The Hazen method gives the values of MATLAB's `quantile([1 2 3 4], [0.5 0.05 0.3])`.
    assert!((quantile(&unsorted, 0.5, QuantileMethod::Hazen) - 2.5).abs() < 1e-12);
    assert!((quantile(&unsorted, 0.05, QuantileMethod::Hazen) - 1.0).abs() < 1e-12);
    assert!((quantile(&unsorted, 0.3, QuantileMethod::Hazen) - 1.7).abs() < 1e-12);
    assert_eq!(mad(&[1.0, 2.0, 3.0, 4.0, 100.0]), 1.0);
    assert!((pearson(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.5]) - 0.99795).abs() < 1e-4);
    assert_eq!(pearson(&[1.0, 1.0], &[1.0, 2.0]), 0.0);
}

#[test]
fn every_quantile_method_matches_reference() {
    // `tests/data/quantile_reference_numpy.json`, from
    // `crates/dsplib-stats/scripts/make_reference_quantile.py`. NumPy's `hazen` equals MATLAB's
    // on samples without NaN.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/quantile_reference_numpy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the NumPy reference")).unwrap();
    assert_eq!(reference["numpy_version"], "1.26.4");
    let numbers = |v: &serde_json::Value| -> Vec<f64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect()
    };
    let fractions = numbers(&reference["fractions"]);
    let mut worst = 0.0_f64;
    for case in reference["cases"].as_array().unwrap() {
        let method = match case["method"].as_str().unwrap() {
            "inverted_cdf" => QuantileMethod::InvertedCdf,
            "averaged_inverted_cdf" => QuantileMethod::AveragedInvertedCdf,
            "closest_observation" => QuantileMethod::ClosestObservation,
            "interpolated_inverted_cdf" => QuantileMethod::InterpolatedInvertedCdf,
            "hazen" => QuantileMethod::Hazen,
            "weibull" => QuantileMethod::Weibull,
            "linear" => QuantileMethod::Linear,
            "median_unbiased" => QuantileMethod::MedianUnbiased,
            "normal_unbiased" => QuantileMethod::NormalUnbiased,
            "lower" => QuantileMethod::Lower,
            "higher" => QuantileMethod::Higher,
            "midpoint" => QuantileMethod::Midpoint,
            "nearest" => QuantileMethod::Nearest,
            other => panic!("no method {other}"),
        };
        let sample = numbers(&case["sample"]);
        for (fraction, want) in fractions.iter().zip(numbers(&case["values"])) {
            let got = quantile(&sample, *fraction, method);
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "{method:?} at {fraction} of {sample:?}: {got} vs {want}"
            );
            worst = worst.max((got - want).abs() / want.abs().max(1.0));
        }
    }
    println!("MEASURED utils_stats::quantile {worst:e}");
    assert!(quantile(&[1.0, f64::NAN], 0.5, QuantileMethod::Weibull).is_nan());
}

#[test]
fn deviation_and_interquartile_range_match_reference() {
    // SciPy 1.17.1 `median_abs_deviation` and `iqr` of these values.
    let x = [
        3.0, -1.5, 7.25, 0.5, 2.0, 9.0, -4.0, 6.5, 1.0, 1.0, 8.75, -2.25,
    ];
    let with_nan: Vec<f64> = x.iter().copied().chain([f64::NAN]).collect();
    let mut worst = 0.0_f64;
    let mut close = |a: f64, b: f64| {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        worst = worst.max((a - b).abs());
    };
    let deviation = |values: &[f64], center, scale, policy| {
        median_abs_deviation(values, center, scale, policy).unwrap()
    };
    close(
        deviation(&x, DeviationCenter::Median, 1.0, NanPolicy::Propagate),
        3.375,
    );
    close(
        deviation(
            &x,
            DeviationCenter::Median,
            NORMAL_QUARTILE,
            NanPolicy::Propagate,
        ),
        5.003782487456407,
    );
    close(
        deviation(&x, DeviationCenter::Mean, 1.0, NanPolicy::Propagate),
        4.0,
    );
    close(
        deviation(&x, DeviationCenter::Median, 2.0, NanPolicy::Propagate),
        1.6875,
    );
    assert!(
        deviation(
            &with_nan,
            DeviationCenter::Median,
            1.0,
            NanPolicy::Propagate
        )
        .is_nan()
    );
    close(
        deviation(&with_nan, DeviationCenter::Median, 1.0, NanPolicy::Omit),
        3.375,
    );
    assert!(
        median_abs_deviation(&with_nan, DeviationCenter::Median, 1.0, NanPolicy::Raise).is_err()
    );
    let range = |values: &[f64], percentiles, scale, policy, method| {
        iqr(values, percentiles, scale, policy, method).unwrap()
    };
    let linear = QuantileMethod::Linear;
    close(
        range(&x, [25.0, 75.0], 1.0, NanPolicy::Propagate, linear),
        6.6875,
    );
    close(
        range(&x, [75.0, 25.0], 1.0, NanPolicy::Propagate, linear),
        6.6875,
    );
    close(
        range(&x, [10.0, 90.0], 1.0, NanPolicy::Propagate, linear),
        10.775000000000002,
    );
    close(
        range(
            &x,
            [25.0, 75.0],
            NORMAL_INTERQUARTILE,
            NanPolicy::Propagate,
            linear,
        ),
        4.957451168128106,
    );
    close(
        range(
            &x,
            [25.0, 75.0],
            1.0,
            NanPolicy::Propagate,
            QuantileMethod::Lower,
        ),
        8.0,
    );
    close(
        range(
            &x,
            [25.0, 75.0],
            1.0,
            NanPolicy::Propagate,
            QuantileMethod::Midpoint,
        ),
        7.375,
    );
    close(
        range(
            &x,
            [5.0, 95.0],
            1.0,
            NanPolicy::Propagate,
            QuantileMethod::Hazen,
        ),
        12.799999999999999,
    );
    assert!(range(&with_nan, [25.0, 75.0], 1.0, NanPolicy::Propagate, linear).is_nan());
    close(
        range(&with_nan, [25.0, 75.0], 1.0, NanPolicy::Omit, linear),
        6.6875,
    );
    println!("MEASURED utils_stats::median_abs_deviation_iqr {worst:e}");
    assert!(iqr(&with_nan, [25.0, 75.0], 1.0, NanPolicy::Raise, linear).is_err());
    assert!(iqr(&x, [25.0, 101.0], 1.0, NanPolicy::Propagate, linear).is_err());
}
