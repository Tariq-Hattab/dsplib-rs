// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Truncated PCA for tall and wide data.

use dsplib_decomposition::{FittedPca, PcaComponents, PcaOptions, PcaSolver};

#[cfg(not(feature = "arpack"))]
#[test]
fn requesting_arpack_without_the_feature_returns_an_error() {
    let data = [1., 0., 0., 2., 3., 1.];
    let options = PcaOptions {
        svd_solver: PcaSolver::Arpack,
        n_components: PcaComponents::Count(1),
        ..Default::default()
    };
    let error = FittedPca::fit(&data, 3, 2, &options).unwrap_err();
    assert!(
        matches!(error, dsplib_decomposition::DspError::Invalid(ref message)
        if message.contains("`arpack` Cargo feature"))
    );
    let full = PcaOptions {
        svd_solver: PcaSolver::Full,
        ..options
    };
    assert_eq!(FittedPca::fit(&data, 3, 2, &full).unwrap().n_components, 1);
}

#[cfg(feature = "arpack")]
#[test]
fn leading_components_agree_with_full_svd() {
    use std::time::Instant;

    use dsplib_decomposition::MersenneTwister;

    let k = 12;
    let mut rng = MersenneTwister::new(512);
    for (rows, cols) in [(1024, 384), (384, 1024)] {
        let data: Vec<_> = (0..rows * cols)
            .map(|i| rng.standard_normal() / ((i % cols + 1) as f64).sqrt())
            .collect();
        let fit = |svd_solver| {
            let options = PcaOptions {
                svd_solver,
                n_components: PcaComponents::Count(k),
                random_state: 37,
                ..Default::default()
            };
            let start = Instant::now();
            let result = FittedPca::fit(&data, rows, cols, &options).unwrap();
            let elapsed = start.elapsed();
            eprintln!("{rows} x {cols}, k={k}, {svd_solver:?}: {elapsed:?}");
            result
        };
        let expected = fit(PcaSolver::Full);
        let actual = fit(PcaSolver::Arpack);
        assert_eq!(actual.components.len(), k * cols);
        assert_eq!(actual.singular_values.len(), k);
        for (value, reference) in actual.singular_values.iter().zip(expected.singular_values) {
            assert!((value - reference).abs() < 1e-10);
        }
        for (value, reference) in actual.components.iter().zip(expected.components) {
            assert!((value - reference).abs() < 1e-10);
        }
    }
}

#[cfg(feature = "arpack")]
#[test]
fn zero_gram_operator_reports_arpack_breakdown() {
    let options = PcaOptions {
        n_components: PcaComponents::Count(1),
        svd_solver: PcaSolver::Arpack,
        ..Default::default()
    };
    let error = FittedPca::fit(&[4.0; 12], 4, 3, &options).unwrap_err();
    assert!(
        error.to_string().contains("dsaupd returned INFO=-9"),
        "{error}"
    );
}
