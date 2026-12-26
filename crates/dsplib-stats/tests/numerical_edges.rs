// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Numerical edge cases for the public API.

use dsplib_stats::DspError;
use dsplib_stats::descriptive::{correlation_about, pearson};
use dsplib_utils::linalg::{cholesky, cholesky_solve};

#[test]
fn scaled_correlations_match_reference() {
    let a = [1.0, 2.0, 5.0, -4.0];
    let b = [3.0, -1.0, 0.0, 6.0];
    // NumPy 2.4.6 on the unscaled vectors. Positive scaling of either
    // vector and its center leaves the result unchanged.
    // np.corrcoef(a, b)[0, 1]
    let r = -0.873_326_063_219_467;
    // np.dot(a-2, b+1) / (np.linalg.norm(a-2) * np.linalg.norm(b+1))
    let about = -0.780_400_559_288_674_7;
    for (sx, sy) in [
        (1.0, 1.0),
        (1e100, 1e100),
        (1e300, 1e-300),
        (1e-300, 1e-300),
    ] {
        let x = a.map(|v| v * sx);
        let y = b.map(|v| v * sy);
        assert!((pearson(&x, &y) - r).abs() < 1e-14);
        assert!((correlation_about(&x, &y, 2.0 * sx, -sy) - about).abs() < 1e-14);
    }
}

#[test]
fn correlations_handle_finite_extremes_and_constants() {
    let tiny = f64::from_bits(1);
    let max = f64::MAX;
    for x in [
        [max, max, -max],
        [0.0, tiny, tiny],
        [max, max.next_down(), max],
    ] {
        assert_eq!(pearson(&x, &[0.0, 0.0, 0.0]), 0.0);
        assert!((pearson(&x, &x) - 1.0).abs() < 1e-14);
        assert!((pearson(&x, &x.map(|v| -v)) + 1.0).abs() < 1e-14);
    }
    assert_eq!(pearson(&[0.1; 3], &[1.0, 2.0, 3.0]), 0.0);
    assert_eq!(correlation_about(&[max, -max], &[0.0, 1.0], max, 0.0), -1.0);
}

#[test]
fn correlations_reject_unpaired_or_nonfinite_samples() {
    for (a, b) in [(&[][..], &[][..]), (&[1.0, 2.0][..], &[1.0, 2.0, 3.0][..])] {
        assert!(pearson(a, b).is_nan());
        assert!(correlation_about(b, a, 0.0, 0.0).is_nan());
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(pearson(&[1.0, bad], &[1.0, 1.0]).is_nan());
        assert!(correlation_about(&[1.0], &[bad], 1.0, 1.0).is_nan());
        assert!(correlation_about(&[1.0], &[1.0], bad, 1.0).is_nan());
    }
}

#[test]
fn cholesky_matches_reference_and_rejects_bad_dimensions_before_writing() {
    // NumPy 2.4.6: np.linalg.cholesky(A) and np.linalg.solve(A, [6, 12]).
    let a = [4.0, 2.0, 2.0, 10.0];
    let mut factor = [0.0; 4];
    cholesky(&a, &mut factor, 2).unwrap();
    assert_eq!(factor, [2.0, 0.0, 1.0, 3.0]);
    let mut rhs = [6.0, 12.0];
    cholesky_solve(&factor, &mut rhs, 2);
    assert_eq!(rhs, [1.0, 1.0]);

    for (rows, input_len, output_len) in [(2, 3, 4), (2, 4, 3), (usize::MAX, 4, 4)] {
        let mut out = [7.0; 4];
        assert!(matches!(
            cholesky(&a[..input_len], &mut out[..output_len], rows),
            Err(DspError::Invalid(_))
        ));
        assert_eq!(out, [7.0; 4]);
    }
}
