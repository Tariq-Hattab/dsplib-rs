// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Grouped differences against SciPy 1.17.1 `optimize.least_squares`.
//! Each reference used a CSR `jac_sparsity` and `tr_solver="lsmr"`.

use dsplib_stats::least_squares::{
    JacobianScheme, JacobianSource, JacobianSparsity, LeastSquaresFit, LeastSquaresMethod,
    LeastSquaresOptions, LsmrOptions, RobustLoss, TrustRegionSolver, VariableScale,
    least_squares_with_jacobian,
};

// The parameter and relative LSMR cost bounds in least_squares_vs_scipy.rs.
const X_BOUND: f64 = 1e-6;
const METHOD_COST_BOUND: f64 = 2e-8;

fn compare(fit: &LeastSquaresFit, actual: &[f64], expected: &[f64], cost: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= X_BOUND, "{a} versus {b}: {fit:?}");
    }
    assert!(
        (fit.cost - cost).abs() <= METHOD_COST_BOUND * cost,
        "{fit:?}"
    );
    assert!(fit.optimality.is_finite());
}

fn settings() -> impl Iterator<Item = LeastSquaresOptions> {
    [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox]
        .into_iter()
        .flat_map(|method| {
            [JacobianScheme::TwoPoint, JacobianScheme::ThreePoint].map(|jacobian| {
                LeastSquaresOptions {
                    method,
                    jacobian,
                    tr_solver: TrustRegionSolver::Lsmr,
                    tr_options: LsmrOptions {
                        atol: 1e-12,
                        btol: 1e-12,
                        maxiter: Some(20),
                        ..Default::default()
                    },
                    f_scale: 0.8,
                    x_scale: VariableScale::Jacobian,
                    ftol: 1e-13,
                    xtol: 1e-13,
                    gtol: 1e-13,
                    ..Default::default()
                }
            })
        })
}

fn coupled(x: &[f64], f: &mut [f64]) {
    let (a, b, c, d, e) = (x[0], x[1], x[2], x[3], x[4]);
    f.copy_from_slice(&[
        a - 3.,
        b + 2.,
        c - 0.5,
        d - 1.2,
        e + 0.4,
        a + 0.3 * b - c - 1.2,
        b * c + d + 0.8,
        c * d + e - 0.3,
        d - 2. * e - 3.,
        a + e - 8.,
        1.5,
    ]);
}

fn fit_coupled(options: &LeastSquaresOptions, bounds: (&[f64], &[f64])) -> LeastSquaresFit {
    // The final residual is constant. Its empty row still contributes to the cost.
    let pattern = JacobianSparsity::from_csr(
        5,
        &[0, 1, 2, 3, 4, 5, 8, 11, 14, 16, 18, 18],
        &[0, 1, 2, 3, 4, 0, 1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 0, 4],
    )
    .unwrap();
    assert!(pattern.group_count() < 5);
    least_squares_with_jacobian(
        coupled,
        JacobianSource::SparseFiniteDifference(&pattern),
        11,
        &[0., 0., 0.6, 0.7, -0.5],
        bounds,
        options,
    )
    .unwrap()
}

const BOUNDS: (&[f64], &[f64]) = (&[0., -1., -3., 0., -1.], &[2., 0., 1.5, 2., 0.5]);

#[test]
fn coupled_fits_match_scipy_with_both_scalings() {
    // All four SciPy fits for each problem agree to seven decimal places.
    for mut options in settings() {
        options.loss = RobustLoss::SoftL1;
        let bounded = fit_coupled(&options, BOUNDS);
        assert_ne!(bounded.status, 0);
        compare(
            &bounded,
            &bounded.x,
            &[2., -1., 0.8495729, 1.0827875, -0.6273893],
            6.934787254555645,
        );
        assert!(
            bounded
                .x
                .iter()
                .enumerate()
                .all(|(i, x)| (BOUNDS.0[i]..=BOUNDS.1[i]).contains(x))
        );

        options.loss = RobustLoss::Linear;
        options.x_scale = VariableScale::Given(vec![0.2, 0.5, 1., 2., 5.]);
        let free = fit_coupled(&options, (&[f64::NEG_INFINITY; 5], &[f64::INFINITY; 5]));
        assert_ne!(free.status, 0);
        compare(
            &free,
            &free.x,
            &[4.6780473, -2.5435580, 0.9105382, 1.5184510, -0.1605361],
            11.634630023500488,
        );
    }
}

#[test]
fn first_bounded_step_uses_the_lsmr_iteration_limit() {
    // SciPy with max_nfev=2 and tr_options={"maxiter": 2}. A full solve
    // can reach the same minimum along a different path.
    for mut options in settings() {
        options.max_nfev = Some(2);
        options.tr_options = LsmrOptions {
            maxiter: Some(2),
            ..Default::default()
        };
        options.loss = RobustLoss::SoftL1;
        let fit = fit_coupled(&options, BOUNDS);
        assert_eq!((fit.evaluations, fit.status), (2, 0));
        let (x, cost) = match (options.method, options.jacobian) {
            (LeastSquaresMethod::Trf, JacobianScheme::TwoPoint) => (
                [
                    1.8703207974,
                    -0.9334344856,
                    0.2103294026,
                    1.0265139345,
                    -0.5068986122,
                ],
                7.726867573657222,
            ),
            (LeastSquaresMethod::Trf, JacobianScheme::ThreePoint) => (
                [
                    1.8703207982,
                    -0.9334344858,
                    0.2103294045,
                    1.0265139328,
                    -0.5068986122,
                ],
                7.7268675697162434,
            ),
            (LeastSquaresMethod::Dogbox, JacobianScheme::TwoPoint) => (
                [2., -0.8232895946, 0.0870673572, 1.2263083405, -0.6075409884],
                7.9455745927860635,
            ),
            (LeastSquaresMethod::Dogbox, JacobianScheme::ThreePoint) => (
                [2., -0.8232896058, 0.0870673574, 1.2263083411, -0.6075409884],
                7.945574582987022,
            ),
            _ => unreachable!(),
        };
        compare(&fit, &fit.x, &x, cost);
    }
}

#[test]
fn rank_deficient_fit_matches_scipy_in_identifiable_coordinates() {
    // The columns in each pair are equal. Only their sum is identifiable.
    let sums = |x: &[f64]| [x[0] + x[1], x[2] + x[3], x[4] + x[5]];
    let pattern = JacobianSparsity::from_csr(
        6,
        &[0, 2, 4, 6, 10, 14],
        &[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 2, 3, 4, 5],
    )
    .unwrap();
    assert!(pattern.group_count() < 6);
    for options in settings() {
        let fit = least_squares_with_jacobian(
            |x, f| {
                let [a, b, c] = sums(x);
                f.copy_from_slice(&[a - 1., b + 2., c - 3., a + 2. * b - 2., b - c + 4.]);
            },
            JacobianSource::SparseFiniteDifference(&pattern),
            5,
            &[0.; 6],
            (&[f64::NEG_INFINITY; 6], &[f64::INFINITY; 6]),
            &options,
        )
        .unwrap();
        assert_ne!(fit.status, 0);
        compare(
            &fit,
            &sums(&fit.x),
            &[1.92857142857, -0.42857142857, 3.28571428571],
            2.1785714285714284,
        );
    }
}

fn fit_adjacent_blocks(method: LeastSquaresMethod) {
    const N: usize = 32_768;
    let offsets: Vec<_> = (0..=N).map(|i| 2 * i).collect();
    let columns: Vec<_> = (0..N)
        .step_by(2)
        .flat_map(|i| [i, i + 1, i, i + 1])
        .collect();
    let pattern = JacobianSparsity::from_csr(N, &offsets, &columns).unwrap();
    assert_eq!(pattern.group_count(), 2);
    // A dense Jacobian here would occupy 8 GiB. Leave solver selection to the default.
    let options = LeastSquaresOptions {
        method,
        ..Default::default()
    };
    let fit = least_squares_with_jacobian(
        |x, out| {
            for (pair, residual) in x.as_chunks::<2>().0.iter().zip(out.as_chunks_mut::<2>().0) {
                let (a, b) = (pair[0], pair[1]);
                residual[0] = 2.0 * a + b - 3.0;
                residual[1] = a + 2.0 * b - 2.25;
            }
        },
        JacobianSource::SparseFiniteDifference(&pattern),
        N,
        &vec![1.0; N],
        (&vec![f64::NEG_INFINITY; N], &vec![f64::INFINITY; N]),
        &options,
    )
    .unwrap();
    // SciPy 1.17.1 reached the exact solution to within 5e-13 in both methods.
    assert_ne!(fit.status, 0);
    assert_eq!(fit.x.len(), N);
    for pair in fit.x.as_chunks::<2>().0 {
        assert!((pair[0] - 1.25).abs() <= X_BOUND);
        assert!((pair[1] - 0.5).abs() <= X_BOUND);
    }
    assert!(fit.cost <= METHOD_COST_BOUND);
}

#[test]
fn sparse_trf_default_32768_variables() {
    fit_adjacent_blocks(LeastSquaresMethod::Trf);
}

#[test]
fn sparse_dogbox_default_32768_variables() {
    fit_adjacent_blocks(LeastSquaresMethod::Dogbox);
}

#[test]
fn single_variable_sparse_trf_with_and_without_bounds() {
    let pattern = JacobianSparsity::from_csr(1, &[0, 1, 2], &[0, 0]).unwrap();
    for tr_solver in [TrustRegionSolver::default(), TrustRegionSolver::Lsmr] {
        let options = LeastSquaresOptions {
            method: LeastSquaresMethod::Trf,
            tr_solver,
            ..Default::default()
        };
        // The free minimum solves 5x = 12. SciPy 1.17.1 indexes a missing
        // second column there. Its bounded solution reaches the upper limit.
        for (lower, upper, x, cost) in [
            (f64::NEG_INFINITY, f64::INFINITY, 2.4, 0.1),
            (0.0, 1.5, 1.5, 2.125),
        ] {
            let fit = least_squares_with_jacobian(
                |x, f| {
                    f[0] = x[0] - 2.0;
                    f[1] = 2.0 * x[0] - 5.0;
                },
                JacobianSource::SparseFiniteDifference(&pattern),
                2,
                &[1.0],
                (&[lower], &[upper]),
                &options,
            )
            .unwrap();
            assert_ne!(fit.status, 0);
            compare(&fit, &fit.x, &[x], cost);
        }
    }
}

#[test]
fn dogbox_evaluates_the_point_on_the_bound() {
    let pattern = JacobianSparsity::from_csr(1, &[0, 1], &[0]).unwrap();
    for source in [
        JacobianSource::FiniteDifference,
        JacobianSource::SparseFiniteDifference(&pattern),
    ] {
        // Rounding gives 1 + (0.3 - 1) > 0.3. The active bound sets x exactly.
        let fit = least_squares_with_jacobian(
            |x, f| f[0] = x[0],
            source,
            1,
            &[1.],
            (&[0.3], &[2.]),
            &LeastSquaresOptions {
                method: LeastSquaresMethod::Dogbox,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fit.x, [0.3]);
        assert_eq!(fit.residuals, fit.x);
        assert_eq!(fit.cost, 0.5 * 0.3 * 0.3);
    }
}

#[test]
fn dogbox_keeps_optimizing_after_newton_lands_on_a_bound() {
    let pattern = JacobianSparsity::from_csr(2, &[0, 1, 3], &[0, 0, 1]).unwrap();
    for source in [
        JacobianSource::FiniteDifference,
        JacobianSource::SparseFiniteDifference(&pattern),
    ] {
        // The first Newton step lands at [1, 0] without clipping. Only b can
        // reduce the cost further. At a = 1, the second residual is b + 0.5.
        let fit = least_squares_with_jacobian(
            |x, f| {
                let (a, b) = (x[0], x[1]);
                let t = (2.0 * a - 0.5).clamp(0.0, 1.0);
                f[0] = a - 1.0 - 0.25 * a.powi(3);
                f[1] = b + 0.5 * t * t * (3.0 - 2.0 * t);
            },
            source,
            2,
            &[0.; 2],
            (&[f64::NEG_INFINITY; 2], &[1., f64::INFINITY]),
            &LeastSquaresOptions {
                method: LeastSquaresMethod::Dogbox,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(fit.x, [1., -0.5]);
        assert_eq!(fit.cost, 0.03125);
        assert_eq!(fit.optimality, 0.);
    }
}
