// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Sparse NMF against scikit-learn 1.9.1 with SciPy 1.17.1 CSR input.

use dsplib_decomposition::{BetaLoss, Nmf, NmfCsr, NmfInit, NmfOptions, NmfSolver};

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(a.is_finite(), "nonfinite NMF output {a}");
        assert!((a - b).abs() < 1e-9, "{a} versus {b}");
    }
}

#[test]
fn sparse_fit_and_new_rows_match_sklearn() {
    let x = NmfCsr::new(
        5,
        4,
        &[0, 2, 4, 4, 6, 8],
        &[0, 2, 1, 3, 0, 1, 2, 3],
        &[2., 1., 3., 1., 1., 1., 3., 2.],
    )
    .unwrap();
    let y = NmfCsr::new(2, 4, &[0, 2, 4], &[0, 3, 1, 2], &[1., 2., 1., 1.]).unwrap();
    let dense = [
        2., 0., 1., 0., 0., 3., 0., 1., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0., 3., 2.,
    ];
    let fresh = [1., 0., 0., 2., 0., 1., 1., 0.];
    let cd = NmfSolver::CoordinateDescent;
    let mu = NmfSolver::MultiplicativeUpdate;
    // NMF.fit_transform(x) with random_state=7 and 12 iterations. Each row
    // stores W, H, reconstruction_err_ and transform(y) in row-major order.
    for (solver, beta, init, expected_w, expected_h, error, projected) in [
        (
            cd,
            2.,
            NmfInit::Random,
            [
                0.0017551400068397138,
                0.5059588903140231,
                1.8081007538097607,
                0.00018163975266484274,
                0.0,
                0.0,
                0.603554764267662,
                0.0,
                0.0,
                1.5195871464297783,
            ],
            [
                0.16694213531208268,
                1.6589626579811048,
                0.0,
                0.49722163784857243,
                0.3944092291402086,
                0.0,
                1.9744424331501906,
                1.1846338392949656,
            ],
            2.2360694295853847,
            [
                0.28139775980958337,
                0.4726476146239096,
                0.48226223822388975,
                0.3039253798810681,
            ],
        ),
        (
            cd,
            2.,
            NmfInit::Auto,
            [
                0.35494607848202664,
                0.00020954003579883683,
                3.844581691964501e-05,
                1.4937736756756683,
                0.0,
                0.0,
                0.0,
                0.4980267357842941,
                1.0651979953950508,
                0.0,
            ],
            [
                0.5631023163734138,
                0.0,
                2.8164729036916465,
                1.6899083445579457,
                0.20100569184243552,
                2.0082951144125376,
                0.0,
                0.6023863353598246,
            ],
            2.236068020565827,
            [
                0.331376313391398,
                0.23237510973899814,
                0.21303763662681624,
                0.398355867301152,
            ],
        ),
        (
            mu,
            2.,
            NmfInit::Random,
            [
                0.1949737765857434,
                0.3960021430597747,
                1.5768549298385404,
                0.048488787167289694,
                0.0,
                0.0,
                0.591040898006852,
                2.2836994030075258e-36,
                0.07729289416351605,
                1.9138909207029868,
            ],
            [
                0.3406458550050481,
                1.847914580342791,
                0.04825580046110628,
                0.49500831887297425,
                1.1491592830045353e-09,
                1.4589525641287448e-07,
                1.5994380525162917,
                0.9765546140905825,
            ],
            2.312035799896786,
            [
                0.2762202576935864,
                0.5120544869282815,
                0.4448330225853207,
                0.3844319159916289,
            ],
        ),
        (
            mu,
            1.,
            NmfInit::Random,
            [
                2.1323362917157134,
                1.180763064847027e-05,
                2.1435693384875294,
                0.6235335155623464,
                0.0,
                0.0,
                1.4215663593977697,
                4.2739396889235175e-35,
                0.00047098641259535757,
                3.1672498314762736,
            ],
            [
                0.5265057956229071,
                0.7020067776752413,
                0.175514898686977,
                0.0027560597422571073,
                0.0,
                1.4276770947403083e-06,
                0.7913712014076187,
                0.7872480593086808,
            ],
            3.254835033675759,
            [
                0.7136449769996805,
                1.2644304065774814,
                0.9463294397817272,
                0.423609885163003,
            ],
        ),
        (
            mu,
            1.5,
            NmfInit::Random,
            [
                0.9068896348086154,
                0.03168795051611778,
                1.5238288109806473,
                0.11657227381694096,
                0.0,
                0.0,
                0.8203474552533733,
                4.7240743492858155e-35,
                0.020600500527425267,
                2.252223938928787,
            ],
            [
                0.8051008024186901,
                1.3203839758459313,
                0.22236219344521385,
                0.29046662031143783,
                6.2500649944028886e-21,
                3.122246038195542e-06,
                1.3170050027724607,
                0.9039701082286979,
            ],
            2.8136122419775744,
            [
                0.4613547454696683,
                0.6767206063231391,
                0.4830476986863298,
                0.38962073188387936,
            ],
        ),
    ] {
        let options = NmfOptions {
            n_components: Some(2),
            random_state: 7,
            max_iter: 12,
            tol: 0.0,
            solver,
            beta_loss: BetaLoss::Beta(beta),
            init,
            ..NmfOptions::default()
        };
        let (model, w) = Nmf::fit_transform_csr(x, &options).unwrap();
        assert_eq!(model.n_iter, 12);
        close(&w, &expected_w);
        close(&model.components, &expected_h);
        close(&[model.reconstruction_err], &[error]);
        assert_eq!(&w[4..6], &[0., 0.]);
        close(&model.transform_csr(y).unwrap().w, &projected);
        let (full, weights) = Nmf::fit_transform(&dense, 5, 4, &options).unwrap();
        close(&weights, &w);
        close(&full.components, &model.components);
        close(
            &full.transform_csr(y).unwrap().w,
            &model.transform(&fresh).unwrap().w,
        );
    }
}

#[test]
fn sparse_auto_handles_wide_and_empty_matrices() {
    let options = NmfOptions {
        n_components: Some(2),
        random_state: 7,
        max_iter: 12,
        tol: 0.0,
        ..Default::default()
    };
    // scikit-learn on the transpose of the five-sample test matrix.
    let wide = NmfCsr::new(
        4,
        5,
        &[0, 2, 4, 6, 8],
        &[0, 3, 1, 3, 0, 4, 1, 4],
        &[2., 1., 3., 1., 1., 3., 1., 2.],
    )
    .unwrap();
    let (model, w) = Nmf::fit_transform_csr(wide, &options).unwrap();
    close(
        &[w[0], model.components[0], model.reconstruction_err],
        &[0.14874036618569922, 1.3439256340994168, 2.2360679991018264],
    );
    let zeros = NmfCsr::new(2, 4, &[0, 0, 0], &[], &[]).unwrap();
    let (model, w) = Nmf::fit_transform_csr(zeros, &options).unwrap();
    assert_eq!(model.reconstruction_err, 0.);
    assert_eq!(model.components, [0.; 8]);
    assert_eq!(w, [0.; 4]);
}

#[test]
fn invalid_offsets_indices_and_values_are_rejected() {
    for offsets in [&[0, 1][..], &[1, 1, 2], &[0, 3, 2], &[0, 0, 1], &[0, 1, 3]] {
        assert!(NmfCsr::new(2, 2, offsets, &[0, 1], &[1., 1.]).is_err());
    }
    for cols in [&[0, 0][..], &[1, 0], &[0, 2], &[0]] {
        assert!(NmfCsr::new(1, 2, &[0, 2], cols, &[1., 1.]).is_err());
    }
    for value in [f64::NAN, f64::INFINITY, -1.] {
        assert!(NmfCsr::new(1, 1, &[0, 1], &[0], &[value]).is_err());
    }
    assert!(NmfCsr::new(usize::MAX, 2, &[], &[], &[]).is_err());
    assert!(NmfCsr::new(0, 2, &[0], &[], &[]).is_err());
    assert!(NmfCsr::new(1, 0, &[0, 0], &[], &[]).is_err());
}

#[test]
fn nonpositive_beta_rejects_implicit_and_stored_zeros() {
    let options = NmfOptions {
        n_components: Some(1),
        init: NmfInit::Random,
        solver: NmfSolver::MultiplicativeUpdate,
        beta_loss: BetaLoss::ItakuraSaito,
        ..NmfOptions::default()
    };
    let positive = NmfCsr::new(1, 2, &[0, 2], &[0, 1], &[1., 2.]).unwrap();
    let (model, _) = Nmf::fit_transform_csr(positive, &options).unwrap();
    for x in [
        NmfCsr::new(1, 2, &[0, 1], &[0], &[1.]).unwrap(),
        NmfCsr::new(1, 2, &[0, 2], &[0, 1], &[1., 0.]).unwrap(),
    ] {
        assert!(Nmf::fit_transform_csr(x, &options).is_err());
        assert!(model.transform_csr(x).is_err());
    }
    let mismatch = NmfCsr::new(1, 1, &[0, 1], &[0], &[1.]).unwrap();
    assert!(model.transform_csr(mismatch).is_err());
}

#[test]
fn sparse_error_retains_large_and_small_residuals() {
    // The best rank-one approximation to diag(a, a) has error a.
    let fit = |x, factor: [f64; 2]| {
        let options = NmfOptions {
            n_components: Some(1),
            max_iter: 1,
            init: NmfInit::Custom {
                w: factor.to_vec(),
                h: factor.to_vec(),
            },
            ..Default::default()
        };
        Nmf::fit_transform_csr(x, &options)
            .unwrap()
            .0
            .reconstruction_err
    };
    let large = NmfCsr::new(2, 2, &[0, 1, 2], &[0, 1], &[1e200, 1e200]).unwrap();
    assert!((fit(large, [1e100; 2]) / 1e200 - 1.0).abs() < 1e-12);
    let small = NmfCsr::new(2, 2, &[0, 1, 2], &[0, 1], &[1., 1e-200]).unwrap();
    assert_eq!(fit(small, [1., 0.]), 1e-200);
    // Only the implicit zero at (1, 1) differs from the rank-one fit.
    let near = NmfCsr::new(2, 2, &[0, 2, 3], &[0, 1, 0], &[1., 1e-10, 1e-10]).unwrap();
    assert_eq!(fit(near, [1., 1e-10]), 1e-10 * 1e-10);
}

#[test]
fn wide_sparse_fit_needs_only_small_factors() {
    let mut offsets = vec![2; 10_001];
    offsets[0] = 0;
    let x = NmfCsr::new(10_000, 20_000, &offsets, &[0, 19_999], &[1., 2.]).unwrap();
    let options = NmfOptions {
        n_components: Some(1),
        max_iter: 2,
        init: NmfInit::Random,
        ..Default::default()
    };
    let (model, w) = Nmf::fit_transform_csr(x, &options).unwrap();
    assert_eq!(model.components.len(), 20_000);
    assert_eq!(w.len(), 10_000);
    assert!((w[0] * model.components[19_999] - 2.).abs() < 1e-10);
    assert!(w[1..].iter().all(|&value| value == 0.));
}
