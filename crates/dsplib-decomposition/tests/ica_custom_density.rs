// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A smooth absolute value as a custom Picard density.

use dsplib_decomposition::{
    DspError, IcaMethod, IcaOptions, IcaStart, PicardDensity, PicardSourceDensity, Planar,
    ica_decomposition_with_picard_density, ica_with_picard_density,
};

const SAMPLES: [f64; 24] = [
    1., -1., 3., 2., 4., -2., 8., 0., 1., -2., -1., -3., 4., 2., 0., -3., 4., 1., -1., 3., 0., -1.,
    1., 2.,
];

struct Smooth;

impl PicardSourceDensity for Smooth {
    fn negative_log_density(&self, x: f64) -> f64 {
        x.hypot(1.0)
    }

    fn score(&self, x: f64) -> (f64, f64) {
        let h = x.hypot(1.0);
        (x / h, h.recip().powi(3))
    }
}

fn options(ortho: bool, extended: bool) -> IcaOptions {
    let mut options = IcaOptions::new(IcaMethod::Picard {
        density: PicardDensity::Tanh,
        ortho,
        extended,
    });
    options.start = IcaStart::Identity;
    options
}

#[test]
fn smooth_absolute_matches_python_picard() {
    // python-picard 0.8.2, NumPy 1.26.4 and SciPy 1.17.1. The negative
    // log-density is h = np.hypot(1, x). The derivatives are x/h and h**-3.

    // K, W, _, n = picard.picard(X, fun=Smooth(), ortho=ortho, extended=extended,
    //     fastica_it=steps, w_init=np.eye(2), random_state=0, return_n_iter=True)
    // X is SAMPLES in two rows. Sort W @ K by decreasing back-projected variance.
    let block = Planar::new(&SAMPLES, 2).unwrap();
    let cases = [
        (
            true,
            false,
            None,
            4,
            [
                0.3152344353417937,
                -0.10963720568775856,
                0.1339574342419082,
                0.48570601761123156,
            ],
        ),
        (
            true,
            true,
            Some(3),
            5,
            [
                -0.31219919605631163,
                0.12033694821935244,
                0.14088649827335317,
                0.48316629777751946,
            ],
        ),
        (
            false,
            false,
            None,
            13,
            [
                0.48872792663030157,
                -0.15160837638029376,
                0.21130826897123509,
                0.7813614608549787,
            ],
        ),
        (
            false,
            true,
            None,
            22,
            [
                0.43522881886825787,
                0.38942297842794565,
                -0.17443666027183014,
                0.5934902772841595,
            ],
        ),
    ];
    for (ortho, extended, steps, iterations, expected) in cases {
        let mut opts = options(ortho, extended);
        opts.picard.fastica_iterations = steps;
        let result = ica_decomposition_with_picard_density(block, &opts, &Smooth).unwrap();
        let fit = result.fit;
        assert!(fit.converged);
        assert_eq!(
            fit.iterations, iterations,
            "ortho={ortho}, extended={extended}"
        );
        assert_eq!(fit.signs.is_some(), extended);
        assert_eq!(fit.unmixing.len(), expected.len());
        for (actual, reference) in fit.unmixing.iter().zip(expected) {
            assert!(
                (actual - reference).abs() < 5e-12,
                "ortho={ortho}, extended={extended}: {actual} vs {reference}"
            );
        }
        let whitening = [
            0.32457968879444177,
            -0.07206360102847884,
            0.10938632929227482,
            0.4926839654602026,
        ];
        let actual = result.whitening.unwrap();
        assert_eq!(actual.len(), whitening.len());
        for (value, reference) in actual.iter().zip(whitening) {
            assert!((value - reference).abs() < 1e-13);
        }
    }
}

#[test]
fn extended_first_step_cancels_an_additive_constant() {
    struct Shifted;
    impl PicardSourceDensity for Shifted {
        fn negative_log_density(&self, x: f64) -> f64 {
            Smooth.negative_log_density(x) - 5.0
        }

        fn score(&self, x: f64) -> (f64, f64) {
            Smooth.score(x)
        }
    }

    let block = Planar::new(&SAMPLES, 2).unwrap();
    for (ortho, steps) in [(true, Some(2)), (false, None)] {
        let mut opts = options(ortho, true);
        opts.picard.fastica_iterations = steps;
        opts.max_iterations = Some(1);
        let base = ica_with_picard_density(block, &opts, &Smooth).unwrap();
        assert!(base.signs.as_ref().unwrap().contains(&-1.0));
        let shifted = ica_with_picard_density(block, &opts, &Shifted).unwrap();
        assert_eq!(shifted, base);
    }
}

#[test]
fn custom_density_requires_picard_and_owns_its_parameters() {
    let block = Planar::new(&SAMPLES, 2).unwrap();
    let other = IcaOptions::new(IcaMethod::Infomax { extended: false });
    let mut alpha = options(true, false);
    alpha.picard.alpha = Some(1.0);
    for opts in [other, alpha] {
        assert!(matches!(
            ica_with_picard_density(block, &opts, &Smooth),
            Err(DspError::Invalid(_))
        ));
    }
    let mut opts = options(true, false);
    let expected = ica_with_picard_density(block, &opts, &Smooth).unwrap();
    opts.method = IcaMethod::Picard {
        density: PicardDensity::Cube,
        ortho: true,
        extended: false,
    };
    assert_eq!(
        ica_with_picard_density(block, &opts, &Smooth).unwrap(),
        expected
    );
}

#[test]
fn nonfinite_density_outputs_fail_in_the_solver_and_warm_start() {
    struct Invalid(f64, f64, f64);
    impl PicardSourceDensity for Invalid {
        fn negative_log_density(&self, _: f64) -> f64 {
            self.0
        }
        fn score(&self, _: f64) -> (f64, f64) {
            (self.1, self.2)
        }
    }
    let block = Planar::new(&SAMPLES, 2).unwrap();
    let mut opts = options(true, true);
    for density in [
        Invalid(f64::NAN, 1.0, 1.0),
        Invalid(1.0, f64::INFINITY, 1.0),
        Invalid(1.0, 1.0, f64::NEG_INFINITY),
    ] {
        for steps in [None, Some(1)] {
            opts.picard.fastica_iterations = steps;
            assert!(matches!(
                ica_with_picard_density(block, &opts, &density),
                Err(DspError::NonFinite(_))
            ));
        }
    }
}
