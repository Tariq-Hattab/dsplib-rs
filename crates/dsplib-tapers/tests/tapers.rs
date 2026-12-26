// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of the public taper shapes and sampling modes.

use dsplib_tapers::{Sampling, Window};

#[test]
fn impossible_window_sizes_return_errors_before_allocation() {
    use dsplib_tapers::{
        DpssNorm, Interp1dKind, dpss, dpss_interpolated, dpss_interpolated_with, dpss_windows,
    };

    for sampling in [Sampling::Symmetric, Sampling::Periodic] {
        assert!(Window::Hann.values(usize::MAX, sampling).is_err());
        assert!(dpss_windows(usize::MAX, 1.0, 1, sampling, DpssNorm::UnitEnergy).is_err());
    }
    let taylor = Window::Taylor {
        sidelobes: usize::MAX,
        sidelobe_db: 30.0,
        normalize: true,
    };
    assert!(taylor.values(8, Sampling::Symmetric).is_err());
    assert!(dpss(usize::MAX / 2, 1.0, 3).is_err());
    assert!(dpss_interpolated(usize::MAX, 1.0, 2, 8).is_err());
    assert!(dpss_interpolated_with(usize::MAX, 1.0, 2, 8, Interp1dKind::Linear).is_err());
}

const ALL: [Window; 10] = [
    Window::Rectangular,
    Window::Bartlett,
    Window::Hann,
    Window::Hamming,
    Window::Blackman,
    Window::BlackmanHarris,
    Window::Nuttall,
    Window::FlatTop,
    Window::Kaiser { beta: 8.6 },
    Window::Tukey { alpha: 0.5 },
];

#[test]
fn a_periodic_window_is_the_next_longer_symmetric_window_without_its_last_value() {
    for window in ALL {
        for length in [2_usize, 3, 8, 9, 64, 65] {
            let symmetric = window.values(length, Sampling::Symmetric).unwrap();
            assert_eq!(symmetric.len(), length);
            for index in 0..length / 2 {
                let left = symmetric[index];
                let right = symmetric[length - 1 - index];
                assert!(
                    (left - right).abs() < 1e-12,
                    "{window:?} at {length} is not symmetric: {left} vs {right}"
                );
            }
            // The periodic form is the symmetric form of `length + 1` without its
            // final value. The two are equal to the last bit.
            let periodic = window.values(length, Sampling::Periodic).unwrap();
            let longer = window.values(length + 1, Sampling::Symmetric).unwrap();
            assert_eq!(periodic, longer[..length], "{window:?} at {length}");
        }
    }
}

#[test]
fn rectangular_is_flat_and_parametric_windows_reach_their_limits() {
    let length = 17;
    let flat = vec![1.0; length];
    assert_eq!(
        Window::Rectangular
            .values(length, Sampling::Symmetric)
            .unwrap(),
        flat
    );
    // A Kaiser with beta zero and a Tukey with alpha zero are rectangular.
    assert_eq!(
        Window::Kaiser { beta: 0.0 }
            .values(length, Sampling::Symmetric)
            .unwrap(),
        flat
    );
    assert_eq!(
        Window::Tukey { alpha: 0.0 }
            .values(length, Sampling::Symmetric)
            .unwrap(),
        flat
    );
    // A Tukey with alpha one is a Hann window.
    let tukey = Window::Tukey { alpha: 1.0 }
        .values(length, Sampling::Symmetric)
        .unwrap();
    let hann = Window::Hann.values(length, Sampling::Symmetric).unwrap();
    for (left, right) in tukey.iter().zip(&hann) {
        assert!((left - right).abs() < 1e-12, "{left} vs {right}");
    }
}

#[test]
fn the_kaiser_rule_follows_its_formula_and_rises_with_attenuation() {
    // Kaiser's empirical formula: beta is 0.1102 (A - 8.7) above an attenuation A
    // of 50 dB, and zero at or below 21 dB.
    let beta = |db: f64| match Window::kaiser_for(db).unwrap() {
        Window::Kaiser { beta } => beta,
        other => panic!("{other:?}"),
    };
    assert!((beta(60.0) - 0.1102 * (60.0 - 8.7)).abs() < 1e-12);
    assert!(beta(21.0) == 0.0, "at or below 21 dB no taper is needed");
    assert!(beta(10.0) == 0.0);
    // It is monotonic: more attenuation never yields a weaker taper.
    let mut previous = 0.0;
    for db in [21.0_f64, 30.0, 40.0, 50.0, 50.1, 60.0, 80.0, 120.0] {
        let value = beta(db);
        assert!(
            value >= previous,
            "{db} dB gave beta {value} after {previous}"
        );
        previous = value;
    }
    assert!(Window::kaiser_for(0.0).is_err());
    assert!(Window::kaiser_for(f64::NAN).is_err());
}

#[test]
fn a_window_of_one_is_unity_and_a_window_of_zero_is_rejected() {
    for window in ALL {
        assert_eq!(window.values(1, Sampling::Symmetric).unwrap(), vec![1.0]);
        assert_eq!(window.values(1, Sampling::Periodic).unwrap(), vec![1.0]);
        assert!(window.values(0, Sampling::Symmetric).is_err());
    }
}

#[test]
fn out_of_range_parameters_are_rejected() {
    assert!(
        Window::Kaiser { beta: -1.0 }
            .values(8, Sampling::Symmetric)
            .is_err()
    );
    assert!(
        Window::Kaiser { beta: f64::NAN }
            .values(8, Sampling::Symmetric)
            .is_err()
    );
    assert!(
        Window::Tukey { alpha: -0.1 }
            .values(8, Sampling::Symmetric)
            .is_err()
    );
    assert!(
        Window::Tukey { alpha: 1.1 }
            .values(8, Sampling::Symmetric)
            .is_err()
    );
}
