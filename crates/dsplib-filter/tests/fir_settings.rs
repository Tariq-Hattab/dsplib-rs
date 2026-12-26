// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of FIR tap limits, FFT lengths and phase settings.

use std::sync::atomic::AtomicBool;

use dsplib_filter::{
    BandRequest, DEFAULT_FIR_TAP_LIMIT, FirApplyOptions, FirBand, FirDesign, FirDesignMethod,
    FirFftLength, FirPadding, MinimumPhaseMethod, PhaseMode, Planar, Window, equiripple_length,
    equiripple_length_at_least, fir_segment, fir_segment_with, kaiser_length,
    kaiser_length_at_least, minimum_phase_with,
};

#[test]
fn a_transition_can_use_the_full_odd_tap_limit() {
    // MNE 1.11.0 create_filter at 100 Hz with a 10 Hz pass edge and a 30 Hz transition.
    let design = dsplib_filter::MultibandWindowedSinc {
        taps: 11,
        frequencies_hz: vec![0., 10., 40., 50.],
        gains: vec![1., 1., 0., 0.],
        window: Window::Hamming,
        sample_rate_hz: 100.,
        max_taps: 11,
    };
    let expected = [
        0.0050603171248448505,
        -3.2506154907344878e-18,
        -0.04194287943134475,
        1.3210434491046798e-17,
        0.2884848263026376,
        0.4967954720077247,
    ];
    let taps = design.coefficients().unwrap();
    assert_eq!(taps.len(), 11);
    for (index, value) in taps.iter().enumerate() {
        let reference = expected[index.min(10 - index)];
        assert!((value - reference).abs() <= f64::EPSILON);
    }
}

#[test]
fn unrepresentable_tap_and_grid_lengths_are_rejected() {
    let request = BandRequest {
        taps: Some(usize::MAX),
        max_taps: usize::MAX,
        ..BandRequest::lowpass(40.0)
    };
    let mut design = request
        .frequency_sampling_design(500.0, PhaseMode::Zero)
        .unwrap();
    assert_eq!(design.grid_points(), usize::MAX);
    assert!(design.coefficients().is_err());
    design.taps = 101;
    design.grid_size = Some(usize::MAX);
    assert!(design.coefficients().is_err());
    for method in [
        FirDesignMethod::WindowedSinc,
        FirDesignMethod::FrequencySampling,
    ] {
        assert!(
            request
                .design_taps(500.0, method, PhaseMode::MinimumHalf)
                .is_err()
        );
    }
    assert!(request.resolve(500.0).unwrap().coefficients().is_err());
}

#[test]
fn design_buffers_must_fit_even_with_an_unlimited_tap_count() {
    let least_squares = dsplib_filter::LeastSquaresFir {
        taps: usize::MAX,
        bands_hz: vec![[0.0, 40.0]],
        gains: vec![[1.0, 1.0]],
        weights: vec![],
        sample_rate_hz: 500.0,
        max_taps: usize::MAX,
    };
    assert!(least_squares.coefficients().is_err());
    let equiripple = dsplib_filter::EquirippleDesign::for_band(
        FirBand::Lowpass { cutoff_hz: 40.0 },
        usize::MAX,
        10.0,
        500.0,
        (1.0, 1.0),
        usize::MAX,
    );
    assert!(equiripple.is_err());
}

#[test]
fn a_zero_width_transition_is_a_step_only_for_frequency_sampling() {
    // MNE 1.11.0 creates a 661-tap firwin2 filter and rejects firwin at these edges.
    let request = BandRequest::bandstop(1.0, 3.0);
    let phase = PhaseMode::Zero;
    assert!(
        request
            .design_taps(100.0, FirDesignMethod::WindowedSinc, phase)
            .is_err()
    );
    let taps = request
        .design_taps(100.0, FirDesignMethod::FrequencySampling, phase)
        .unwrap();
    assert_eq!(taps.len(), 661);
}

fn signal(frames: usize) -> Vec<f64> {
    (0..frames)
        .map(|index| ((index * 7919) % 1013) as f64 / 101.0 - 5.0)
        .collect()
}

fn lowpass(taps: usize) -> Vec<f64> {
    FirDesign {
        taps,
        band: FirBand::Lowpass { cutoff_hz: 40.0 },
        window: Window::Hamming,
        sample_rate_hz: 500.0,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    }
    .coefficients()
    .unwrap()
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |most, (x, y)| most.max((x - y).abs()))
}

#[test]
fn the_fir_fft_length_changes_only_rounding() {
    let cancel = AtomicBool::new(false);
    let taps = lowpass(51);
    // Padding extends 20 frames to 58, below the block boundary of `2 * 51 - 1`. The 4000 frames
    // span several blocks.
    for frames in [20, 4000] {
        let x = signal(frames);
        let input = Planar::new(&x, 1).unwrap();
        let run = |n_fft| {
            let options = FirApplyOptions {
                n_fft,
                ..FirApplyOptions::default()
            };
            let modes = (PhaseMode::Zero, FirPadding::ReflectLimited);
            fir_segment_with(input, &taps, modes, &options, &cancel).map(|out| out.into_samples())
        };
        let default = fir_segment(
            input,
            &taps,
            PhaseMode::Zero,
            FirPadding::ReflectLimited,
            &cancel,
        )
        .unwrap()
        .into_samples();
        assert_eq!(default, run(FirFftLength::PowerOfTwo).unwrap());
        for n_fft in [
            FirFftLength::PowerOfTwoOrFastLength,
            FirFftLength::Given(101),
            FirFftLength::Given(105),
        ] {
            let other = run(n_fft).unwrap();
            let difference = largest_difference(&default, &other);
            assert!(difference <= 1e-13, "{frames} {n_fft:?} {difference:e}");
        }
        assert!(run(FirFftLength::Given(100)).is_err());
    }
}

#[test]
fn the_symmetry_tolerance_and_the_minimum_phase_grid_are_settings() {
    let cancel = AtomicBool::new(false);
    let x = signal(600);
    let input = Planar::new(&x, 1).unwrap();
    let mut taps = lowpass(51);
    let peak = taps.iter().fold(0.0_f64, |most, tap| most.max(tap.abs()));
    taps[3] += 1e-6 * peak;
    let zero = (PhaseMode::Zero, FirPadding::ReflectLimited);
    let strict = FirApplyOptions::default();
    assert!(fir_segment_with(input, &taps, zero, &strict, &cancel).is_err());
    let loose = FirApplyOptions {
        symmetry_tolerance: 1e-5,
        ..strict
    };
    assert!(fir_segment_with(input, &taps, zero, &loose, &cancel).is_ok());
    let negative = FirApplyOptions {
        symmetry_tolerance: -1.0,
        ..strict
    };
    assert!(fir_segment_with(input, &taps, zero, &negative, &cancel).is_err());

    let taps = lowpass(51);
    let gridded = FirApplyOptions {
        minimum_phase_n_fft: Some(4096),
        ..strict
    };
    for (phase, half) in [(PhaseMode::Minimum, false), (PhaseMode::MinimumHalf, true)] {
        let modes = (phase, FirPadding::ReflectLimited);
        let got = fir_segment_with(input, &taps, modes, &gridded, &cancel).unwrap();
        let converted =
            minimum_phase_with(&taps, MinimumPhaseMethod::Homomorphic, Some(4096), half).unwrap();
        // MNE pads minimum-phase filters by the design's length, so the
        // comparison runs on zero padding, which no length changes.
        let zeros = (phase, FirPadding::Zeros);
        let got_zeros = fir_segment_with(input, &taps, zeros, &gridded, &cancel).unwrap();
        let forward = fir_segment(
            input,
            &converted,
            PhaseMode::Forward,
            FirPadding::Zeros,
            &cancel,
        )
        .unwrap();
        assert_eq!(got_zeros.samples(), forward.samples(), "{phase:?}");
        let default =
            fir_segment(input, &taps, phase, FirPadding::ReflectLimited, &cancel).unwrap();
        assert_ne!(got.samples(), default.samples(), "{phase:?}");
    }
}

#[test]
fn the_tap_floors_and_the_tap_limit_are_settings() {
    for (transition, attenuation) in [(4.0, 60.0), (40.0, 20.0), (240.0, 8.0)] {
        assert_eq!(
            kaiser_length(transition, attenuation, 500.0, DEFAULT_FIR_TAP_LIMIT).unwrap(),
            kaiser_length_at_least(transition, attenuation, 500.0, 3, DEFAULT_FIR_TAP_LIMIT)
                .unwrap()
        );
    }
    // Kaiser's rule never gives under two taps, so three is its least odd length.
    assert_eq!(
        kaiser_length_at_least(240.0, 8.0, 500.0, 1, DEFAULT_FIR_TAP_LIMIT)
            .unwrap()
            .0,
        3
    );
    assert_eq!(
        kaiser_length_at_least(240.0, 8.0, 500.0, 9, DEFAULT_FIR_TAP_LIMIT)
            .unwrap()
            .0,
        9
    );
    assert_eq!(
        equiripple_length(10.0, 1.0, 40.0, 500.0, DEFAULT_FIR_TAP_LIMIT).unwrap(),
        equiripple_length_at_least(10.0, 1.0, 40.0, 500.0, 3, DEFAULT_FIR_TAP_LIMIT).unwrap()
    );
    let free =
        equiripple_length_at_least(10.0, 1.0, 40.0, 500.0, 1, DEFAULT_FIR_TAP_LIMIT).unwrap();
    assert_eq!(
        equiripple_length_at_least(10.0, 1.0, 40.0, 500.0, free + 4, DEFAULT_FIR_TAP_LIMIT)
            .unwrap(),
        free + 4
    );

    assert_eq!(DEFAULT_FIR_TAP_LIMIT, 1 << 20);
    let design = |taps, max_taps| FirDesign {
        taps,
        band: FirBand::Lowpass { cutoff_hz: 40.0 },
        window: Window::Hamming,
        sample_rate_hz: 500.0,
        max_taps,
    };
    // A low-pass builds at either parity.
    assert!(design(4095, 4096).coefficients().is_ok());
    assert!(design(4096, 4096).coefficients().is_ok());
    assert!(design(4097, 4096).coefficients().is_err());
    assert!(design(4097, DEFAULT_FIR_TAP_LIMIT).coefficients().is_ok());

    // A derived length is rejected past its `max_taps`.
    let (kaiser, _) = kaiser_length(4.0, 60.0, 500.0, DEFAULT_FIR_TAP_LIMIT).unwrap();
    assert!(kaiser_length(4.0, 60.0, 500.0, kaiser).is_ok());
    assert!(kaiser_length(4.0, 60.0, 500.0, kaiser - 1).is_err());
    let equiripple = equiripple_length(10.0, 1.0, 40.0, 500.0, DEFAULT_FIR_TAP_LIMIT).unwrap();
    assert!(equiripple_length(10.0, 1.0, 40.0, 500.0, equiripple).is_ok());
    assert!(equiripple_length(10.0, 1.0, 40.0, 500.0, equiripple - 1).is_err());
    let request = |taps, max_taps| BandRequest {
        taps: Some(taps),
        max_taps,
        ..BandRequest::lowpass(40.0)
    };
    assert!(request(4097, 4096).resolve(500.0).is_err());
    assert_eq!(
        request(4097, 4097).resolve(500.0).unwrap().design.max_taps,
        4097
    );

    // A larger `max_taps` allows a length above the default. No filter is built.
    assert!(kaiser_length(1e-3, 60.0, 1000.0, DEFAULT_FIR_TAP_LIMIT).is_err());
    let (long, _) = kaiser_length(1e-3, 60.0, 1000.0, 1 << 23).unwrap();
    assert!(long > DEFAULT_FIR_TAP_LIMIT);
    let above = DEFAULT_FIR_TAP_LIMIT + 1;
    assert!(
        request(above, DEFAULT_FIR_TAP_LIMIT)
            .resolve(500.0)
            .is_err()
    );
    assert_eq!(
        request(above, 1 << 21).resolve(500.0).unwrap().design.taps,
        above
    );

    // A stored design or request without `max_taps` reads with the default.
    let stored = design(101, DEFAULT_FIR_TAP_LIMIT);
    let mut json = serde_json::to_value(&stored).unwrap();
    assert_eq!(json["max_taps"], 1 << 20);
    json.as_object_mut().unwrap().remove("max_taps");
    assert_eq!(serde_json::from_value::<FirDesign>(json).unwrap(), stored);
    let stored = BandRequest::lowpass(40.0);
    let mut json = serde_json::to_value(&stored).unwrap();
    json.as_object_mut().unwrap().remove("max_taps");
    assert_eq!(serde_json::from_value::<BandRequest>(json).unwrap(), stored);
}
