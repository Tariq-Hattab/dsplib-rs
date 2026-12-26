// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Smoothing, despiking, detrending, denoising, resampling, filtering and source separation against
//! SciPy, PyWavelets, scikit-image, meegkit, MNE and MATLAB, on an EEG recording.
//! `crates/dsplib/scripts/make_reference_preproc.py` writes the reference.

#![cfg(all(
    feature = "resample",
    feature = "time-frequency",
    feature = "decomposition"
))]

mod common;
use dsplib::{
    BandRequest, DssWhitening, DwtMode, DwtWavelet, FftPadding, FirPadding, PhaseMode, Planar,
    RobustDetrend, SampleWindow, SavitzkyGolay, SavitzkyGolayBoundary, SegmentResampleMethod,
    Shrinkage, SignalBlockLimits, WaveletDenoise, WaveletThreshold, Window, cca_separation,
    centered_moving_average, fir_segment, hampel, read_window_aligned, resample_segment,
    robust_detrend, savitzky_golay, wavedec, wavelet_denoise,
};
use faer::Mat;
use serde::Deserialize;
use std::{collections::BTreeMap, sync::atomic::AtomicBool};

const BUNDLED_EEG: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/eeg_recording_samples.f64"
);

#[derive(Deserialize)]
struct Oracle {
    samples_sha256: String,
    cases: BTreeMap<String, Vec<f64>>,
}

fn oracle() -> Oracle {
    let oracle: Oracle = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/preprocessing_reference.json"
    )))
    .expect("parse the reference");
    // The digest of the decoded samples that the reference comes from.
    assert_eq!(
        oracle.samples_sha256,
        "0826df49c26ed25ec870d415c8adbc6bfee0bf14e959802514bbff34f556cc25"
    );
    oracle
}

/// Asserts that every value is within `tolerance` times the largest reference magnitude,
/// or `tolerance` when that magnitude is below one.
fn compare(oracle: &Oracle, name: &str, actual: &[f64], tolerance: f64) {
    let expected = &oracle.cases[name];
    assert_eq!(actual.len(), expected.len(), "{name}");
    let scale = expected.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    let worst = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0, f64::max);
    assert!(
        worst <= tolerance * scale,
        "{name}: worst difference {worst:e}, scale {scale:e}"
    );
    println!("{name}: max absolute difference {worst:e} (scale {scale:e})");
}

fn flags(values: &[bool]) -> Vec<f64> {
    values
        .iter()
        .map(|&flag| f64::from(u8::from(flag)))
        .collect()
}

#[test]
fn preprocessing_matches_reference_on_a_recording() {
    let oracle = oracle();
    let block = read_window_aligned(
        &mut common::open_samples(BUNDLED_EEG).unwrap(),
        &SampleWindow {
            channels: (0..8).collect(),
            start_sample: 0,
            sample_count: 1000,
        },
    )
    .unwrap();
    let x = Planar::new(&block.samples[..3000], 3).unwrap();
    let eight = Planar::new(&block.samples, 8).unwrap();
    let limits = SignalBlockLimits {
        max_channels: 8,
        max_frames: 1000,
        max_block_bytes: 1 << 20,
    };
    let cancel = AtomicBool::new(false);

    for (window, order, derivative, mode, boundary) in [
        (11, 3, 0, "interp", SavitzkyGolayBoundary::Interpolate),
        (11, 3, 1, "interp", SavitzkyGolayBoundary::Interpolate),
        (25, 5, 2, "interp", SavitzkyGolayBoundary::Interpolate),
        (25, 5, 0, "mirror", SavitzkyGolayBoundary::Mirror),
        (7, 2, 0, "nearest", SavitzkyGolayBoundary::Nearest),
        (9, 4, 1, "wrap", SavitzkyGolayBoundary::Wrap),
        (15, 3, 0, "constant", SavitzkyGolayBoundary::Constant(0.5)),
    ] {
        let settings = SavitzkyGolay {
            window,
            order,
            derivative,
            sample_interval: 1.0 / 500.0,
            boundary,
        };
        let smoothed = savitzky_golay(x, &limits, &settings, &cancel).unwrap();
        compare(
            &oracle,
            &format!("savgol_{window}_{order}_{derivative}_{mode}"),
            smoothed.samples(),
            1e-11,
        );
        if derivative == 0 && boundary == SavitzkyGolayBoundary::Interpolate {
            compare(
                &oracle,
                &format!("matlab_sgolay_{order}_{window}"),
                smoothed.samples(),
                1e-11,
            );
        }
    }
    let matlab_wide = SavitzkyGolay {
        window: 25,
        order: 5,
        derivative: 0,
        sample_interval: 1.0,
        boundary: SavitzkyGolayBoundary::Interpolate,
    };
    compare(
        &oracle,
        "matlab_sgolay_5_25",
        savitzky_golay(x, &limits, &matlab_wide, &cancel)
            .unwrap()
            .samples(),
        1e-11,
    );

    for (half_width, threshold) in [(3, 3.0), (5, 2.0), (1, 0.0)] {
        let despiked = hampel(x, &limits, half_width, threshold, &cancel).unwrap();
        let name = format!("matlab_hampel_{half_width}_{threshold}");
        compare(&oracle, &name, despiked.samples.samples(), 0.0);
        compare(
            &oracle,
            &format!("{name}_outliers"),
            &flags(&despiked.outliers),
            0.0,
        );
    }

    for (order, threshold) in [(1, 3), (3, 3), (5, 3), (1, 2), (3, 2)] {
        let settings = RobustDetrend {
            order,
            threshold: f64::from(threshold),
            iterations: 4,
            rank_threshold: 1e-7,
        };
        let detrended = robust_detrend(x, &limits, &settings, 5, &cancel).unwrap();
        let name = format!("robust_{order}_{threshold}");
        compare(&oracle, &name, detrended.samples.samples(), 1e-9);
        compare(
            &oracle,
            &format!("{name}_inliers"),
            &flags(&detrended.inliers),
            0.0,
        );
    }

    for (wavelet, name, level) in [
        (DwtWavelet::Daubechies(4), "db4", 5),
        (DwtWavelet::Symlet(8), "sym8", 3),
        (DwtWavelet::Coiflet(3), "coif3", 2),
        (DwtWavelet::Daubechies(1), "db1", 9),
        (DwtWavelet::Daubechies(20), "db20", 3),
    ] {
        let mut flat = Vec::new();
        for row in x.rows() {
            let coefficients = wavedec(row, wavelet, Some(level), DwtMode::Symmetric).unwrap();
            flat.extend(&coefficients.approximation);
            coefficients
                .details
                .iter()
                .for_each(|detail| flat.extend(detail));
        }
        compare(&oracle, &format!("wavedec_{name}_{level}"), &flat, 1e-12);
        // The energy of MATLAB's stored db20 filter differs from one by 2e-11.
        compare(
            &oracle,
            &format!("matlab_wavedec_{name}_{level}"),
            &flat,
            1e-10,
        );
    }
    for (wavelet, name, threshold, method, shrinkage, mode, levels) in [
        (
            DwtWavelet::Daubechies(4),
            "db4",
            WaveletThreshold::Bayes,
            "BayesShrink",
            Shrinkage::Soft,
            "soft",
            None,
        ),
        (
            DwtWavelet::Symlet(8),
            "sym8",
            WaveletThreshold::Bayes,
            "BayesShrink",
            Shrinkage::Hard,
            "hard",
            Some(3),
        ),
        (
            DwtWavelet::Daubechies(4),
            "db4",
            WaveletThreshold::Universal,
            "VisuShrink",
            Shrinkage::Soft,
            "soft",
            Some(4),
        ),
        (
            DwtWavelet::Coiflet(3),
            "coif3",
            WaveletThreshold::Universal,
            "VisuShrink",
            Shrinkage::Hard,
            "hard",
            None,
        ),
    ] {
        let settings = WaveletDenoise {
            wavelet,
            levels,
            threshold,
            shrinkage,
            sigma: None,
            mode: DwtMode::Symmetric,
            substitute: 0.0,
        };
        let levels = levels.map_or("None".to_string(), |l| l.to_string());
        compare(
            &oracle,
            &format!("denoise_{name}_{method}_{mode}_{levels}"),
            wavelet_denoise(x, &limits, &settings, &cancel)
                .unwrap()
                .samples(),
            1e-11,
        );
    }
    let matlab_denoise = WaveletDenoise {
        wavelet: DwtWavelet::Symlet(4),
        levels: Some(4),
        threshold: WaveletThreshold::UniversalOverCoefficients,
        shrinkage: Shrinkage::Soft,
        sigma: None,
        mode: DwtMode::Symmetric,
        substitute: 0.0,
    };
    compare(
        &oracle,
        "matlab_wdenoise_sym4_universal_soft_4",
        wavelet_denoise(x, &limits, &matlab_denoise, &cancel)
            .unwrap()
            .samples(),
        1e-11,
    );

    let separation = cca_separation(eight, &limits, &cancel).unwrap();
    compare(
        &oracle,
        "matlab_canoncorr_r",
        separation.correlations(),
        1e-12,
    );
    let mut expected = oracle.cases["matlab_canoncorr_a"].clone();
    for column in expected.as_chunks_mut::<8>().0 {
        let peak = column
            .iter()
            .fold(0.0_f64, |p, w| if w.abs() > p.abs() { *w } else { p });
        if peak < 0.0 {
            column.iter_mut().for_each(|w| *w = -*w);
        }
    }
    let mut oracle = oracle;
    oracle
        .cases
        .insert("matlab_canoncorr_a_signed".into(), expected);
    compare(
        &oracle,
        "matlab_canoncorr_a_signed",
        separation.unmixing(),
        1e-9,
    );
    let sources = separation.sources(eight, &limits, &cancel).unwrap();
    let removed = separation.remove(eight, &[6, 7], &limits, &cancel).unwrap();
    let restored: Vec<f64> = removed
        .rows()
        .enumerate()
        .flat_map(|(channel, row)| {
            let sources = &sources;
            let mixing = separation.mixing();
            row.iter().enumerate().map(move |(t, value)| {
                value
                    + (6..8)
                        .map(|s| mixing[channel * 8 + s] * sources.channel(s)[t])
                        .sum::<f64>()
            })
        })
        .collect();
    let worst = restored
        .iter()
        .zip(eight.samples())
        .map(|(a, b)| (a - b).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0, f64::max);
    assert!(worst < 1e-9, "removed sources do not add back: {worst:e}");

    let shorter: Vec<f64> = x.rows().flat_map(|row| row[..999].to_vec()).collect();
    let shorter = Planar::new(&shorter, 3).unwrap();
    for (method, npad, rate, frames) in [
        ("fft", "auto", 200, 1000),
        ("fft", "100", 256, 1000),
        ("fft", "auto", 1000, 1000),
        ("fft", "auto", 333, 999),
        ("fft", "auto", 200, 999),
        ("polyphase", "auto", 200, 1000),
        ("polyphase", "auto", 256, 1000),
        ("polyphase", "auto", 1000, 1000),
        ("polyphase", "auto", 200, 999),
    ] {
        let settings = match (method, npad) {
            ("fft", "auto") => SegmentResampleMethod::Fft {
                padding: FftPadding::Auto,
                window: dsplib::Window::Rectangular,
                pad: dsplib::PadMode::ReflectLimited,
            },
            ("fft", _) => SegmentResampleMethod::Fft {
                padding: FftPadding::AtLeast(100),
                window: dsplib::Window::Rectangular,
                pad: dsplib::PadMode::ReflectLimited,
            },
            _ => SegmentResampleMethod::Polyphase {
                window: dsplib::Window::Kaiser { beta: 5.0 },
                max_taps: dsplib::DEFAULT_FIR_TAP_LIMIT,
            },
        };
        let input = if frames == 999 { shorter } else { x };
        let resampled =
            resample_segment(input, &limits, 500.0, f64::from(rate), &settings, &cancel).unwrap();
        let name = format!("resample_{method}_{npad}_{rate}_{frames}");
        compare(&oracle, &name, resampled.samples(), 1e-12);
        // MNE's public call agrees where the rate ratio divides the length.
        if method == "polyphase" && frames == 1000 {
            let name = format!("mne_polyphase_{rate}_{frames}");
            compare(&oracle, &name, resampled.samples(), 1e-12);
        }
    }

    for (name, phase, padding, mne_phase, mne_pad) in [
        (
            "highpass_1",
            PhaseMode::Zero,
            FirPadding::ReflectLimited,
            "zero",
            "reflect_limited",
        ),
        (
            "lowpass_40",
            PhaseMode::ZeroDouble,
            FirPadding::Edge,
            "zero-double",
            "edge",
        ),
        (
            "bandpass_1_40",
            PhaseMode::Minimum,
            FirPadding::Zeros,
            "minimum",
            "constant",
        ),
        (
            "highpass_1_half",
            PhaseMode::MinimumHalf,
            FirPadding::ReflectLimited,
            "minimum-half",
            "reflect_limited",
        ),
        (
            "bandstop_45_55",
            PhaseMode::Forward,
            FirPadding::ReflectLimited,
            "linear",
            "reflect_limited",
        ),
    ] {
        let taps = &oracle.cases[&format!("mne_fir_taps_{name}")];
        let filtered = fir_segment(x, taps, phase, padding, &cancel).unwrap();
        compare(
            &oracle,
            &format!("mne_fir_{name}_{mne_phase}_{mne_pad}"),
            filtered.samples(),
            1e-12,
        );
    }

    assert!(hampel(x, &limits, 0, 3.0, &cancel).is_err());
    assert!(
        savitzky_golay(
            x,
            &limits,
            &SavitzkyGolay {
                // An order not below the window has no unique fit.
                window: 5,
                ..matlab_wide
            },
            &cancel
        )
        .is_err()
    );
    assert!(cca_separation(x, &limits, &AtomicBool::new(true)).is_err());
}

/// The one-period average against meegkit's `smooth(align="center")`, and DSS
/// against meegkit's `dss1` given the covariances `dss1` computed.
#[test]
fn moving_average_and_dss_match_reference() {
    let oracle = oracle();
    let block = read_window_aligned(
        &mut common::open_samples(BUNDLED_EEG).unwrap(),
        &SampleWindow {
            channels: (0..3).collect(),
            start_sample: 0,
            sample_count: 1000,
        },
    )
    .unwrap();

    // meegkit's average ends at each sample, so shift it by half a period. The edges
    // differ, so only samples with whole windows are compared.
    let mut worst_average = 0.0_f64;
    for period in [9_usize, 10] {
        let expected = &oracle.cases[&format!("meegkit_smooth_{period}")];
        let first = period / 2;
        let mut worst = 0.0_f64;
        for (channel, row) in block.samples.as_chunks::<1000>().0.iter().enumerate() {
            let got = centered_moving_average(row, period as f64).unwrap();
            let meegkit = &expected[channel * 1000..(channel + 1) * 1000];
            for t in first..1000 - first {
                let want = if period % 2 == 1 {
                    meegkit[t + first]
                } else {
                    0.5 * (meegkit[t + first - 1] + meegkit[t + first])
                };
                assert!(got[t].is_finite(), "period {period}, index {t}");
                worst = worst.max((got[t] - want).abs());
            }
        }
        let scale = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        println!("meegkit_smooth_{period}: max absolute difference {worst:e} (scale {scale:e})");
        assert!(worst <= 1e-13 * scale, "period {period}: {worst:e}");
        worst_average = worst_average.max(worst / scale);
    }
    println!(
        "MEASURED preprocessing_vs_scipy_matlab_meegkit::centered_moving_average {worst_average:e}"
    );

    let matrix = |name: &str| {
        let values = &oracle.cases[name];
        Mat::from_fn(8, 8, |row, col| values[row * 8 + col])
    };
    let (c0, c1) = (matrix("meegkit_dss1_c0"), matrix("meegkit_dss1_c1"));
    let separation = DssWhitening::from_covariance(c0.clone(), 1e-9, None)
        .unwrap()
        .separate(&c1)
        .unwrap();
    let filters = &oracle.cases["meegkit_dss1_filters"];
    let components = filters.len() / 8;
    assert_eq!(separation.filters.ncols(), components);
    let scale = filters.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let (mut worst_filter, mut worst_power) = (0.0_f64, 0.0_f64);
    let biased = &c1 * &separation.filters;
    for component in 0..components {
        let want = &filters[component * 8..(component + 1) * 8];
        // An eigenvector's sign is arbitrary.
        let dot: f64 = (0..8)
            .map(|row| separation.filters[(row, component)] * want[row])
            .sum();
        let sign = dot.signum();
        for (row, value) in want.iter().enumerate() {
            assert!(sign.is_finite() && separation.filters[(row, component)].is_finite());
            worst_filter =
                worst_filter.max((sign * separation.filters[(row, component)] - value).abs());
        }
        let norm = |m: &Mat<f64>| {
            (0..8)
                .map(|row| m[(row, component)].powi(2))
                .sum::<f64>()
                .sqrt()
        };
        for (got, name) in [
            (norm(&separation.patterns), "meegkit_dss1_pwr0"),
            (norm(&biased), "meegkit_dss1_pwr1"),
        ] {
            let want = oracle.cases[name][component];
            assert!(got.is_finite(), "{name}: {got} vs {want}");
            worst_power = worst_power.max((got - want).abs() / want);
        }
    }
    println!(
        "meegkit_dss1: filters {:e} of the largest weight, powers {worst_power:e}",
        worst_filter / scale
    );
    println!(
        "MEASURED preprocessing_vs_scipy_matlab_meegkit::dss_whitening {:e}",
        (worst_filter / scale).max(worst_power)
    );
    assert!(
        worst_filter <= 1e-10 * scale,
        "DSS filters: {worst_filter:e}"
    );
    assert!(worst_power <= 1e-10, "DSS powers: {worst_power:e}");
}

#[test]
fn band_request_taps_match_reference() {
    let oracle = oracle();
    let mut bandstop = BandRequest::bandstop(45.0, 55.0);
    bandstop.low_transition_hz = Some(2.0);
    bandstop.high_transition_hz = Some(2.0);
    for (name, request, phase) in [
        ("highpass_1", BandRequest::highpass(1.0), PhaseMode::Zero),
        ("lowpass_40", BandRequest::lowpass(40.0), PhaseMode::Zero),
        (
            "bandpass_1_40",
            BandRequest::bandpass(1.0, 40.0),
            PhaseMode::Zero,
        ),
        ("bandstop_45_55", bandstop, PhaseMode::Zero),
        // MNE designs `2N - 1` taps for minimum-half from its own length.
        (
            "highpass_1_half",
            BandRequest::highpass(1.0),
            PhaseMode::MinimumHalf,
        ),
    ] {
        assert_eq!(request.window, Window::Hamming);
        let taps = request
            .resolve(500.0)
            .unwrap()
            .coefficients_for(phase)
            .unwrap();
        let name = format!("mne_fir_taps_{name}");
        let expected = &oracle.cases[&name];
        assert_eq!(taps.len(), expected.len(), "{name}: length");
        let scale = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (got, want) in taps.iter().zip(expected) {
            assert!(
                (got - want).abs() <= 1e-12 * scale,
                "{name}: {got:e} against {want:e}"
            );
        }
    }
}
