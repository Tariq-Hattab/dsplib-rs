// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Complex windows and interpolation against SciPy, Gaussian wavelets against PyWavelets, adaptive
//! cross-spectra against MNE, and interpolated tapers against nitime. The tests of independent
//! component analysis (ICA) and wavelet denoising use no external reference.

#![cfg(all(feature = "spectrum", feature = "decomposition"))]

use std::sync::atomic::AtomicBool;

use dsplib::utils::random::SeededRng;
use dsplib::{
    CrossSpectralMatrixMultitaperOptions, CrossSpectralMatrixOptions, CwtConvolution, Detrend,
    DwtMode, DwtWavelet, FftMode, IcaMethod, IcaOptions, InfomaxSettings, Interp1dKind,
    PicardDensity, PicardSettings, PlanarBuf, SampledWavelet, ShortTimeFft, Shrinkage,
    SignalBlockLimits, StftPadding, StftRange, StftScale, WaveletDenoise, WaveletThreshold,
    cross_spectral_matrix_multitaper, cross_spectral_matrix_multitaper_with,
    dpss_interpolated_with, ica, integrated_cwt, interp1d, wavelet_denoise,
};
use num_complex::Complex;
use serde_json::Value;

type C = Complex<f64>;

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn pairs(value: &Value) -> Vec<C> {
    floats(value)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Complex::new(pair[0], pair[1]))
        .collect()
}

fn parse<T: serde::de::DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap()
}

/// The largest difference over the largest reference magnitude.
fn worst(ours: &[C], theirs: &[C]) -> f64 {
    assert_eq!(ours.len(), theirs.len());
    let scale = theirs.iter().map(|v| v.norm()).fold(0.0, f64::max);
    let error = ours
        .iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).norm())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0, f64::max);
    if scale == 0.0 { error } else { error / scale }
}

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/complex_window_and_wavelet_spectra_reference.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the reference")).unwrap();
    assert_eq!(reference["versions"]["scipy"], "1.17.1");
    assert_eq!(reference["versions"]["mne"], "1.11.0");
    assert_eq!(reference["versions"]["pywt"], "1.8.0");
    reference
}

#[test]
fn short_time_fft_with_a_complex_window_matches_reference() {
    let reference = reference();
    let x = floats(&reference["x"]);
    let fs = reference["fs"].as_f64().unwrap();
    let n = x.len();
    let mut largest = 0.0_f64;
    for (number, case) in reference["short_time"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let what = format!("case {number}");
        let win = pairs(&case["win"]);
        let hop = case["hop"].as_u64().unwrap() as usize;
        let build = || {
            let mut sft = ShortTimeFft::new_complex(&win, hop, fs)
                .unwrap()
                .with_fft_mode(parse::<FftMode>(&case["fft_mode"]));
            if let Some(mfft) = case["mfft"].as_u64() {
                sft = sft.with_mfft(mfft as usize).unwrap();
            }
            sft.with_phase_shift(case["phase_shift"].as_i64().map(|v| v as isize))
                .unwrap()
        };
        let mut sft = build();
        if !case["scale_to"].is_null() {
            sft.scale_to(parse::<StftScale>(&case["scale_to"]));
        }
        let close = |a: f64, b: f64| (a - b).abs() <= 4.0 * f64::EPSILON * b.abs();
        assert!(worst(&sft.win_complex(), &pairs(&case["scaled_win"])) < 1e-15);
        assert!(close(
            sft.fac_magnitude(),
            case["fac_magnitude"].as_f64().unwrap()
        ));
        assert!(close(sft.fac_psd(), case["fac_psd"].as_f64().unwrap()));
        let int = |key: &str| case[key].as_i64().unwrap() as isize;
        assert_eq!(sft.k_min(), int("k_min"), "{what}: k_min");
        assert_eq!(sft.p_min(), int("p_min"), "{what}: p_min");
        assert_eq!(sft.k_max(n).unwrap(), int("k_max"), "{what}: k_max");
        assert_eq!(sft.p_max(n).unwrap(), int("p_max"), "{what}: p_max");
        let two = |key: &str| {
            let v = case[key].as_array().unwrap();
            (
                v[0].as_i64().unwrap() as isize,
                v[1].as_i64().unwrap() as isize,
            )
        };
        assert_eq!(sft.lower_border_end(), two("lower_border_end"), "{what}");
        assert_eq!(
            sft.upper_border_begin(n).unwrap(),
            two("upper_border_begin"),
            "{what}"
        );
        let range = StftRange {
            padding: parse::<StftPadding>(&case["padding"]),
            ..StftRange::default()
        };
        let detrend: Detrend = parse(&case["detrend"]);
        let mut check = |ours: &[C], key: &str| {
            let error = worst(ours, &pairs(&case[key]));
            assert!(error < 1e-13, "{what} {key}: {error:e}");
            largest = largest.max(error);
        };
        let s = sft.stft_detrend(&x, detrend, &range).unwrap();
        let shape = case["stft_shape"].as_array().unwrap();
        assert_eq!(s.f_pts as u64, shape[0].as_u64().unwrap(), "{what}");
        assert_eq!(s.slices as u64, shape[1].as_u64().unwrap(), "{what}");
        check(&s.values, "stft");
        let power = sft.spectrogram(&x, None, detrend, &range).unwrap();
        check(&power.values, "spectrogram");
        let reversed: Vec<f64> = x.iter().rev().copied().collect();
        let cross = sft
            .spectrogram(&x, Some(&reversed), detrend, &range)
            .unwrap();
        check(&cross.values, "cross");
        check(&sft.dual_win_complex().unwrap(), "dual_win");
        let plain = sft.stft(&x).unwrap();
        check(&sft.istft(&plain, 0, Some(n as isize)).unwrap(), "istft");
        check(&sft.istft(&plain, 0, Some(61)).unwrap(), "istft_part");
        // A given complex dual window, on the unscaled window.
        let dual = pairs(&case["other_dual"]);
        let other = build().with_dual_win_complex(&dual).unwrap();
        check(&other.dual_win_complex().unwrap(), "other_dual");
        let plain = other.stft(&x).unwrap();
        check(
            &other.istft(&plain, 0, Some(n as isize)).unwrap(),
            "other_istft",
        );
    }
    println!("SHORT_TIME_FFT complex window worst={largest:.3e}");
    // SciPy rejects the one-sided modes for a complex window.
    let win = pairs(&reference["short_time"][0]["win"]);
    let onesided = ShortTimeFft::new_complex(&win, 4, fs)
        .unwrap()
        .with_fft_mode(FftMode::Onesided);
    assert!(onesided.stft(&x).is_err());
}

#[test]
fn integrated_cwt_with_gaussian_wavelets_matches_reference() {
    let reference = reference();
    let x = floats(&reference["x"]);
    let fs = reference["fs"].as_f64().unwrap();
    let scales = floats(&reference["scales"]);
    let (mut largest, mut largest_psi) = (0.0_f64, 0.0_f64);
    for case in reference["cwt"].as_array().unwrap() {
        let wavelet: SampledWavelet = parse(&case["wavelet"]);
        let method: CwtConvolution = parse(&case["method"]);
        let what = format!("{} {method:?}", case["name"]);
        if !case["psi"].is_null() {
            let (psi, grid) = wavelet.sampled_values(6).unwrap();
            assert_eq!(grid, floats(&case["grid"]), "{what}: grid");
            let error = worst(&psi, &pairs(&case["psi"]));
            largest_psi = largest_psi.max(error);
            let central = wavelet.central_frequency(10).unwrap();
            let theirs = case["central_frequency"].as_f64().unwrap();
            assert!((central - theirs).abs() <= 1e-14 * theirs, "{what}");
        }
        let ours = integrated_cwt(&x, &scales, wavelet, 1.0 / fs, method, 12).unwrap();
        for (a, b) in ours.frequencies.iter().zip(floats(&case["frequencies"])) {
            assert!((a - b).abs() <= 1e-14 * b.abs(), "{what}: {a} against {b}");
        }
        let error = worst(&ours.coefficients, &pairs(&case["coefficients"]));
        assert!(error < 1e-12, "{what}: {error:e}");
        largest = largest.max(error);
    }
    println!("INTEGRATED_CWT gaussian worst={largest:.3e} sampled_values worst={largest_psi:.3e}");
    assert!(largest_psi < 1e-14, "{largest_psi}");
    for order in [0, 9] {
        assert!(
            SampledWavelet::GaussianDerivative { order }
                .sampled_values(8)
                .is_err()
        );
        assert!(
            SampledWavelet::ComplexGaussianDerivative { order }
                .sampled_values(8)
                .is_err()
        );
    }
    assert!(!SampledWavelet::GaussianDerivative { order: 3 }.is_complex());
    assert!(SampledWavelet::ComplexGaussianDerivative { order: 3 }.is_complex());
}

#[test]
fn the_adaptive_cross_spectral_density_matches_reference() {
    let reference = reference();
    let csd = &reference["csd"];
    let shape: Vec<usize> = csd["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let data = floats(&csd["data"]);
    let mut largest = 0.0_f64;
    for case in csd["cases"].as_array().unwrap() {
        let options: CrossSpectralMatrixOptions = parse(&case["options"]);
        let multitaper: CrossSpectralMatrixMultitaperOptions = parse(&case["multitaper"]);
        let ours =
            cross_spectral_matrix_multitaper_with(&data, shape[0], shape[1], &options, &multitaper)
                .unwrap();
        let frequencies = floats(&case["frequencies"]);
        assert_eq!(ours.frequencies.len(), frequencies.len());
        for (a, b) in ours.frequencies.iter().zip(&frequencies) {
            assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} against {b}");
        }
        let error = worst(&ours.data, &pairs(&case["data"]));
        println!("CSD_ADAPTIVE {} worst={error:.3e}", case["multitaper"]);
        assert!(error < 1e-12, "{}: {error:e}", case["multitaper"]);
        largest = largest.max(error);
        // The adaptive weights change the estimate, except below three tapers.
        let fixed = cross_spectral_matrix_multitaper(
            &data,
            shape[0],
            shape[1],
            &options,
            multitaper.bandwidth,
            multitaper.low_bias,
        )
        .unwrap();
        let few = multitaper.bandwidth == Some(2.0);
        assert_eq!(fixed.data == ours.data, few, "{}", case["multitaper"]);
    }
    println!("CSD_ADAPTIVE worst={largest:.3e}");
    let none = CrossSpectralMatrixMultitaperOptions {
        adaptive: true,
        max_iter: 0,
        ..CrossSpectralMatrixMultitaperOptions::default()
    };
    let options: CrossSpectralMatrixOptions = parse(&csd["cases"][0]["options"]);
    assert!(
        cross_spectral_matrix_multitaper_with(&data, shape[0], shape[1], &options, &none).is_err()
    );
}

#[test]
fn interp1d_and_the_interpolated_tapers_match_reference() {
    let reference = reference();
    assert_eq!(reference["versions"]["nitime"], "0.12.1");
    let data = &reference["interp1d"];
    let y = floats(&data["y"]);
    let x_new = floats(&data["x_new"]);
    let real =
        |values: &[f64]| -> Vec<C> { values.iter().map(|v| Complex::new(*v, 0.0)).collect() };
    let (mut largest, mut largest_tapers) = (0.0_f64, 0.0_f64);
    for case in data["cases"].as_array().unwrap() {
        let kind: Interp1dKind = parse(&case["kind"]);
        let ours = interp1d(&y, &x_new, kind).unwrap();
        let error = worst(&real(&ours), &real(&floats(&case["values"])));
        let quarter: Vec<f64> = x_new[..12].iter().map(|x| x / 4.0).collect();
        let short = interp1d(&y[..4], &quarter, kind).unwrap();
        let error = error.max(worst(&real(&short), &real(&floats(&case["short"]))));
        let set = dpss_interpolated_with(200, 3.0, 5, 40, kind).unwrap();
        let tapers = worst(&real(&set.tapers), &real(&floats(&case["tapers"])));
        let eigvals = worst(&real(&set.concentrations), &real(&floats(&case["eigvals"])));
        println!("INTERP1D {kind:?} values={error:.3e} tapers={tapers:.3e} eigvals={eigvals:.3e}");
        assert!(error < 1e-13, "{kind:?}: {error:e}");
        assert!(
            tapers < 1e-12 && eigvals < 1e-12,
            "{kind:?}: {tapers:e} {eigvals:e}"
        );
        largest = largest.max(error);
        largest_tapers = largest_tapers.max(tapers).max(eigvals);
    }
    println!("INTERP1D worst={largest:.3e} tapers worst={largest_tapers:.3e}");
    assert!(interp1d(&y, &[11.5], Interp1dKind::Linear).is_err());
    assert!(interp1d(&y[..3], &[0.5], Interp1dKind::Cubic).is_err());
    assert!(dpss_interpolated_with(30, 3.0, 5, 40, Interp1dKind::Cubic).is_err());
}

fn mixture() -> PlanarBuf {
    let mut rng = SeededRng::new(17);
    let length = 4000;
    let sources: Vec<Vec<f64>> = vec![
        (0..length)
            .map(|t| (t as f64 * 0.013).sin().signum())
            .collect(),
        (0..length)
            .map(|_| {
                let u = rng.uniform();
                (u / (1.0 - u)).ln()
            })
            .collect(),
        (0..length).map(|_| rng.uniform() * 2.0 - 1.0).collect(),
    ];
    let mixing = [1.0, 0.5, -0.3, 0.4, 1.0, 0.6, -0.2, 0.3, 1.0];
    let channels: Vec<Vec<f64>> = (0..3)
        .map(|c| {
            (0..length)
                .map(|t| (0..3).map(|s| mixing[c * 3 + s] * sources[s][t]).sum())
                .collect()
        })
        .collect();
    PlanarBuf::from_rows(&channels).unwrap()
}

#[test]
fn ica_settings_have_defaults_and_reject_invalid_values() {
    let picard: PicardSettings = serde_json::from_str("{}").unwrap();
    assert_eq!(picard, PicardSettings::default());
    assert_eq!(
        (
            picard.fallback_line_search_tries,
            picard.expm_norm,
            picard.expm_terms
        ),
        (10, 0.5, 20)
    );
    let infomax: InfomaxSettings = serde_json::from_str("{}").unwrap();
    assert_eq!(infomax, InfomaxSettings::default());
    assert_eq!(
        (
            infomax.max_weight,
            infomax.restart_factor,
            infomax.min_learning_rate
        ),
        (1e8, 0.9, None)
    );
    assert_eq!(
        (
            infomax.sign_bias,
            infomax.ext_momentum,
            infomax.sign_count_threshold,
            infomax.sign_count_step
        ),
        (0.02, 0.5, 25, 2.0)
    );

    let input = mixture();
    let picard_o = IcaMethod::picard(PicardDensity::Tanh, true);
    let fit = |settings: PicardSettings| {
        ica(
            input.view(),
            &IcaOptions {
                picard: settings,
                max_iterations: Some(20),
                ..IcaOptions::new(picard_o)
            },
        )
    };
    let default = fit(PicardSettings::default()).unwrap();
    // One Taylor term is `I + A`, which is not a rotation: the fit moves or stops.
    let crude = fit(PicardSettings {
        expm_terms: 1,
        ..PicardSettings::default()
    });
    assert!(!crude.is_ok_and(|fit| fit.unmixing == default.unmixing));
    // A tighter norm bound only adds squarings: the fit stays within rounding.
    let finer = fit(PicardSettings {
        expm_norm: 0.125,
        ..PicardSettings::default()
    })
    .unwrap();
    let moved = default
        .unmixing
        .iter()
        .zip(&finer.unmixing)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    assert!(moved < 1e-9, "{moved}");
    for bad in [
        PicardSettings {
            expm_terms: 0,
            ..PicardSettings::default()
        },
        PicardSettings {
            expm_norm: 0.0,
            ..PicardSettings::default()
        },
        PicardSettings {
            fallback_line_search_tries: 0,
            ..PicardSettings::default()
        },
    ] {
        assert!(fit(bad).is_err());
    }

    let extended = IcaMethod::Infomax { extended: true };
    let fit = |settings: InfomaxSettings| {
        ica(
            input.view(),
            &IcaOptions {
                infomax: settings,
                max_iterations: Some(30),
                ..IcaOptions::new(extended)
            },
        )
    };
    let default = fit(InfomaxSettings::default()).unwrap();
    // A large bias on the kurtosis keeps every component super-Gaussian.
    let biased = fit(InfomaxSettings {
        sign_bias: 100.0,
        ..InfomaxSettings::default()
    })
    .unwrap();
    assert_eq!(biased.signs, Some(vec![1.0; 3]));
    assert_ne!(default.signs, biased.signs);
    // The starting weights exceed the limit. Each restart lowers the learning rate until the fit
    // fails.
    let tiny = fit(InfomaxSettings {
        max_weight: 1e-3,
        ..InfomaxSettings::default()
    });
    assert!(tiny.is_err());
    for bad in [
        InfomaxSettings {
            restart_factor: 1.0,
            ..InfomaxSettings::default()
        },
        InfomaxSettings {
            max_weight: 0.0,
            ..InfomaxSettings::default()
        },
        InfomaxSettings {
            min_learning_rate: Some(0.0),
            ..InfomaxSettings::default()
        },
    ] {
        assert!(fit(bad).is_err());
    }
}

#[test]
fn wavelet_denoise_writes_the_substitute_for_removed_coefficients() {
    let signal: Vec<f64> = (0..64)
        .map(|i| (i as f64 * 0.37).sin() + 0.05 * ((i * 7) % 5) as f64)
        .collect();
    let input = PlanarBuf::from_rows(std::slice::from_ref(&signal)).unwrap();
    let limits = SignalBlockLimits {
        max_channels: 1,
        max_frames: 256,
        max_block_bytes: 1 << 20,
    };
    let cancel = AtomicBool::new(false);
    let zero = WaveletDenoise {
        wavelet: DwtWavelet::Daubechies(1),
        levels: Some(2),
        threshold: WaveletThreshold::Universal,
        shrinkage: Shrinkage::Hard,
        sigma: Some(1e3),
        mode: DwtMode::Periodization,
        substitute: 0.0,
    };
    let from_json: WaveletDenoise = serde_json::from_value(serde_json::json!({
        "wavelet": zero.wavelet,
        "levels": 2,
        "threshold": "universal",
        "shrinkage": "hard",
        "sigma": 1e3,
        "mode": zero.mode,
    }))
    .unwrap();
    assert_eq!(from_json, zero);
    let shifted = WaveletDenoise {
        substitute: 0.5,
        ..zero
    };
    let plain = wavelet_denoise(input.view(), &limits, &zero, &cancel).unwrap();
    let moved = wavelet_denoise(input.view(), &limits, &shifted, &cancel).unwrap();
    // Every detail falls under the threshold. With Haar and periodization the
    // details of 0.5 at both levels move each sample by 0.5 / sqrt(2) plus or
    // minus 0.5 / 2.
    let (large, small) = (0.5 / 2.0_f64.sqrt() + 0.25, 0.5 / 2.0_f64.sqrt() - 0.25);
    for (a, b) in moved.samples().iter().zip(plain.samples()) {
        let change = (a - b).abs();
        assert!(
            (change - large).abs() < 1e-12 || (change - small).abs() < 1e-12,
            "{change}"
        );
    }
}
