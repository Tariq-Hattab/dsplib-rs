// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Short-time transforms, cross-spectra and periodograms against SciPy, the
//! multitaper estimate against MNE, wavelet transforms against PyWavelets, and
//! interpolated tapers against nitime.

use num_complex::Complex;
use serde_json::Value;

use dsplib_spectrum::{
    CrossSpectrumOptions, Detrend, IstftOptions, LombScargleOptions, MultitaperNormalization,
    MultitaperOptions, MultitaperPlan, Sampling, SpectrogramMode, check_cola, check_nola,
    coherence, csd, istft, lombscargle, spectrogram,
};
use dsplib_tapers::{DpssNorm, dpss_windows};
use dsplib_time_frequency::cwt::integrated_cwt;
use dsplib_time_frequency::{
    CwtConvolution, FftMode, ShortTimeFft, StftMatrix, StftPadding, StftRange, StftScale,
};
use dsplib_wavelets::SampledWavelet;

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

fn pairs(value: &Value) -> Vec<Complex<f64>> {
    floats(value)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Complex::new(pair[0], pair[1]))
        .collect()
}

fn lift(values: &[f64]) -> Vec<Complex<f64>> {
    values.iter().map(|v| Complex::new(*v, 0.0)).collect()
}

fn parse<T: serde::de::DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap()
}

/// The largest difference over the largest reference magnitude.
fn worst(ours: &[Complex<f64>], theirs: &[Complex<f64>]) -> f64 {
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
        "/tests/data/spectrum_reference.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    assert_eq!(reference["pywt_version"], "1.8.0");
    reference
}

#[test]
fn short_time_fft_matches_reference() {
    let reference = reference();
    let x = floats(&reference["x"]);
    let fs = reference["fs"].as_f64().unwrap();
    let mut largest = 0.0_f64;
    for (number, case) in reference["short_time"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let what = format!("case {number}");
        let mut sft = ShortTimeFft::new(
            &floats(&case["win"]),
            case["hop"].as_u64().unwrap() as usize,
            fs,
        )
        .unwrap()
        .with_fft_mode(parse::<FftMode>(&case["fft_mode"]));
        if let Some(mfft) = case["mfft"].as_u64() {
            sft = sft.with_mfft(mfft as usize).unwrap();
        }
        if !case["scale_to"].is_null() {
            sft.scale_to(parse::<StftScale>(&case["scale_to"]));
        }
        let sft = sft
            .with_phase_shift(case["phase_shift"].as_i64().map(|v| v as isize))
            .unwrap();
        let padding: StftPadding = parse(&case["padding"]);
        let detrend: Detrend = parse(&case["detrend"]);
        let n = x.len();

        let close = |a: f64, b: f64| (a - b).abs() <= 4.0 * f64::EPSILON * b.abs();
        for (a, b) in sft.win().iter().zip(floats(&case["scaled_win"])) {
            assert!(close(*a, b), "{what}: window {a} against {b}");
        }
        assert!(close(
            sft.fac_magnitude(),
            case["fac_magnitude"].as_f64().unwrap()
        ));
        assert!(close(sft.fac_psd(), case["fac_psd"].as_f64().unwrap()));
        assert_eq!(sft.f(), floats(&case["f"]), "{what}: f");
        assert_eq!(
            sft.t(n, None, None, 0).unwrap(),
            floats(&case["t"]),
            "{what}: t"
        );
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
        assert_eq!(sft.invertible(), case["invertible"].as_bool().unwrap());

        let range = StftRange {
            padding,
            ..StftRange::default()
        };
        let s = sft.stft_detrend(&x, detrend, &range).unwrap();
        let shape = case["stft_shape"].as_array().unwrap();
        assert_eq!(s.f_pts as u64, shape[0].as_u64().unwrap(), "{what}");
        assert_eq!(s.slices as u64, shape[1].as_u64().unwrap(), "{what}");
        largest = largest.max(worst(&s.values, &pairs(&case["stft"])));
        let shifted = sft
            .stft_detrend(
                &x,
                Detrend::None,
                &StftRange {
                    p0: Some(1),
                    p1: Some(sft.p_max(n).unwrap() - 2),
                    k_offset: 3,
                    padding,
                },
            )
            .unwrap();
        largest = largest.max(worst(&shifted.values, &pairs(&case["shifted"])));
        let power = sft.spectrogram(&x, None, detrend, &range).unwrap();
        largest = largest.max(worst(&power.values, &pairs(&case["spectrogram"])));
        let reversed: Vec<f64> = x.iter().rev().copied().collect();
        let cross = sft
            .spectrogram(&x, Some(&reversed), detrend, &range)
            .unwrap();
        largest = largest.max(worst(&cross.values, &pairs(&case["cross"])));

        if case.get("dual_win").is_some() {
            let dual = sft.dual_win().unwrap();
            for (a, b) in dual.iter().zip(floats(&case["dual_win"])) {
                assert!(
                    (a - b).abs() <= 1e-13 * b.abs(),
                    "{what}: dual {a} against {b}"
                );
            }
            let plain = StftMatrix {
                f_pts: s.f_pts,
                slices: s.slices,
                values: pairs(&case["plain"]),
            };
            let back = sft.istft(&plain, 0, Some(n as isize)).unwrap();
            largest = largest.max(worst(&back, &pairs(&case["istft"])));
            largest = largest.max(worst(&back, &lift(&x)));
            let part = sft.istft(&plain, 0, Some(61)).unwrap();
            largest = largest.max(worst(&part, &pairs(&case["istft_part"])));
        }
        println!("SHORT_TIME {what} worst so far={largest:.3e}");
    }
    assert!(largest < 1e-13, "{largest}");
}

#[test]
fn csd_coherence_and_spectrogram_match_reference() {
    let reference = reference();
    let x = floats(&reference["x"]);
    let y = floats(&reference["y"]);
    let mut largest = 0.0_f64;
    for case in reference["cross"]["csd"].as_array().unwrap() {
        let options: CrossSpectrumOptions = parse(&case["options"]);
        let (f, pxy) = csd(&x, Some(&y), &options).unwrap();
        assert_eq!(f, floats(&case["f"]));
        largest = largest.max(worst(&pxy, &pairs(&case["pxy"])));
        let (_, pxx) = csd(&x, None, &options).unwrap();
        largest = largest.max(worst(&pxx, &lift(&floats(&case["pxx"]))));
        let (_, short) = csd(&x, Some(&y[..70]), &options).unwrap();
        largest = largest.max(worst(&short, &pairs(&case["short"])));
        let (_, cxy) = coherence(&x, &y, &options).unwrap();
        largest = largest.max(worst(&lift(&cxy), &lift(&floats(&case["coherence"]))));
    }
    println!("CSD worst={largest:.3e}");
    assert!(largest < 1e-13, "{largest}");
    let mut largest = 0.0_f64;
    for case in reference["cross"]["spectrogram"].as_array().unwrap() {
        let options: CrossSpectrumOptions = parse(&case["options"]);
        let mode: SpectrogramMode = parse(&case["mode"]);
        let ours = spectrogram(&x, &options, mode).unwrap();
        assert_eq!(ours.freqs, floats(&case["f"]), "{mode:?}");
        assert_eq!(ours.times, floats(&case["t"]), "{mode:?}");
        let theirs = pairs(&case["values"]);
        assert_eq!(ours.values.len(), theirs.len(), "{mode:?}");
        assert!(ours.values.iter().all(|x| x.is_finite()), "{mode:?}");
        let error = if mode == SpectrogramMode::Phase {
            // Rounding can add or drop a whole turn when a phase is unwrapped.
            // Phases above the rounding level are compared modulo one turn. No
            // step between neighboring frequencies may exceed half a turn.
            let slices = ours.times.len();
            let turn = 2.0 * std::f64::consts::PI;
            let scale = options.window.iter().sum::<f64>();
            let complex = spectrogram(&x, &options, SpectrogramMode::Complex).unwrap();
            let mut error = 0.0_f64;
            for (at, (a, b)) in ours.values.iter().zip(&theirs).enumerate() {
                if complex.values[at].norm() * scale > 1e-6 {
                    let d = a.re - b.re;
                    error = error.max((d - (d / turn).round() * turn).abs());
                }
                if at >= slices {
                    let step = (a.re - ours.values[at - slices].re).abs();
                    assert!(step <= turn / 2.0 + 1e-9, "a phase step of {step}");
                }
            }
            error
        } else if mode == SpectrogramMode::Angle {
            // Bins at the rounding level are skipped. Angles are compared modulo
            // one turn, since pi and minus pi are the same angle.
            let scale = options.window.iter().sum::<f64>();
            let complex = spectrogram(&x, &options, SpectrogramMode::Complex).unwrap();
            ours.values
                .iter()
                .zip(&theirs)
                .zip(&complex.values)
                .filter(|(_, c)| c.norm() * scale > 1e-6)
                .map(|((a, b), _)| {
                    let turn = 2.0 * std::f64::consts::PI;
                    let d = a.re - b.re;
                    (d - (d / turn).round() * turn).abs()
                })
                .fold(0.0, f64::max)
        } else {
            worst(&ours.values, &theirs)
        };
        largest = largest.max(error);
    }
    println!("SPECTROGRAM worst={largest:.3e}");
    assert!(largest < 1e-12, "{largest}");
}

#[test]
fn istft_cola_and_nola_match_reference() {
    let reference = reference();
    let mut largest = 0.0_f64;
    for case in reference["cross"]["istft"].as_array().unwrap() {
        let options: IstftOptions = parse(&case["options"]);
        let rows = case["rows"].as_u64().unwrap() as usize;
        let ours = istft(&pairs(&case["zxx"]), rows, &options).unwrap();
        assert_eq!(ours.times, floats(&case["t"]));
        assert_eq!(ours.nola, case["nola"].as_bool().unwrap());
        largest = largest.max(worst(&ours.values, &pairs(&case["x"])));
    }
    println!("ISTFT worst={largest:.3e}");
    assert!(largest < 1e-13, "{largest}");
    for case in reference["cross"]["cola"].as_array().unwrap() {
        let window = floats(&case["window"]);
        let noverlap = case["noverlap"].as_u64().unwrap() as usize;
        let what = format!("{} samples overlapped by {noverlap}", window.len());
        assert_eq!(
            check_cola(&window, noverlap, 1e-10).unwrap(),
            case["cola"].as_bool().unwrap(),
            "{what}: COLA"
        );
        assert_eq!(
            check_nola(&window, noverlap, 1e-10).unwrap(),
            case["nola"].as_bool().unwrap(),
            "{what}: NOLA"
        );
    }
    assert!(check_cola(&[1.0; 4], 4, 1e-10).is_err());
}

#[test]
fn lombscargle_is_invariant_to_a_common_weight_scale() {
    let x = [0.0, 0.7, 1.1, 2.5];
    let y = [1.0, 4.0, -2.0, 0.0];
    let fit = |weight| {
        let options = LombScargleOptions {
            weights: Some(vec![weight; 4]),
            ..LombScargleOptions::default()
        };
        lombscargle(&x, &y, &[0.4, 1.2], &options)
    };
    let expected = fit(1.0).unwrap();
    assert_eq!(fit(f64::MAX).unwrap(), expected);
    assert_eq!(fit(f64::from_bits(1)).unwrap(), expected);
    assert!(fit(f64::INFINITY).is_err());
}

#[test]
fn lombscargle_matches_reference() {
    let reference = reference();
    let x = floats(&reference["cross"]["lomb_x"]);
    let y = floats(&reference["cross"]["lomb_y"]);
    let freqs = floats(&reference["cross"]["lomb_freqs"]);
    let mut largest = 0.0_f64;
    for case in reference["cross"]["lombscargle"].as_array().unwrap() {
        let options: LombScargleOptions = parse(&case["options"]);
        let ours = lombscargle(&x, &y, &freqs, &options).unwrap();
        largest = largest.max(worst(&ours, &pairs(&case["pgram"])));
    }
    println!("LOMBSCARGLE worst={largest:.3e}");
    assert!(largest < 1e-13, "{largest}");
    assert!(lombscargle(&x, &y[1..], &freqs, &LombScargleOptions::default()).is_err());
}

#[test]
fn dpss_norms_and_complex_multitaper_match_reference() {
    let reference = reference();
    let mut largest = 0.0_f64;
    for case in reference["dpss"].as_array().unwrap() {
        let ours = dpss_windows(
            case["length"].as_u64().unwrap() as usize,
            case["time_bandwidth"].as_f64().unwrap(),
            case["count"].as_u64().unwrap() as usize,
            parse::<Sampling>(&case["sampling"]),
            parse::<DpssNorm>(&case["norm"]),
        )
        .unwrap();
        largest = largest.max(worst(&lift(&ours), &lift(&floats(&case["windows"]))));
    }
    println!("DPSS_NORM worst={largest:.3e}");
    assert!(largest < 1e-12, "{largest}");
    let mut interpolated = 0.0_f64;
    for case in reference["dpss_interpolated"].as_array().unwrap() {
        let length = case["length"].as_u64().unwrap() as usize;
        let ours = dsplib_tapers::dpss_interpolated(
            length,
            case["time_bandwidth"].as_f64().unwrap(),
            case["count"].as_u64().unwrap() as usize,
            case["interp_from"].as_u64().unwrap() as usize,
        )
        .unwrap();
        let flat: Vec<f64> = ours.tapers().flatten().copied().collect();
        interpolated = interpolated.max(worst(&lift(&flat), &lift(&floats(&case["windows"]))));
        interpolated = interpolated.max(worst(
            &lift(ours.concentrations()),
            &lift(&floats(&case["eigvals"])),
        ));
        assert!(dsplib_tapers::dpss_interpolated(length, 3.0, 2, length + 1).is_err());
    }
    println!("DPSS_INTERPOLATED worst={interpolated:.3e}");
    assert!(interpolated < 1e-12, "{interpolated}");

    let x = floats(&reference["x"]);
    let fs = reference["fs"].as_f64().unwrap();
    let mut largest = 0.0_f64;
    for case in reference["multitaper"].as_array().unwrap() {
        let settings = &case["settings"];
        let flag = |key: &str, default: bool| settings[key].as_bool().unwrap_or(default);
        let options = MultitaperOptions {
            time_bandwidth: settings["bandwidth"]
                .as_f64()
                .map_or(4.0, |hz| hz * x.len() as f64 / (2.0 * fs)),
            low_bias: flag("low_bias", true),
            detrend: if flag("remove_dc", true) {
                Detrend::Constant
            } else {
                Detrend::None
            },
            normalization: if settings["normalization"] == "full" {
                MultitaperNormalization::Full
            } else {
                MultitaperNormalization::Length
            },
            min_frequency_hz: settings["fmin"].as_f64().unwrap_or(0.0),
            max_frequency_hz: settings["fmax"].as_f64(),
            ..MultitaperOptions::new(fs)
        };
        let ours = MultitaperPlan::new(x.len(), &options)
            .unwrap()
            .tapered_spectra(&x)
            .unwrap();
        assert_eq!(ours.frequencies, floats(&case["freqs"]));
        let weights = floats(&case["weights"]);
        assert_eq!(ours.weights.len(), weights.len());
        for (a, b) in ours.weights.iter().zip(&weights) {
            assert!((a - b).abs() < 1e-11, "weight {a} against {b}");
        }
        largest = largest.max(worst(&ours.coefficients, &pairs(&case["coefficients"])));
    }
    println!("MULTITAPER_COMPLEX worst={largest:.3e}");
    assert!(largest < 1e-12, "{largest}");
}

#[test]
fn integrated_cwt_matches_reference() {
    let reference = reference();
    let x = floats(&reference["x"]);
    let fs = reference["fs"].as_f64().unwrap();
    let scales = floats(&reference["scales"]);
    let mut largest = 0.0_f64;
    for case in reference["cwt"].as_array().unwrap() {
        let wavelet: SampledWavelet = parse(&case["wavelet"]);
        let method: CwtConvolution = parse(&case["method"]);
        let precision = case["precision"].as_u64().unwrap() as u32;
        let ours = integrated_cwt(&x, &scales, wavelet, 1.0 / fs, method, precision).unwrap();
        let what = format!("{} {method:?} precision {precision}", case["name"]);
        for (a, b) in ours.frequencies.iter().zip(floats(&case["frequencies"])) {
            assert!(
                (a - b).abs() <= 1e-14 * b.abs(),
                "{what}: frequency {a} against {b}"
            );
        }
        let error = worst(&ours.coefficients, &pairs(&case["coefficients"]));
        println!("INTEGRATED_CWT {what} worst={error:.3e}");
        largest = largest.max(error);
    }
    assert!(largest < 1e-13, "{largest}");
    assert!(
        integrated_cwt(
            &x,
            &[0.0],
            SampledWavelet::Morlet,
            1.0,
            CwtConvolution::Direct,
            12
        )
        .is_err()
    );
}

#[test]
fn welch_with_a_given_taper_matches_reference() {
    use dsplib_spectrum::{SpectrumOptions, WelchPlan};
    let reference = reference();
    let x = floats(&reference["x"]);
    let mut largest = 0.0_f64;
    for case in reference["cross"]["csd"].as_array().unwrap() {
        let cross: CrossSpectrumOptions = parse(&case["options"]);
        let segment = cross.window.len();
        let options = SpectrumOptions {
            overlap: cross.noverlap.unwrap_or(segment / 2),
            detrend: cross.detrend,
            scaling: cross.scaling,
            average: cross.average,
            padded_length: cross.nfft,
            sides: cross.sides,
            ..SpectrumOptions::new(cross.fs, segment)
        };
        let plan = WelchPlan::with_taper(&options, cross.window.clone()).unwrap();
        let ours = plan.spectrum(&x).unwrap();
        largest = largest.max(worst(&lift(&ours.frequencies), &lift(&floats(&case["f"]))));
        largest = largest.max(worst(&lift(&ours.power), &lift(&floats(&case["pxx"]))));
        assert!(WelchPlan::with_taper(&options, cross.window[1..].to_vec()).is_err());
    }
    println!("WELCH_TAPER worst={largest:.3e}");
    assert!(largest < 1e-13, "{largest}");
}
