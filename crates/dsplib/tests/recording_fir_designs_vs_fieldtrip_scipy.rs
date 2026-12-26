// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Finite impulse response (FIR) designs and the brickwall filter against MNE, FieldTrip
//! and SciPy.

#![cfg(all(feature = "filter", feature = "time-frequency"))]

use dsplib::DEFAULT_FIR_TAP_LIMIT;
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

mod common;
#[path = "common/test_data.rs"]
mod test_data;
use dsplib::{
    CutoffScaledSincRecipe, CutoffScaledSincRequest, Detrend, Direction, FirBand, FirPadding,
    LeastSquaresFir, PhaseMode, Planar, SampleWindow, Window, WindowedSincRequest,
    WindowedSincTaper, brickwall_filter, fir_passes, fir_segment, read_window_aligned,
};
use serde::Deserialize;

const RATE: f64 = 500.0;
/// The SHA-256 digest of the decoded samples that the references come from.
const SAMPLES_SHA256: &str = "0826df49c26ed25ec870d415c8adbc6bfee0bf14e959802514bbff34f556cc25";

#[derive(Deserialize)]
struct LeastSquaresCase {
    taps: usize,
    bands: Vec<[f64; 2]>,
    desired: Vec<[f64; 2]>,
    weight: Vec<f64>,
    coefficients: Vec<f64>,
}

#[derive(Deserialize)]
struct Oracle {
    samples_sha256: String,
    cases: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    scipy_firls: BTreeMap<String, LeastSquaresCase>,
}

fn oracle() -> Oracle {
    let parsed: Oracle = test_data::json("eeg_filters/reference.json");
    assert_eq!(parsed.samples_sha256, SAMPLES_SHA256);
    parsed
}

impl Oracle {
    /// A case as a list of numbers. MATLAB writes a one-element list as a number.
    fn values(&self, name: &str) -> Vec<f64> {
        match self.cases.get(name) {
            Some(serde_json::Value::Number(value)) => vec![value.as_f64().unwrap()],
            Some(serde_json::Value::Array(values)) => {
                values.iter().map(|value| value.as_f64().unwrap()).collect()
            }
            other => panic!("the reference has no numeric case {name}: {other:?}"),
        }
    }
}

/// Asserts that every value is within `tolerance` times the reference's largest
/// magnitude. Returns the largest difference over that magnitude.
fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64, name: &str) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{name}: length");
    let scale = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let worst = actual
        .iter()
        .zip(expected)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    println!("{name}: max abs difference {worst:e}, scale {scale:e}");
    assert!(
        worst <= tolerance * scale,
        "{name}: {worst:e} against scale {scale:e}"
    );
    worst / scale
}

/// The first three channels of the recording that `scripts/verify.ps1` takes, 1000 samples
/// each.
fn recording() -> Vec<f64> {
    read_window_aligned(
        &mut common::open_samples().unwrap(),
        &SampleWindow {
            channels: vec![0, 1, 2],
            start_sample: 0,
            sample_count: 1000,
        },
    )
    .unwrap()
    .samples
}

fn lowpass(cutoff_hz: f64) -> FirBand {
    FirBand::Lowpass { cutoff_hz }
}

fn highpass(cutoff_hz: f64) -> FirBand {
    FirBand::Highpass { cutoff_hz }
}

fn bandpass(low_hz: f64, high_hz: f64) -> FirBand {
    FirBand::Bandpass { low_hz, high_hz }
}

fn bandstop(low_hz: f64, high_hz: f64) -> FirBand {
    FirBand::Bandstop { low_hz, high_hz }
}

fn windowed_sinc(
    band: FirBand,
    taper: WindowedSincTaper,
    transition_hz: Option<f64>,
) -> WindowedSincRequest {
    WindowedSincRequest {
        sample_rate_hz: RATE,
        band,
        taper,
        transition_hz,
        order: None,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    }
}

#[test]
fn windowed_sinc_orders_follow_the_default_transition() {
    // Orders FieldTrip 20251218 chose at 500 Hz with a Hamming taper.
    for (band, order) in [
        (lowpass(1.0), 826),
        (highpass(1.0), 826),
        (lowpass(2.0), 826),
        (highpass(4.0), 826),
        (lowpass(8.0), 826),
        (highpass(8.0), 826),
        (lowpass(10.0), 660),
        (highpass(10.0), 660),
        (lowpass(30.0), 220),
        (highpass(30.0), 220),
        (lowpass(100.0), 66),
        (highpass(100.0), 66),
        (lowpass(240.0), 84),
        (highpass(240.0), 84),
        (bandpass(45.0, 55.0), 166),
        (bandpass(49.0, 51.0), 826),
        (bandpass(100.0, 200.0), 66),
        (bandpass(200.0, 240.0), 84),
    ] {
        let recipe = windowed_sinc(band, WindowedSincTaper::Hamming, None)
            .resolve()
            .unwrap();
        assert_eq!(recipe.taps, order + 1, "{band:?}");
    }
}

#[test]
fn windowed_sinc_designs_match_reference() {
    let fieldtrip = oracle();
    let kaiser = WindowedSincTaper::Kaiser { deviation: 0.001 };
    for (name, request) in [
        (
            "firws_lp40_hamming",
            windowed_sinc(lowpass(40.0), WindowedSincTaper::Hamming, None),
        ),
        (
            "firws_hp5_kaiser",
            windowed_sinc(highpass(5.0), kaiser, None),
        ),
        (
            "firws_bs45_55_hann",
            windowed_sinc(bandstop(45.0, 55.0), WindowedSincTaper::Hann, None),
        ),
        (
            "firws_lp40_hamming_reverse_zerophase",
            windowed_sinc(lowpass(40.0), WindowedSincTaper::Hamming, None),
        ),
        (
            "firws_bp5_40_hamming_df3",
            windowed_sinc(bandpass(5.0, 40.0), WindowedSincTaper::Hamming, Some(3.0)),
        ),
        (
            "firws_hp1_hann_df0_5",
            windowed_sinc(highpass(1.0), WindowedSincTaper::Hann, Some(0.5)),
        ),
        (
            "firws_lp100_kaiser_df7",
            windowed_sinc(lowpass(100.0), kaiser, Some(7.0)),
        ),
    ] {
        let taps = request.resolve().unwrap().coefficients().unwrap();
        let name = format!("{name}_b");
        assert_close(&taps, &fieldtrip.values(&name), 1e-13, &name);
    }
    // FieldTrip converts to minimum phase by another method, so only the length is
    // compared.
    let minimum = windowed_sinc(bandpass(5.0, 40.0), WindowedSincTaper::Blackman, None)
        .resolve()
        .unwrap();
    assert_eq!(
        minimum.taps,
        fieldtrip.values("firws_bp5_40_blackman_minphase_b").len()
    );

    for (name, band) in [
        ("fir_lp40_twopass", lowpass(40.0)),
        ("fir_hp5_onepass", highpass(5.0)),
        ("fir_bp5_40_onepass", bandpass(5.0, 40.0)),
        ("fir_bs45_55_onepass", bandstop(45.0, 55.0)),
    ] {
        let request = CutoffScaledSincRequest {
            sample_rate_hz: RATE,
            band,
            order: None,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        };
        let taps = request.resolve().unwrap().coefficients().unwrap();
        let name = format!("{name}_b");
        assert_close(&taps, &fieldtrip.values(&name), 1e-12, &name);
    }
    // An even tap count band-pass, scaled at the band's arithmetic center.
    let even = CutoffScaledSincRecipe {
        taps: 34,
        band: bandpass(5.0, 40.0),
        sample_rate_hz: RATE,
        max_taps: DEFAULT_FIR_TAP_LIMIT,
    };
    assert_close(
        &even.coefficients().unwrap(),
        &fieldtrip.values("scipy_firwin_bp5_40_34"),
        1e-13,
        "scipy_firwin_bp5_40_34",
    );
}

#[test]
fn least_squares_designs_match_reference() {
    let reference = oracle();
    assert_eq!(
        reference.scipy_firls.len(),
        3,
        "the SciPy least-squares cases"
    );
    for (name, case) in &reference.scipy_firls {
        let design = LeastSquaresFir {
            taps: case.taps,
            bands_hz: case.bands.clone(),
            gains: case.desired.clone(),
            weights: case.weight.clone(),
            sample_rate_hz: RATE,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        };
        assert_close(
            &design.coefficients().unwrap(),
            &case.coefficients,
            1e-10,
            &format!("scipy_firls_{name}"),
        );
    }
}

#[test]
fn least_squares_fallback_matches_reference() {
    // `tests/data/firls_reference_scipy.json`, from
    // `crates/dsplib/scripts/make_reference_firls.py`.
    #[derive(Deserialize)]
    struct Reference {
        rate: f64,
        cases: BTreeMap<String, FallbackCase>,
    }
    #[derive(Deserialize)]
    struct FallbackCase {
        #[serde(flatten)]
        design: LeastSquaresCase,
        fallback: bool,
    }
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/firls_reference_scipy.json"
    );
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(path).expect("read the firls reference")).unwrap();
    let fallbacks = reference
        .cases
        .values()
        .filter(|case| case.fallback)
        .count();
    assert!(
        fallbacks >= 2,
        "the reference must exercise SciPy's fallback"
    );
    for (name, case) in &reference.cases {
        let design = LeastSquaresFir {
            taps: case.design.taps,
            bands_hz: case.design.bands.clone(),
            gains: case.design.desired.clone(),
            weights: case.design.weight.clone(),
            sample_rate_hz: reference.rate,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        };
        let ours = design.coefficients().unwrap();
        if !case.fallback {
            assert_close(
                &ours,
                &case.design.coefficients,
                1e-9,
                &format!("firls_{name}"),
            );
            continue;
        }
        // A singular system has many solutions with the same error inside the bands.
        // Which one LAPACK's `gelsy` returns depends on rounding, so the largest band
        // errors are compared.
        let band_error = |taps: &[f64]| {
            let mut worst = 0.0_f64;
            for (band, gains) in case.design.bands.iter().zip(&case.design.desired) {
                for step in 0..=200 {
                    let fraction = f64::from(step) / 200.0;
                    let hz = band[0] + fraction * (band[1] - band[0]);
                    let omega = std::f64::consts::TAU * hz / reference.rate;
                    let (re, im) = taps
                        .iter()
                        .enumerate()
                        .fold((0.0, 0.0), |(re, im), (k, t)| {
                            let angle = omega * k as f64;
                            (re + t * angle.cos(), im - t * angle.sin())
                        });
                    let wanted = gains[0] + fraction * (gains[1] - gains[0]);
                    assert!(re.is_finite() && im.is_finite());
                    worst = worst.max((re.hypot(im) - wanted).abs());
                }
            }
            worst
        };
        let (got, scipy) = (band_error(&ours), band_error(&case.design.coefficients));
        println!("firls_{name} (SciPy fallback): band error {got:e}, SciPy {scipy:e}");
        // The 1e-8 floor is rounding on a unit gain when both fits are exact.
        assert!(
            got <= 1.01 * scipy + 1e-8,
            "firls_{name}: {got:e} against {scipy:e}"
        );
    }
}

#[test]
fn filtered_outputs_match_reference() {
    let fieldtrip = oracle();
    let samples = recording();
    let x = Planar::new(&samples, 3).unwrap();
    let cancel = AtomicBool::new(false);

    // For `onepass-zerophase`, repeat each endpoint over the filter's reach and apply the
    // zero-phase filter. `firws_hp1_hann_df0_5` has 3101 taps for 1000 samples.
    for name in [
        "firws_hp1_hann_df0_5",
        "firws_lp40_hamming",
        "firws_hp5_kaiser",
        "firws_bs45_55_hann",
        "firws_lp40_hamming_reverse_zerophase",
        "firws_bp5_40_hamming_df3",
        "firws_lp100_kaiser_df7",
    ] {
        let taps = fieldtrip.values(&format!("{name}_b"));
        let filtered = fir_segment(
            x,
            &taps,
            PhaseMode::Zero,
            FirPadding::EdgeUnlimited,
            &cancel,
        )
        .unwrap();
        assert_close(filtered.samples(), &fieldtrip.values(name), 1e-10, name);
    }

    // Every other direction is MATLAB filter or filtfilt. FieldTrip subtracts
    // each channel's mean first for a high-pass or band-pass.
    for (name, detrend, direction) in [
        ("fir_hp5_onepass", Detrend::Constant, Direction::Forward),
        ("fir_bp5_40_onepass", Detrend::Constant, Direction::Forward),
        ("fir_bs45_55_onepass", Detrend::None, Direction::Forward),
        (
            "fir_hp5_onepass_reverse",
            Detrend::Constant,
            Direction::Reverse,
        ),
        (
            "fir_lp40_twopass",
            Detrend::None,
            Direction::ForwardBackward,
        ),
        (
            "firls_bp5_40_twopass",
            Detrend::Constant,
            Direction::ForwardBackward,
        ),
        (
            "fir_bp5_40_twopass_reverse",
            Detrend::Constant,
            Direction::BackwardForward,
        ),
        (
            "fir_lp40_twopass_average",
            Detrend::None,
            Direction::AverageOfBothOrders,
        ),
    ] {
        let taps = fieldtrip.values(&format!("{name}_b"));
        let filtered = fir_passes(x, &taps, direction, detrend, &cancel).unwrap();
        assert_close(filtered.samples(), &fieldtrip.values(name), 1e-12, name);
    }

    for (name, band) in [
        ("brickwall_bp5_40", bandpass(5.0, 40.0)),
        ("brickwall_bs45_55", bandstop(45.0, 55.0)),
        ("brickwall_lp40", lowpass(40.0)),
        ("brickwall_hp5", highpass(5.0)),
    ] {
        let filtered = brickwall_filter(x, RATE, band).unwrap();
        assert_close(filtered.samples(), &fieldtrip.values(name), 1e-12, name);
    }
    let odd: Vec<f64> = x.rows().flat_map(|row| row[..999].to_vec()).collect();
    let filtered =
        brickwall_filter(Planar::new(&odd, 3).unwrap(), RATE, bandpass(5.0, 40.0)).unwrap();
    assert_close(
        filtered.samples(),
        &fieldtrip.values("brickwall_bp5_40_odd"),
        1e-12,
        "brickwall_bp5_40_odd",
    );
}

#[test]
fn kaiser_order_and_attenuation_match_reference() {
    // SciPy 1.17.1 `kaiserord(A, width / (fs / 2))` and `kaiser_atten` at 1 kHz.
    let rate = 1000.0;
    let orders = [
        (60.0, 4.0, 908, 5.65326),
        (8.0, 50.0, 2, 0.0),
        (15.0, 10.0, 51, 0.0),
        (21.0, 10.0, 92, 0.0),
        (35.0, 3.0, 630, 2.782893370471638),
        (100.0, 1.0, 6413, 10.06126),
        (-60.0, 4.0, 908, 5.65326),
    ];
    for (attenuation, width, taps, beta) in orders {
        let (got_taps, window) =
            dsplib::kaiserord(width, attenuation, rate, DEFAULT_FIR_TAP_LIMIT).unwrap();
        assert_eq!(got_taps, taps, "{attenuation} dB over {width} Hz");
        let Window::Kaiser { beta: got_beta } = window else {
            panic!("kaiserord gave {window:?}");
        };
        assert!((got_beta - beta).abs() < 1e-12, "{got_beta} vs {beta}");
    }
    assert!(dsplib::kaiserord(10.0, 7.9, rate, DEFAULT_FIR_TAP_LIMIT).is_err());
    for (taps, width, attenuation) in [(101, 10.0, 22.307078426905356), (2, 3.0, 7.993071235280716)]
    {
        let got = dsplib::kaiser_atten(taps, width, rate).unwrap();
        assert!((got - attenuation).abs() < 1e-12, "{got} vs {attenuation}");
    }
}

#[test]
fn fir_designs_match_reference() {
    // `tests/data/firwin_reference_scipy.json`, from
    // `crates/dsplib/scripts/make_reference_firwin.py`. SciPy scales a band-pass at the center
    // of its band.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/firwin_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let rate = reference["rate"].as_f64().unwrap();
    let mut largest = 0.0_f64;
    for case in reference["cases"].as_array().unwrap() {
        let design = dsplib::FirDesign {
            taps: case["taps"].as_u64().unwrap() as usize,
            band: serde_json::from_value(case["band"].clone()).unwrap(),
            window: serde_json::from_value(case["window"].clone()).unwrap(),
            sample_rate_hz: rate,
            max_taps: DEFAULT_FIR_TAP_LIMIT,
        };
        let want: Vec<f64> = case["coefficients"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let name = format!("{:?} {:?} {}", design.band, design.window, design.taps);
        let error = assert_close(&design.coefficients().unwrap(), &want, 1e-12, &name);
        largest = largest.max(error);
    }
    println!("MEASURED fir_designs_vs_fieldtrip_scipy::fir_design {largest:e}");
}
