// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! FFT resampling with every window and pad mode against MNE, and padding
//! against NumPy.

use std::sync::atomic::AtomicBool;

use dsplib_filter::pad_into;
use dsplib_multirate::{
    DspError, FftOptions, FftPadding, FftWindow, PadMode, Planar, SegmentResampleMethod,
    SignalBlockLimits, Window, resample_segment, resample_segment_fft,
};

fn reference() -> serde_json::Value {
    // `tests/data/fft_resample_reference_mne.json`, from
    // `crates/dsplib-multirate/scripts/make_reference_fft_resample.py`.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/fft_resample_reference_mne.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the MNE reference")).unwrap();
    assert_eq!(reference["mne_version"], "1.11.0");
    assert_eq!(reference["numpy_version"], "1.26.4");
    reference
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
}

#[test]
fn pad_into_matches_reference_for_every_mode_and_length() {
    let reference = reference();
    let signal: Vec<f64> = serde_json::from_value(reference["pad_signal"].clone()).unwrap();
    let cases = reference["pads"].as_array().unwrap();
    let mut padded = Vec::new();
    let mut largest = 0.0_f64;
    for case in cases {
        let mode: PadMode = serde_json::from_value(case["pad"].clone()).unwrap();
        let left = case["left"].as_u64().unwrap() as usize;
        let right = case["right"].as_u64().unwrap() as usize;
        pad_into(&signal, left, right, mode, &mut padded);
        let want: Vec<f64> = serde_json::from_value(case["padded"].clone()).unwrap();
        assert!(
            worst(&padded, &want) <= 1e-15,
            "{mode:?} ({left}, {right}): {padded:?} against {want:?}"
        );
        largest = largest.max(worst(&padded, &want));
    }
    println!("MEASURED resample_fft_vs_mne::pad_into {largest:e}");
    assert_eq!(cases.len(), 60);
}

#[test]
fn fft_resampling_matches_reference_for_every_window_and_pad() {
    let reference = reference();
    let rows: Vec<Vec<f64>> = serde_json::from_value(reference["input"].clone()).unwrap();
    let limits = SignalBlockLimits {
        max_channels: 8,
        max_frames: 1000,
        max_block_bytes: 1 << 20,
    };
    let cancel = AtomicBool::new(false);
    let cases = reference["cases"].as_array().unwrap();
    let mut public = 0;
    let mut largest = 0.0_f64;
    for case in cases {
        let frames = case["frames"].as_u64().unwrap() as usize;
        let samples: Vec<f64> = rows.iter().flat_map(|row| row[..frames].to_vec()).collect();
        let input = Planar::new(&samples, rows.len()).unwrap();
        let padding: FftPadding = serde_json::from_value(case["padding"].clone()).unwrap();
        let window: Window = serde_json::from_value(case["window"].clone()).unwrap();
        let pad: PadMode = serde_json::from_value(case["pad"].clone()).unwrap();
        let method = SegmentResampleMethod::Fft {
            padding,
            window,
            pad,
        };
        let resampled = resample_segment(
            input,
            &limits,
            case["input_rate_hz"].as_f64().unwrap(),
            case["output_rate_hz"].as_f64().unwrap(),
            &method,
            &cancel,
        )
        .unwrap();
        let want: Vec<f64> = serde_json::from_value::<Vec<Vec<f64>>>(case["resampled"].clone())
            .unwrap()
            .concat();
        let off = worst(resampled.samples(), &want);
        assert!(
            off <= 1e-12,
            "{method:?} at {frames} frames: off by {off:e}"
        );
        largest = largest.max(off);
        public += usize::from(case["mne_public"].as_bool().unwrap_or(false));
    }
    println!("MEASURED resample_fft_vs_mne::fft_every_window_and_pad {largest:e}");
    assert_eq!(cases.len(), 124);
    // The generator marks the cases whose reference equals the output of
    // `mne.filter.resample`. At least one must be present.
    assert!(public > 0);
}

#[test]
fn fft_resampling_json_fills_the_default_window_and_pad() {
    let method: SegmentResampleMethod =
        serde_json::from_str(r#"{"method": "fft", "padding": "auto"}"#).unwrap();
    assert_eq!(
        method,
        SegmentResampleMethod::Fft {
            padding: FftPadding::Auto,
            window: Window::Rectangular,
            pad: PadMode::ReflectLimited,
        }
    );
}

fn custom_window(
    samples: &[f64],
    up: f64,
    down: f64,
    window: FftWindow<'_>,
) -> Result<Vec<f64>, DspError> {
    let input = Planar::new(samples, 1)?;
    let options = FftOptions {
        padding: FftPadding::AtLeast(2),
        pad: PadMode::ReflectLimited,
        window,
    };
    let limits = SignalBlockLimits {
        max_channels: 1,
        max_frames: 16,
        max_block_bytes: 1024,
    };
    let result = resample_segment_fft(input, &limits, down, up, options, &AtomicBool::new(false))?;
    Ok(result.samples().to_vec())
}

#[test]
fn custom_fft_windows_match_mne_on_padded_segments() {
    // MNE 1.11.0, mne.filter.resample(x, up=up, down=down, npad=2,
    // window=w, pad="reflect_limited", method="fft") with the inputs below.
    let samples = [1.0, -2.0, 3.0, 4.0, -1.0, 2.0];
    let weights = [1.0, 0.1, 0.8, -0.1, 0.4, 0.5, 0.2, 0.6, 0.9];
    let length = FftPadding::AtLeast(2).padded_len(5, 1.0, 2.0).unwrap();
    assert_eq!(length, weights.len());
    let got = custom_window(&samples[..5], 2.0, 1.0, FftWindow::Values(&weights)).unwrap();
    let want = [
        -0.05571962614756441,
        -1.3339788473752787,
        -1.4328578180798348,
        -0.39447476346438864,
        1.0102821454894817,
        2.071846333362467,
        2.418207542860389,
        1.772639948764332,
        0.024818968485143027,
        -2.301771534386048,
    ];
    assert!(worst(&got, &want) < 1e-12);

    // w = lambda f: 1 + f - 2*f*f
    let window = FftWindow::Function(&|f| 1.0 + f - 2.0 * f * f);
    let got = custom_window(&samples, 1.0, 2.0, window).unwrap();
    let want = [0.8657306764100415, 1.4074613528200826, 2.077077294359835];
    assert!(worst(&got, &want) < 1e-12);
}

#[test]
fn custom_fft_window_checks_every_padded_bin() {
    let samples = [1.0, 2.0, 3.0, 4.0];
    assert!(matches!(
        custom_window(&samples, 1.0, 2.0, FftWindow::Values(&[1.0; 4])),
        Err(DspError::Invalid(_))
    ));
    let nyquist = FftWindow::Function(&|f| if f == -0.5 { f64::NAN } else { 1.0 });
    assert!(matches!(
        custom_window(&samples, 1.0, 2.0, nyquist),
        Err(DspError::NonFinite(_))
    ));
    let mut weights = [1.0; 8];
    weights[7] = f64::INFINITY;
    assert!(matches!(
        custom_window(&samples, 1.0, 2.0, FftWindow::Values(&weights)),
        Err(DspError::NonFinite(_))
    ));
}
