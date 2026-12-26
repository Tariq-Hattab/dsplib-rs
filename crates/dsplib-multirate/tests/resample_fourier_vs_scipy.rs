// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Fourier resampling with every window form, domain and length change against
//! SciPy.

use std::sync::atomic::AtomicBool;

use num_complex::Complex64;

use dsplib_multirate::{
    DspError, FourierDomain, Planar, SpectrumWindow, Window, fourier_resample,
    fourier_resample_complex, fourier_resample_times,
};

fn list(value: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap()
}

fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|value| value.is_finite()));
    got.iter()
        .zip(want)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
}

fn complex(value: &serde_json::Value) -> Vec<Complex64> {
    list(&value[0])
        .into_iter()
        .zip(list(&value[1]))
        .map(|(re, im)| Complex64::new(re, im))
        .collect()
}

#[test]
fn fourier_resample_matches_reference() {
    // `tests/data/fourier_resample_reference_scipy.json`, from
    // `crates/dsplib-multirate/scripts/make_reference_fourier_resample.py`.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/fourier_resample_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let rows: Vec<Vec<f64>> = serde_json::from_value(reference["real"].clone()).unwrap();
    let signal = complex(&reference["complex"]);
    let cancel = AtomicBool::new(false);
    let cases = reference["cases"].as_array().unwrap();
    let (mut worst_real, mut worst_complex) = (0.0_f64, 0.0_f64);
    for case in cases {
        let frames = case["frames"].as_u64().unwrap() as usize;
        let num = case["num"].as_u64().unwrap() as usize;
        let values = case.get("values").map(list);
        // `null` is no window, and `"values"` marks the values the case lists.
        let shape: Option<Window> = match &case["window"] {
            serde_json::Value::Null => None,
            serde_json::Value::String(text) if text == "values" => None,
            window => Some(serde_json::from_value(window.clone()).unwrap()),
        };
        let window = match (&values, shape) {
            (Some(values), _) => Some(SpectrumWindow::Values(values)),
            (None, Some(shape)) => Some(SpectrumWindow::Shape(shape)),
            (None, None) => None,
        };
        let name = format!("{frames} to {num} with {window:?}");
        let samples: Vec<f64> = rows.iter().flat_map(|row| row[..frames].to_vec()).collect();
        let input = Planar::new(&samples, rows.len()).unwrap();
        let resampled = fourier_resample(input, num, window, &cancel).unwrap();
        let want: Vec<f64> = serde_json::from_value::<Vec<Vec<f64>>>(case["real"].clone())
            .unwrap()
            .concat();
        let off = worst(resampled.samples(), &want);
        assert!(off <= 1e-12, "{name}: real off by {off:e}");
        worst_real = worst_real.max(off);
        for (domain, key) in [
            (FourierDomain::Time, "complex_time"),
            (FourierDomain::Frequency, "complex_freq"),
        ] {
            let got = fourier_resample_complex(&signal[..frames], num, window, domain).unwrap();
            assert!(got.iter().all(|value| value.is_finite()));
            let want = complex(&case[key]);
            let off = got
                .iter()
                .zip(&want)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).norm()));
            assert_eq!(got.len(), want.len());
            // Each frequency bin sums contributions from all input frames. Scale the error bound
            // by the frame count.
            assert!(
                off <= 1e-12 * frames as f64,
                "{name} {domain:?}: off by {off:e}"
            );
            worst_complex = worst_complex.max(off / frames as f64);
        }
    }
    println!("MEASURED resample_fourier_vs_scipy::fourier_resample {worst_real:e}");
    println!("MEASURED resample_fourier_vs_scipy::fourier_resample_complex {worst_complex:e}");
    assert_eq!(cases.len(), 35);
    let times = list(&reference["times_input"]);
    let got = fourier_resample_times(
        times[0],
        times[1] - times[0],
        times.len(),
        reference["times_num"].as_u64().unwrap() as usize,
    );
    assert!(worst(&got, &list(&reference["times"])) <= 1e-15);
    println!(
        "MEASURED resample_fourier_vs_scipy::fourier_resample_times {:e}",
        worst(&got, &list(&reference["times"]))
    );
}

#[test]
fn fourier_resample_rejects_empty_lengths_and_a_mismatched_window() {
    let cancel = AtomicBool::new(false);
    let samples = [1.0, 2.0, 3.0, 4.0];
    let input = Planar::new(&samples, 1).unwrap();
    assert!(fourier_resample(input, 0, None, &cancel).is_err());
    let short = [1.0, 1.0];
    assert!(fourier_resample(input, 3, Some(SpectrumWindow::Values(&short)), &cancel).is_err());
    assert!(fourier_resample_complex(&[], 3, None, FourierDomain::Time).is_err());
}

#[test]
fn fourier_resample_rejects_oversized_outputs_before_planning() {
    let input = Planar::new(&[1.0, 2.0], 2).unwrap();
    let num = isize::MAX as usize / size_of::<f64>();
    assert!(matches!(
        fourier_resample(input, num, None, &AtomicBool::new(false)),
        Err(DspError::Invalid(_))
    ));
    assert!(matches!(
        fourier_resample_complex(&[Complex64::default()], num, None, FourierDomain::Frequency),
        Err(DspError::Invalid(_))
    ));
}

#[test]
fn complex_resampling_reports_overflow_in_the_weighted_spectrum() {
    let signal = [Complex64::new(f64::MAX, 0.0)];
    let window = Some(SpectrumWindow::Values(&[2.0]));
    assert!(matches!(
        fourier_resample_complex(&signal, 1, window, FourierDomain::Frequency),
        Err(DspError::NonFinite(_))
    ));
}
