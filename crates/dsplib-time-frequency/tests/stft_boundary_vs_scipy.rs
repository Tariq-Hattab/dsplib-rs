// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! STFT boundary extension and padding against SciPy across window sizes and hops.

use std::sync::atomic::AtomicBool;

use dsplib_time_frequency::{
    Detrend, MemoryTimeFrequencySink, Planar, Scaling, StftBoundary, StftFrameTime, StftOptions,
    StftPlan, TimeFrequencyLimits, Window,
};

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

#[test]
fn every_boundary_and_padding_matches_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/stft_boundary_reference_scipy.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let rate = reference["rate"].as_f64().unwrap();
    let signal = numbers(&reference["signal"]);
    let input = Planar::new(&signal, 1).unwrap();
    let limits = TimeFrequencyLimits {
        max_samples: 64,
        max_channels: 1,
        max_frequencies: 64,
        max_times: 64,
        max_fft_samples: 64,
        max_wavelet_order: 1,
        max_output_bytes: 1 << 20,
        max_buffer_bytes: 1 << 20,
    };
    let cancel = AtomicBool::new(false);
    let cases = reference["cases"].as_array().unwrap();
    for case in cases {
        let options = StftOptions {
            sample_rate_hz: rate,
            window_samples: case["window_samples"].as_u64().unwrap() as usize,
            hop_samples: case["hop_samples"].as_u64().unwrap() as usize,
            fft_samples: case["fft_samples"].as_u64().unwrap() as usize,
            window: Window::Hann,
            detrend: Detrend::None,
            scaling: serde_json::from_value::<Scaling>(case["scaling"].clone()).unwrap(),
            frame_time: StftFrameTime::HalfWindow,
            boundary: serde_json::from_value::<StftBoundary>(case["boundary"].clone()).unwrap(),
            padded: case["padded"].as_bool().unwrap(),
        };
        let what = format!(
            "window {} hop {} {:?} padded {}",
            options.window_samples, options.hop_samples, options.boundary, options.padded
        );
        let plan = StftPlan::new(signal.len(), 1, &options, &limits).unwrap();
        let dense = plan.transform(input, &cancel).unwrap();
        let times = numbers(&case["times"]);
        assert_eq!(dense.times_seconds.len(), times.len(), "{what}: frames");
        for (a, b) in dense.times_seconds.iter().zip(&times) {
            assert!((a - b).abs() < 1e-12, "{what}: time {a} vs {b}");
        }
        let real = numbers(&case["real"]);
        let imaginary = numbers(&case["imaginary"]);
        assert_eq!(dense.coefficients.len(), real.len(), "{what}: values");
        let scale = real
            .iter()
            .chain(&imaginary)
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        for (got, (re, im)) in dense.coefficients.iter().zip(real.iter().zip(&imaginary)) {
            assert!(
                (got.re - re).abs() <= 1e-12 * scale && (got.im - im).abs() <= 1e-12 * scale,
                "{what}: {got} vs {re}+{im}i"
            );
        }
        for tile in [1, 2, 5] {
            let mut sink = MemoryTimeFrequencySink::new(1 << 20, tile).unwrap();
            plan.stream_executor(tile)
                .unwrap()
                .transform_to(input, &mut sink, &cancel)
                .unwrap();
            assert_eq!(
                sink.into_result().unwrap(),
                dense,
                "{what}: tiles of {tile}"
            );
            let mut sink = MemoryTimeFrequencySink::new(1 << 20, tile).unwrap();
            let mut source = input;
            plan.stream_executor(tile)
                .unwrap()
                .transform_source_to(&mut source, &mut sink, &cancel)
                .unwrap();
            assert_eq!(
                sink.into_result().unwrap(),
                dense,
                "{what}: source tiles of {tile}"
            );
        }
    }
    assert_eq!(cases.len(), 80);
}
