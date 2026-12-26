// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Finite impulse response (FIR) designs against MNE's `create_filter`, for every phase and length
//! form and for one or several stop bands. Some band-stops have automatic transition widths that
//! meet the cap at the edge or at Nyquist.

use dsplib_filter::{
    BandRequest, FirDesignMethod, PhaseMode, StopBand, Window, minimum_phase, minimum_phase_half,
};

fn list(value: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap()
}

#[test]
fn fir_designs_match_reference_for_every_phase_and_length() {
    // `tests/data/fir_design_reference_mne.json`, from
    // `crates/dsplib-filter/scripts/make_reference_fir_design.py`.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/fir_design_reference_mne.json"
    );
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the MNE reference")).unwrap();
    assert_eq!(reference["mne_version"], "1.11.0");
    let rate = reference["sample_rate_hz"].as_f64().unwrap();
    let cases = reference["cases"].as_array().unwrap();
    let (mut built, mut rejected) = (0, 0);
    let mut largest = 0.0_f64;
    let file_rate = rate;
    for case in cases {
        // The transition-cap cases carry their own sampling rate.
        let rate = case
            .get("sample_rate_hz")
            .map_or(file_rate, |v| v.as_f64().unwrap());
        let low = case["low_hz"].as_f64();
        let high = case["high_hz"].as_f64();
        let mut request = match case["band"].as_str().unwrap() {
            "lowpass" => BandRequest::lowpass(high.unwrap()),
            "highpass" => BandRequest::highpass(low.unwrap()),
            "bandpass" => BandRequest::bandpass(low.unwrap(), high.unwrap()),
            // MNE's band-stop has `l_freq` above `h_freq`.
            "bandstop" => BandRequest::bandstop(high.unwrap(), low.unwrap()),
            "bandstops" => {
                let (uppers, lowers) = (list(&case["low_hz"]), list(&case["high_hz"]));
                let widths = |key: &str| case.get(key).map(list);
                let (lower_widths, upper_widths) =
                    (widths("h_trans_bandwidth"), widths("l_trans_bandwidth"));
                let band = |i: usize| StopBand {
                    low_hz: lowers[i],
                    high_hz: uppers[i],
                    low_transition_hz: lower_widths.as_ref().map(|w| w[i]),
                    high_transition_hz: upper_widths.as_ref().map(|w| w[i]),
                };
                let first = band(0);
                BandRequest {
                    low_transition_hz: first.low_transition_hz,
                    high_transition_hz: first.high_transition_hz,
                    more_stop_bands: (1..lowers.len()).map(band).collect(),
                    ..BandRequest::bandstop(first.low_hz, first.high_hz)
                }
            }
            other => panic!("unknown band {other}"),
        };
        if case["band"] != "bandstops" {
            request.low_transition_hz = case.get("h_trans_bandwidth").and_then(|v| v.as_f64());
            request.high_transition_hz = case.get("l_trans_bandwidth").and_then(|v| v.as_f64());
        }
        request.window = match case["window"].as_str().unwrap() {
            "hamming" => Window::Hamming,
            "hann" => Window::Hann,
            other => panic!("unknown window {other}"),
        };
        match &case["length"] {
            serde_json::Value::String(text) if text == "auto" => {}
            serde_json::Value::String(text) => {
                request.length_seconds = Some(text.trim_end_matches('s').parse().unwrap());
            }
            count => request.taps = Some(count.as_u64().unwrap() as usize),
        }
        let phase = match case["phase"].as_str().unwrap() {
            "zero" => PhaseMode::Zero,
            "zero-double" => PhaseMode::ZeroDouble,
            "minimum" => PhaseMode::Minimum,
            "minimum-half" => PhaseMode::MinimumHalf,
            "linear" => PhaseMode::Forward,
            other => panic!("unknown phase {other}"),
        };
        let design = match case["fir_design"].as_str().unwrap() {
            "firwin" => FirDesignMethod::WindowedSinc,
            _ => FirDesignMethod::FrequencySampling,
        };
        let name = format!(
            "{} {} {} {} {} {} {}",
            case["band"],
            case["low_hz"],
            case["high_hz"],
            case["fir_design"],
            case["phase"],
            case["length"],
            case["window"]
        );
        let got = request.design_taps(rate, design, phase);
        if case.get("error").is_some() {
            assert!(got.is_err(), "{name}: MNE rejects it ({})", case["error"]);
            rejected += 1;
            continue;
        }
        let got = got.unwrap_or_else(|error| panic!("{name}: {error}"));
        let want = list(&case["design"]);
        assert_eq!(got.len(), want.len(), "{name}");
        let scale = want.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let off = got
            .iter()
            .zip(&want)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(off <= 1e-12 * scale, "{name}: design off by {off:e}");
        largest = largest.max(off / scale);
        let applied = match phase {
            PhaseMode::Minimum => minimum_phase(&got).unwrap(),
            PhaseMode::MinimumHalf => minimum_phase_half(&got).unwrap(),
            _ => got,
        };
        // Only a minimum-phase conversion changes the design.
        let want = case.get("taps").map_or_else(|| want.clone(), list);
        assert_eq!(applied.len(), want.len(), "{name}: applied taps");
        let off = applied
            .iter()
            .zip(&want)
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        // The log of a near-zero magnitude amplifies rounding. The tolerance is ten times
        // the change of SciPy's conversion under last-place changes of the design.
        let tolerance = case
            .get("scipy_ulp_sensitivity")
            .map_or(0.0, |v| 10.0 * v.as_f64().unwrap())
            .max(1e-12 * scale);
        assert!(off <= tolerance, "{name}: applied taps off by {off:e}");
        built += 1;
    }
    println!("MEASURED fir_design_vs_mne::design_taps {largest:e}");
    assert_eq!((built, rejected), (287, 113));
}
