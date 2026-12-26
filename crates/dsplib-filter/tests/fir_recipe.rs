// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests how the public API converts passband edges and transition widths into filter designs.

use dsplib_filter::{
    BandRequest, FilterLength, FirBand, LengthTarget, PhaseMode, Window, fir_filter_length,
    fir_magnitude_db, minimum_phase, minimum_phase_half,
};

const RATE: f64 = 1000.0;

#[test]
fn the_transition_rule_is_a_quarter_floored_at_two_hertz() {
    // The default width is a quarter of the edge frequency, raised to at least 2 Hz and then
    // capped at the edge.
    let low = BandRequest::highpass(1.0).resolve(RATE).unwrap();
    // A quarter of 1 Hz is 0.25, floored to 2, then capped at the edge: 1.
    assert_eq!(low.low_transition_hz, Some(1.0));

    let middle = BandRequest::highpass(4.0).resolve(RATE).unwrap();
    // A quarter of 4 is 1, floored to 2, and 2 fits under the edge.
    assert_eq!(middle.low_transition_hz, Some(2.0));

    let high = BandRequest::highpass(40.0).resolve(RATE).unwrap();
    assert_eq!(high.low_transition_hz, Some(10.0));

    // On the low-pass side the cap is the room up to Nyquist.
    let near = BandRequest::lowpass(495.0).resolve(RATE).unwrap();
    assert_eq!(near.high_transition_hz, Some(5.0));
    let ordinary = BandRequest::lowpass(40.0).resolve(RATE).unwrap();
    assert_eq!(ordinary.high_transition_hz, Some(10.0));
}

#[test]
fn the_length_rule_is_the_tapers_factor_over_the_narrowest_transition() {
    // A 1 to 40 Hz band-pass at 1000 Hz with a Hamming taper has 3301 taps.
    let recipe = BandRequest::bandpass(1.0, 40.0).resolve(RATE).unwrap();
    assert_eq!(recipe.low_transition_hz, Some(1.0));
    assert_eq!(recipe.high_transition_hz, Some(10.0));
    // Hamming: 3.3 / 1.0 seconds at 1000 Hz, rounded up and made odd.
    assert_eq!(recipe.design.taps, 3301);
    println!(
        "RECIPE 1-40Hz taps={} low_trans={:?} high_trans={:?}",
        recipe.design.taps, recipe.low_transition_hz, recipe.high_transition_hz
    );

    let mut hann = BandRequest::bandpass(1.0, 40.0);
    hann.window = Window::Hann;
    assert_eq!(hann.resolve(RATE).unwrap().design.taps, 3101);
    let mut blackman = BandRequest::bandpass(1.0, 40.0);
    blackman.window = Window::Blackman;
    assert_eq!(blackman.resolve(RATE).unwrap().design.taps, 5001);
}

#[test]
fn the_cutoff_sits_half_a_transition_outside_the_passband() {
    // A 1 Hz high-pass keeps 1 Hz, so its -6 dB point is below 1 Hz.
    let recipe = BandRequest::highpass(1.0).resolve(RATE).unwrap();
    let cutoff = match recipe.band {
        FirBand::Highpass { cutoff_hz } => cutoff_hz,
        other => panic!("{other:?}"),
    };
    assert_eq!(cutoff, 0.5);
    assert_eq!(recipe.low_stop_hz, Some(0.0));

    let coefficients = recipe.coefficients().unwrap();
    let measured = fir_magnitude_db(&coefficients, &[0.5, 1.0, 10.0], RATE).unwrap();
    println!(
        "RECIPE_HIGHPASS 0.5Hz={:.2}dB 1Hz={:.2}dB 10Hz={:.2}dB",
        measured[0], measured[1], measured[2]
    );
    assert!(
        (measured[0] + 6.0).abs() < 0.5,
        "the cutoff was {}",
        measured[0]
    );
    // The gain at the passband edge is close to one.
    assert!(measured[1].abs() < 0.5, "1 Hz was {}", measured[1]);
    assert!(measured[2].abs() < 0.1);
}

#[test]
fn the_resolved_filter_passes_the_requested_band() {
    let recipe = BandRequest::bandpass(1.0, 40.0).resolve(RATE).unwrap();
    let coefficients = recipe.coefficients().unwrap();
    let measured =
        fir_magnitude_db(&coefficients, &[0.0, 1.0, 10.0, 40.0, 60.0, 200.0], RATE).unwrap();
    println!(
        "RECIPE_BANDPASS DC={:.1}dB 1Hz={:.2}dB 10Hz={:.2}dB 40Hz={:.2}dB \
             60Hz={:.1}dB 200Hz={:.1}dB",
        measured[0], measured[1], measured[2], measured[3], measured[4], measured[5]
    );
    // Zero frequency is only half a transition below the cutoff, so its attenuation is
    // less than the taper's stopband level.
    assert!(measured[0] < -40.0, "DC leaked at {}", measured[0]);
    for value in &measured[1..4] {
        assert!(value.abs() < 0.5, "the passband was {value} dB");
    }
    // MNE states 53 dB for the Hamming stopband.
    for value in &measured[4..] {
        assert!(*value < -53.0, "the stopband was {value} dB");
    }
}

#[test]
fn a_band_stop_puts_its_transitions_inside_the_band() {
    // The stopband is between the edges, so the cutoffs move inward.
    let recipe = BandRequest::bandstop(40.0, 80.0).resolve(RATE).unwrap();
    let (low, high) = match recipe.band {
        FirBand::Bandstop { low_hz, high_hz } => (low_hz, high_hz),
        other => panic!("{other:?}"),
    };
    // MNE 1.11 `create_filter(None, 1000, 80, 40)`: 331 taps and the gain curve
    // [0:1, 40:1, 50:0, 60:0, 80:1, 500:1]. MNE measures -0.01 dB at 10 Hz,
    // -56.2 dB at 55 Hz and 0.0 dB at 200 Hz.
    assert_eq!(recipe.low_transition_hz, Some(10.0));
    assert_eq!(recipe.high_transition_hz, Some(20.0));
    assert_eq!(recipe.low_stop_hz, Some(50.0));
    assert_eq!(recipe.high_stop_hz, Some(60.0));
    assert_eq!(low, 45.0);
    assert_eq!(high, 70.0);
    assert_eq!(recipe.design.taps, 331);
    assert_eq!(
        recipe.design.frequencies_hz,
        [0.0, 40.0, 50.0, 60.0, 80.0, 500.0]
    );
    assert_eq!(recipe.design.gains, [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
    let coefficients = recipe.coefficients().unwrap();
    let measured = fir_magnitude_db(&coefficients, &[10.0, 55.0, 200.0], RATE).unwrap();
    for (got, want) in measured.iter().zip([-0.01, -56.2, 0.0]) {
        assert!((got - want).abs() < 0.05, "{measured:?}");
    }
    // 40 to 60 Hz: the 5 Hz from the pass edge at 40 Hz to the crossed stop
    // edge at 45 Hz needs 661 taps, and MNE rejects the 331 it chose.
    let crossed = BandRequest::bandstop(40.0, 60.0).resolve(RATE).unwrap();
    let error = crossed.coefficients().unwrap_err();
    assert!(error.to_string().contains("which needs 661"), "{error}");
}

#[test]
fn a_band_stop_with_crossing_stop_edges_is_rejected() {
    // 55 to 65 Hz: MNE's transitions are 13.75 and 16.25 Hz, so the stop
    // edges land at 68.75 and 48.75 Hz, outside the band. MNE raises "Stop
    // bands are not sufficiently separated."
    let error = BandRequest::bandstop(55.0, 65.0).resolve(RATE).unwrap_err();
    assert!(
        error.to_string().contains("passes another band's edge"),
        "{error}"
    );
}

#[test]
fn a_taper_with_no_published_rule_needs_a_stated_tap_count() {
    // A taper with no published factor is rejected until `taps` is set.
    let mut request = BandRequest::lowpass(40.0);
    request.window = Window::Nuttall;
    assert!(request.resolve(RATE).is_err());
    request.taps = Some(301);
    let recipe = request.resolve(RATE).unwrap();
    assert_eq!(recipe.design.taps, 301);
    // An even count is raised to the next odd one.
    request.taps = Some(300);
    assert_eq!(request.resolve(RATE).unwrap().design.taps, 301);
    // One tap stays one tap, as MNE's `filter_length=1`.
    request.taps = Some(1);
    assert_eq!(request.resolve(RATE).unwrap().design.taps, 1);
}

#[test]
fn a_length_in_seconds_matches_reference() {
    // MNE 1.11 `create_filter(None, 1000, 10, 40, filter_length=...)`, with
    // `fir_design` "firwin" and "firwin2": 2001, 1501 and 2001 taps for both.
    let mut request = BandRequest::bandpass(10.0, 40.0);
    for (seconds, mne) in [(2.0, 2001), (1.5, 1501), (2.0004, 2001)] {
        request.length_seconds = Some(seconds);
        assert_eq!(
            request.resolve(RATE).unwrap().design.taps,
            mne,
            "{seconds} s"
        );
        assert_eq!(
            request
                .frequency_sampling_design(RATE, PhaseMode::Zero)
                .unwrap()
                .taps,
            mne,
            "{seconds} s"
        );
    }
    request.taps = Some(301);
    assert!(request.resolve(RATE).is_err());
    request.taps = None;
    request.length_seconds = Some(0.0);
    assert!(request.resolve(RATE).is_err());
}

#[test]
fn the_response_curve_form_doubles_the_taps() {
    let request = BandRequest::bandpass(1.0, 40.0);
    let windowed = request.resolve(RATE).unwrap();
    let curve = request
        .frequency_sampling_design(RATE, PhaseMode::Zero)
        .unwrap();
    assert_eq!(curve.taps, 2 * (windowed.design.taps - 1) + 1);
    // The curve is unity across the passband and zero outside it.
    assert_eq!(curve.frequencies_hz[0], 0.0);
    assert_eq!(
        curve.frequencies_hz[curve.frequencies_hz.len() - 1],
        RATE / 2.0
    );
    assert_eq!(curve.gains[0], 0.0);
    assert_eq!(curve.gains[curve.gains.len() - 1], 0.0);
    for pair in curve.frequencies_hz.windows(2) {
        assert!(pair[1] >= pair[0], "{pair:?} decreases");
    }
    let coefficients = curve.coefficients().unwrap();
    let measured = fir_magnitude_db(&coefficients, &[1.0, 20.0, 40.0, 200.0], RATE).unwrap();
    println!(
        "RECIPE_FREQUENCY_SAMPLING taps={} 1Hz={:.2}dB 20Hz={:.2}dB 40Hz={:.2}dB 200Hz={:.1}dB",
        curve.taps, measured[0], measured[1], measured[2], measured[3]
    );
    for value in &measured[..3] {
        assert!(value.abs() < 1.0, "the passband was {value} dB");
    }
    assert!(measured[3] < -40.0);
}

#[test]
fn malformed_bands_are_rejected() {
    let request = BandRequest::bandpass(1.0, 40.0);
    assert!(request.resolve(0.0).is_err());

    let mut none = BandRequest::bandpass(1.0, 40.0);
    none.low_hz = None;
    none.high_hz = None;
    assert!(none.resolve(RATE).is_err());

    // Reversed edges.
    let mut reversed = BandRequest::bandpass(40.0, 1.0);
    reversed.low_hz = Some(40.0);
    reversed.high_hz = Some(1.0);
    assert!(reversed.resolve(RATE).is_err());

    // Past Nyquist, and at zero.
    let mut past = BandRequest::lowpass(600.0);
    assert!(past.resolve(RATE).is_err());
    past.high_hz = Some(0.0);
    assert!(past.resolve(RATE).is_err());

    // A transition wide enough to reach below DC.
    let mut wide = BandRequest::highpass(5.0);
    wide.low_transition_hz = Some(20.0);
    assert!(wide.resolve(RATE).is_err());

    // Stated transitions whose stop edges reach past the other passband edge
    // of a narrow notch.
    let mut narrow = BandRequest::bandstop(20.0, 22.0);
    narrow.low_transition_hz = Some(10.0);
    narrow.high_transition_hz = Some(10.0);
    assert!(narrow.resolve(RATE).is_err());
    // A band-pass with the same widths is valid, since its transitions point outward.
    let mut apart = BandRequest::bandpass(20.0, 22.0);
    apart.low_transition_hz = Some(10.0);
    apart.high_transition_hz = Some(10.0);
    assert!(apart.resolve(RATE).is_ok());

    // A band-stop with only one edge.
    let mut half = BandRequest::bandstop(55.0, 65.0);
    half.high_hz = None;
    assert!(half.resolve(RATE).is_err());
}

#[test]
fn the_filter_length_matches_reference_for_each_form() {
    let zero = LengthTarget::WindowedSinc(PhaseMode::Zero);
    let auto = FilterLength::Auto {
        window: Window::Hamming,
        narrowest_transition_hz: 0.5,
    };
    // 3.3 / 0.5 Hz = 6.6 s at 1 kHz: 6600, made odd.
    assert_eq!(fir_filter_length(auto, RATE, zero).unwrap(), 6601);
    // A frequency-sampling design doubles the automatic length. Zero phase makes it odd.
    let curve = LengthTarget::FrequencySampling(PhaseMode::Zero);
    assert_eq!(fir_filter_length(auto, RATE, curve).unwrap(), 13201);
    assert_eq!(
        fir_filter_length(FilterLength::Seconds(10.0), RATE, zero).unwrap(),
        10001
    );
    // A length in seconds for the zero-double phase rises to the next power of two.
    let double = LengthTarget::FrequencySampling(PhaseMode::ZeroDouble);
    assert_eq!(
        fir_filter_length(FilterLength::Seconds(1.0), RATE, double).unwrap(),
        1024
    );
    // A processing window is the plain count, at least one sample.
    let window = LengthTarget::Window;
    assert_eq!(
        fir_filter_length(FilterLength::Seconds(10.0), RATE, window).unwrap(),
        10000
    );
    assert_eq!(
        fir_filter_length(FilterLength::Seconds(1e-9), RATE, window).unwrap(),
        1
    );
    assert!(fir_filter_length(auto, RATE, window).is_err());
    assert!(fir_filter_length(FilterLength::Seconds(-1.0), RATE, zero).is_err());
    assert!(fir_filter_length(FilterLength::Taps(0), RATE, window).is_err());
}

#[test]
fn stop_attenuation_and_its_warning_match_reference() {
    // `tests/data/attenuation_reference_mne.json`, from
    // `crates/dsplib-filter/scripts/make_reference_attenuation.py`.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/attenuation_reference_mne.json"
    );
    let value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the attenuation reference"))
            .unwrap();
    let rate = value["rate"].as_f64().unwrap();
    for case in value["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (low, high) = (case["low_hz"].as_f64(), case["high_hz"].as_f64());
        let mut request = match (low, high) {
            (Some(low), Some(high)) if low > high => BandRequest::bandstop(high, low),
            (Some(low), Some(high)) => BandRequest::bandpass(low, high),
            (Some(low), None) => BandRequest::highpass(low),
            (None, Some(high)) => BandRequest::lowpass(high),
            (None, None) => unreachable!("every case has an edge"),
        };
        request.taps = Some(case["taps"].as_u64().unwrap() as usize);
        let recipe = request.resolve(rate).unwrap();
        let phase = match case["phase"].as_str().unwrap() {
            "zero" => PhaseMode::Zero,
            "zero-double" => PhaseMode::ZeroDouble,
            "minimum" => PhaseMode::Minimum,
            _ => PhaseMode::MinimumHalf,
        };
        let design = recipe.coefficients_for(phase).unwrap();
        let applied = match phase {
            PhaseMode::Minimum => minimum_phase(&design).unwrap(),
            PhaseMode::MinimumHalf => minimum_phase_half(&design).unwrap(),
            _ => design,
        };
        let reference: Vec<f64> = case["applied"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(applied.len(), reference.len(), "{name}");
        let attenuation = recipe.stop_attenuation(&applied, phase);
        let mut expected = case["attenuation_db"].as_f64().unwrap();
        if phase == PhaseMode::ZeroDouble {
            expected += 6.0;
        }
        eprintln!("{name}: {attenuation:?}, MNE {expected} dB");
        // A minimum-phase conversion takes the log of the spectrum, which amplifies
        // rounding. One last-place change of MNE's own input moves its 1001-tap result
        // by up to 4e-8 dB.
        let bound = match phase {
            PhaseMode::Minimum | PhaseMode::MinimumHalf => 1e-7,
            _ => 1e-9,
        };
        assert!((attenuation.db - expected).abs() < bound, "{name}");
        assert!(
            (attenuation.frequency_hz - case["frequency_hz"].as_f64().unwrap()).abs() < 1e-9,
            "{name}"
        );
        assert_eq!(
            attenuation.below_minimum(),
            case["warned"].as_bool().unwrap(),
            "{name}"
        );
    }
}
