// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of the analytic signal that use only the public API.

use dsplib_time_frequency::{
    DspError, analytic, envelope, instantaneous_frequency, instantaneous_phase,
};

const RATE: f64 = 1000.0;

/// Returns the frequency nearest `wanted` that completes a whole number of cycles
/// in `length` samples.
///
/// Such a tone is continuous where the segment wraps around, so its envelope is flat.
fn whole_cycles(wanted: f64, length: usize) -> f64 {
    let cycles = (wanted * length as f64 / RATE).round().max(1.0);
    cycles * RATE / length as f64
}

fn tone(frequency: f64, amplitude: f64, length: usize, phase: f64) -> Vec<f64> {
    (0..length)
        .map(|index| {
            amplitude * (2.0 * std::f64::consts::PI * frequency * index as f64 / RATE + phase).cos()
        })
        .collect()
}

/// Returns `values` without the first and last tenth, where the periodic extension
/// distorts a signal that is not periodic in the segment.
fn interior(values: &[f64]) -> &[f64] {
    let margin = values.len() / 10;
    &values[margin..values.len() - margin]
}

#[test]
fn the_real_part_equals_the_input() {
    // A wrong scaling of the spectrum would change the real part.
    let signal = tone(37.0, 3.5, 4096, 0.4);
    let (real, _) = analytic(&signal).unwrap();
    let worst = signal
        .iter()
        .zip(&real)
        .map(|(a, b)| (a - b).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0_f64, f64::max);
    assert!(worst < 1e-10, "real part drifted by {worst}");
}

#[test]
fn a_pure_tone_has_a_flat_envelope_at_its_amplitude() {
    for (wanted, amplitude) in [(10.0, 1.0), (37.0, 3.5), (137.0, 0.25)] {
        let frequency = whole_cycles(wanted, 4096);
        let signal = tone(frequency, amplitude, 4096, 0.0);
        // A tone periodic in the segment has no edge to contaminate, so the
        // envelope is flat across the whole segment, edges included.
        for value in envelope(&signal).unwrap() {
            assert!(
                (value - amplitude).abs() < 1e-9,
                "{frequency} Hz at amplitude {amplitude}: envelope was {value}"
            );
        }
    }
}

#[test]
fn an_amplitude_modulated_tone_recovers_its_modulation() {
    // As in high-gamma analysis, a slow envelope modulates a fast carrier. The
    // transform must return the envelope.
    let length = 8192;
    let carrier = 120.0;
    let modulation = 3.0;
    let signal: Vec<f64> = (0..length)
        .map(|index| {
            let time = index as f64 / RATE;
            let shape = 1.0 + 0.5 * (2.0 * std::f64::consts::PI * modulation * time).sin();
            shape * (2.0 * std::f64::consts::PI * carrier * time).cos()
        })
        .collect();
    let values = envelope(&signal).unwrap();
    let margin = length / 10;
    for (index, value) in values.iter().enumerate().take(length - margin).skip(margin) {
        let time = index as f64 / RATE;
        let expected = 1.0 + 0.5 * (2.0 * std::f64::consts::PI * modulation * time).sin();
        assert!(
            (value - expected).abs() < 0.02,
            "at {time}s the envelope was {value} against {expected}"
        );
    }
}

#[test]
fn the_phase_of_a_tone_advances_at_its_own_frequency() {
    let frequency = whole_cycles(25.0, 4096);
    let signal = tone(frequency, 1.0, 4096, 0.0);
    let phase = instantaneous_phase(&signal).unwrap();
    let expected = 2.0 * std::f64::consts::PI * frequency / RATE;
    for pair in interior(&phase).windows(2) {
        let mut step = pair[1] - pair[0];
        if step < -std::f64::consts::PI {
            step += 2.0 * std::f64::consts::PI;
        }
        assert!(
            (step - expected).abs() < 1e-9,
            "phase advanced by {step} against {expected}"
        );
    }
}

#[test]
fn the_instantaneous_frequency_of_a_tone_is_that_frequency() {
    for wanted in [5.0_f64, 25.0, 137.0] {
        let frequency = whole_cycles(wanted, 4096);
        let signal = tone(frequency, 2.0, 4096, 1.1);
        let values = instantaneous_frequency(&signal, RATE).unwrap();
        assert_eq!(values.len(), signal.len() - 1);
        for value in interior(&values) {
            assert!(
                (value - frequency).abs() < 1e-9,
                "expected {frequency} Hz, measured {value}"
            );
        }
    }
}

#[test]
fn the_instantaneous_frequency_follows_a_chirp() {
    // A constant result would pass the tone tests. This test passes only if
    // the frequency follows the sweep.
    let length = 8192;
    let (start, end) = (10.0_f64, 60.0_f64);
    let duration = length as f64 / RATE;
    let signal: Vec<f64> = (0..length)
        .map(|index| {
            let time = index as f64 / RATE;
            let sweep = start + (end - start) * time / duration;
            (2.0 * std::f64::consts::PI * (start + (sweep - start) / 2.0) * time).cos()
        })
        .collect();
    let values = instantaneous_frequency(&signal, RATE).unwrap();
    let margin = length / 8;
    let upper = values.len() - margin;
    for (index, value) in values.iter().enumerate().take(upper).skip(margin) {
        let time = index as f64 / RATE;
        let expected = start + (end - start) * time / duration;
        assert!(
            (value - expected).abs() < 1.0,
            "at {time}s measured {value} against {expected}"
        );
    }
}

#[test]
fn even_and_odd_lengths_give_a_flat_envelope() {
    // An even length has a Nyquist bin that must not be doubled. An odd length
    // has none. An error here gives a small ripple in the envelope.
    for length in [1024_usize, 1025, 4096, 4097] {
        let signal = tone(whole_cycles(31.0, length), 1.0, length, 0.2);
        let values = envelope(&signal).unwrap();
        assert_eq!(values.len(), length);
        for value in &values {
            assert!(
                (value - 1.0).abs() < 1e-9,
                "length {length}: envelope {value}"
            );
        }
    }
}

#[test]
fn a_tone_with_a_fractional_cycle_count_has_a_bounded_envelope_ripple() {
    // The transform treats the segment as periodic. A tone with a fractional cycle
    // count jumps at the wrap, which distorts the envelope near the edges.
    let length = 4096;
    let ragged = tone(10.5 * RATE / length as f64 + 0.3, 1.0, length, 0.0);
    let values = envelope(&ragged).unwrap();
    let worst = values
        .iter()
        .map(|value| (value - 1.0).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0_f64, f64::max);
    let inner = interior(&values)
        .iter()
        .map(|value| (value - 1.0).abs())
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0_f64, f64::max);
    // The edge error exceeds the signal's own amplitude: the envelope passes 2.0
    // at the discontinuity.
    assert!(worst > 1.0, "edge error {worst} should exceed 1.0");
    assert!(
        inner < worst / 10.0,
        "interior error {inner} should be below a tenth of the edge error {worst}"
    );
    println!("ANALYTIC_LEAKAGE edge={worst:.3} interior={inner:.5}");
}

#[test]
fn degenerate_inputs_are_rejected() {
    assert!(analytic(&[]).is_err());
    assert!(envelope(&[]).is_err());
    assert!(matches!(
        analytic(&[1.0, f64::NAN]),
        Err(DspError::NonFinite(_))
    ));
    assert!(instantaneous_frequency(&[1.0], RATE).is_err());
    assert!(instantaneous_frequency(&[1.0, 2.0], 0.0).is_err());
}

#[test]
fn a_stated_transform_length_matches_reference() {
    // SciPy 1.17.1 `hilbert(x, N)`: zero-padded to 16, and cut to 7.
    let x = [0.3, -1.2, 2.5, 0.7, -0.4, 1.9, -2.2, 0.05, 1.1, -0.6];
    let padded = [
        0.44829386323021625,
        -1.1512893972882297,
        -1.5386946869464642,
        2.1982253040146817,
        -0.9378321763914126,
        1.4181140931167504,
        1.3055438982993495,
        -1.932342790508669,
        0.7925439780792689,
        0.3009845645677357,
        -0.16176256213427687,
        -0.07512826515840221,
        0.02199433508192744,
        -0.21780926039625614,
        0.06991335078139138,
        -0.540754248347611,
    ];
    let cut = [
        -0.7816711239541829,
        -0.7654506596300796,
        -1.9718262179855026,
        2.4762160483301554,
        -1.343126390847318,
        1.7619055261988104,
        0.6239528178881182,
    ];
    for (length, want) in [(16, &padded[..]), (7, &cut[..])] {
        let (real, imaginary) = dsplib_time_frequency::analytic_with_length(&x, length).unwrap();
        assert_eq!(imaginary.len(), length);
        for (index, value) in real.iter().enumerate() {
            let input = x.get(index).copied().unwrap_or(0.0);
            assert!((value - input).abs() < 1e-14, "{length}: real {index}");
        }
        for (got, want) in imaginary.iter().zip(want) {
            assert!((got - want).abs() < 1e-14, "{length}: {got} vs {want}");
        }
    }
}
