// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! `RealPowerPlan` against `realfft`: the same powers, bit for bit.

use realfft::RealFftPlanner;
use rustfft::num_complex::Complex64 as Complex;

use dsplib_spectrum::{RealPowerPlan, Sampling, Window, tapered_transform};

fn noise(length: usize, seed: u64) -> Vec<f64> {
    let mut state = seed | 1;
    (0..length)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        })
        .collect()
}

/// Every bin's power from `RealPowerPlan` equals `realfft`'s `norm_sqr` bit for
/// bit, and each bin comes exactly once.
fn check(length: usize, segment: usize) {
    let signal = noise(segment, length as u64 * 31 + segment as u64);
    let taper = Window::HannWithoutZeroEnds
        .values(segment, Sampling::Symmetric)
        .expect("Hann taper");
    let forward = RealFftPlanner::<f64>::new().plan_fft_forward(length);
    let mut input = vec![0.0; length];
    let mut spectrum = vec![Complex::new(0.0, 0.0); length / 2 + 1];
    tapered_transform(forward.as_ref(), &signal, &taper, &mut input, &mut spectrum)
        .expect("realfft transform");

    let plan = RealPowerPlan::new(length).expect("plan");
    let mut buffers = plan.buffers();
    let mut seen = vec![None; plan.bins()];
    plan.transform(&signal, &taper, &mut buffers, |bin, power| {
        assert!(seen[bin].is_none(), "length {length}: bin {bin} came twice");
        seen[bin] = Some(power);
    })
    .expect("power transform");
    for (bin, (power, value)) in seen.iter().zip(&spectrum).enumerate() {
        let power = power.unwrap_or_else(|| panic!("length {length}: bin {bin} never came"));
        assert_eq!(
            power.to_bits(),
            value.norm_sqr().to_bits(),
            "length {length}, segment {segment}, bin {bin}: {power} against {}",
            value.norm_sqr()
        );
    }
}

#[test]
fn real_power_matches_the_real_fft_bit_for_bit() {
    // Multiples of four, even lengths between them, and the shortest lengths.
    for (length, segment) in [
        (2, 2),
        (4, 3),
        (6, 6),
        (10, 7),
        (12, 12),
        (1024, 700),
        (1030, 1030),
        (6000, 4321),
    ] {
        check(length, segment);
    }
}

/// A long segment: 300 s at 2048 Hz, zero-padded to 2^20 samples.
#[test]
fn real_power_matches_the_real_fft_on_a_long_padded_segment() {
    check(1 << 20, 614_400);
}

#[test]
fn real_power_rejects_odd_length_and_long_segment() {
    assert!(RealPowerPlan::new(7).is_err());
    assert!(RealPowerPlan::new(0).is_err());
    let plan = RealPowerPlan::new(8).expect("plan");
    let mut buffers = plan.buffers();
    let long = vec![0.0; 9];
    assert!(
        plan.transform(&long, &long, &mut buffers, |_, _| {})
            .is_err()
    );
    let other = RealPowerPlan::new(16).expect("plan");
    assert!(
        plan.transform(&long[..4], &long, &mut other.buffers(), |_, _| {})
            .is_err()
    );
}
