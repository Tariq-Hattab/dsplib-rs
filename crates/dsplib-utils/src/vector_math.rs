// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Elementwise functions on four lanes at a time, through `wide`.

use wide::f64x4;

/// Applies `f` to groups of four values and writes the results back to `values`.
///
/// `f` must treat each lane on its own. A value then gets the same bits at
/// any position and in any split of the slice.
pub fn map_in_place(values: &mut [f64], f: impl Fn(f64x4) -> f64x4) {
    let (chunks, rest) = values.as_chunks_mut::<4>();
    for chunk in chunks {
        *chunk = f(f64x4::from(*chunk)).to_array();
    }
    let mut lanes = [0.0; 4];
    lanes[..rest.len()].copy_from_slice(rest);
    let lanes = f(f64x4::from(lanes)).to_array();
    rest.copy_from_slice(&lanes[..rest.len()]);
}

/// Replaces each value of `values` by its hyperbolic tangent. The relative difference from
/// `f64::tanh` is at most `4 * f64::EPSILON`.
pub fn tanh_in_place(values: &mut [f64]) {
    map_in_place(values, f64x4::tanh);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tanh_is_within_rounding_of_std_and_independent_of_position() {
        let input: Vec<f64> = (0..1_003)
            .map(|index| (index as f64 - 501.0) * 0.037)
            .chain([0.0, -0.0, 1e-300, 40.0, -40.0])
            .collect();
        let mut whole = input.clone();
        tanh_in_place(&mut whole);
        for (value, expected) in whole.iter().zip(&input) {
            let expected = expected.tanh();
            assert!(
                (value - expected).abs() <= 4.0 * f64::EPSILON * expected.abs(),
                "{value} against {expected}"
            );
        }
        // One value at a time gives the same bits as the whole slice.
        for (index, value) in input.iter().enumerate() {
            let mut single = [*value];
            tanh_in_place(&mut single);
            assert_eq!(single[0].to_bits(), whole[index].to_bits(), "at {index}");
        }
    }
}
