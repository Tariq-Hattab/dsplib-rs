// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The number of channels that one vector instruction of the infinite impulse response (IIR) kernel
//! handles, and the copies between channels and interleaved blocks.
//!
//! A lane is one channel of an interleaved block.

/// The largest number of lanes that the kernel uses.
pub(crate) const MAX_LANES: usize = 8;

/// Returns the largest power of two within three limits, at least one.
///
/// The limits are the `channels` in the bundle, `requested` (`ExecutionOptions::max_lanes`) and the
/// `hardware` instruction set. The width changes the speed and never the samples.
pub(crate) fn resolve_lanes(channels: usize, requested: Option<usize>, hardware: usize) -> usize {
    let ceiling = channels
        .min(requested.unwrap_or(MAX_LANES))
        .min(hardware)
        .min(MAX_LANES);
    let mut width = 1;
    while width * 2 <= ceiling {
        width *= 2;
    }
    width
}

/// Returns how many channels one instruction filters together. The width is 1, 2, 4 or 8. The
/// channel count and `requested` limit the hardware width, with a minimum of one.
pub fn lane_width(channels: usize, requested: Option<usize>) -> usize {
    resolve_lanes(channels, requested, hardware_lanes())
}

#[cfg(target_arch = "x86_64")]
fn hardware_lanes() -> usize {
    if is_x86_feature_detected!("avx512f") {
        MAX_LANES
    } else if is_x86_feature_detected!("avx") {
        4
    } else {
        2
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn hardware_lanes() -> usize {
    // Two lanes fit a 128-bit vector. A wider vector needs run-time detection,
    // which exists here only for x86-64.
    2
}

/// Gathers all lanes at each sample position so the copy visits the block once.
pub(crate) fn interleave(rows: &[impl AsRef<[f64]>], start: usize, block: &mut [f64]) {
    fn gather<const N: usize>(rows: &[impl AsRef<[f64]>], start: usize, block: &mut [f64]) {
        let frames = block.as_chunks_mut::<N>().0;
        let channels: [&[f64]; N] =
            std::array::from_fn(|i| &rows[i].as_ref()[start..start + frames.len()]);
        for (i, frame) in frames.iter_mut().enumerate() {
            for (value, row) in frame.iter_mut().zip(&channels) {
                *value = row[i];
            }
        }
    }
    match rows.len() {
        1 => block.copy_from_slice(&rows[0].as_ref()[start..start + block.len()]),
        2 => gather::<2>(rows, start, block),
        4 => gather::<4>(rows, start, block),
        8 => gather::<8>(rows, start, block),
        _ => unreachable!("each bundle has one, two, four or eight lanes"),
    }
}

/// Scatters each interleaved frame to its position in all rows.
pub(crate) fn deinterleave(rows: &mut [impl AsMut<[f64]>], start: usize, block: &[f64]) {
    fn scatter<const N: usize, T: AsMut<[f64]>>(rows: &mut [T], start: usize, block: &[f64]) {
        let frames = block.as_chunks::<N>().0;
        let rows: &mut [T; N] = rows.try_into().expect("the caller matched the lane count");
        let mut channels = rows
            .each_mut()
            .map(|row| &mut row.as_mut()[start..start + frames.len()]);
        for (i, frame) in frames.iter().enumerate() {
            for (row, value) in channels.iter_mut().zip(frame) {
                row[i] = *value;
            }
        }
    }
    match rows.len() {
        1 => rows[0].as_mut()[start..start + block.len()].copy_from_slice(block),
        2 => scatter::<2, _>(rows, start, block),
        4 => scatter::<4, _>(rows, start, block),
        8 => scatter::<8, _>(rows, start, block),
        _ => unreachable!("each bundle has one, two, four or eight lanes"),
    }
}

/// Fills the buffer `into` with samples from the selected channel of the interleaved `block`.
pub fn extract_lane(block: &[f64], lanes: usize, lane: usize, into: &mut [f64]) {
    if lanes == 1 {
        into.copy_from_slice(&block[..into.len()]);
        return;
    }
    for (slot, position) in into.iter_mut().zip(block.chunks_exact(lanes)) {
        *slot = position[lane];
    }
}

/// Writes `values` to the selected channel of the interleaved `block`.
pub fn insert_lane(block: &mut [f64], lanes: usize, lane: usize, values: &[f64]) {
    if lanes == 1 {
        block[..values.len()].copy_from_slice(values);
        return;
    }
    for (position, value) in block.chunks_exact_mut(lanes).zip(values) {
        position[lane] = *value;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_transfers_preserve_every_bit_and_leave_the_edges_alone() {
        for lanes in [1, 2, 4, 8] {
            let mut block: Vec<_> = (0..lanes * 17).map(|i| i as f64).collect();
            block[0] = -0.0;
            block[1] = f64::from_bits(0x7ff8_0000_0000_0123);
            let mut rows = vec![vec![-1.0; 21]; lanes];
            deinterleave(&mut rows, 2, &block);
            for (lane, row) in rows.iter().enumerate() {
                let mut expected = vec![-1.0; 21];
                extract_lane(&block, lanes, lane, &mut expected[2..19]);
                assert!(
                    row.iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            let mut packed = vec![0.0; block.len()];
            interleave(&rows, 2, &mut packed);
            assert!(
                packed
                    .iter()
                    .zip(block)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }

    #[test]
    fn lane_width_is_a_power_of_two_bounded_by_the_bundle() {
        for channels in 1..=16_usize {
            let width = lane_width(channels, None);
            assert!(width.is_power_of_two());
            assert!(width <= channels.max(1));
            assert!(width <= MAX_LANES);
        }
    }

    #[test]
    fn every_limit_on_lane_width_is_a_ceiling_and_none_of_them_can_raise_it() {
        // The hardware limit is an argument, so one processor can test them all.
        assert_eq!(resolve_lanes(8, None, 8), 8);
        assert_eq!(resolve_lanes(8, Some(2), 8), 2, "the caller caps it");
        assert_eq!(resolve_lanes(8, None, 2), 2, "the hardware caps it");
        assert_eq!(resolve_lanes(2, None, 8), 2, "the bundle caps it");
        // A limit above what is available cannot widen the kernel.
        assert_eq!(resolve_lanes(8, Some(64), 4), 4);
        // The smallest limit holds.
        for channels in 1..=16_usize {
            for requested in [None, Some(1), Some(2), Some(4), Some(8), Some(16)] {
                for hardware in [1_usize, 2, 4, 8] {
                    let width = resolve_lanes(channels, requested, hardware);
                    assert!(width.is_power_of_two(), "not a power of two");
                    assert!(width >= 1, "a width is never zero");
                    assert!(width <= channels);
                    assert!(width <= hardware);
                    if let Some(requested) = requested {
                        assert!(width <= requested);
                    }
                }
            }
        }
    }

    #[test]
    fn one_lane_is_always_reachable_however_the_limits_are_set() {
        // The caller's limit and the hardware limit can each force one lane.
        assert_eq!(resolve_lanes(64, Some(1), 8), 1, "caller");
        assert_eq!(resolve_lanes(64, None, 1), 1, "hardware");
    }
}
