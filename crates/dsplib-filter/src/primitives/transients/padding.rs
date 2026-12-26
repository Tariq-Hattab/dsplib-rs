// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Extends a segment past its ends.

use serde::{Deserialize, Serialize};

use dsplib_stats::descriptive::median;

/// Writes `signal` to `out` with `pad` extra samples at each end. Reflect at most `signal.len() -
/// 1` samples through each endpoint and fill the remaining space with zeros.
///
/// # Panics
///
/// Panics when `signal` is empty.
pub fn reflect_limited_into(signal: &[f64], pad: usize, out: &mut Vec<f64>) {
    let length = signal.len();
    out.clear();
    out.extend(std::iter::repeat_n(0.0, (pad + 1).saturating_sub(length)));
    let left = pad.min(length - 1);
    out.extend((1..=left).rev().map(|i| 2.0 * signal[0] - signal[i]));
    out.extend_from_slice(signal);
    let right = pad.min(length - 1);
    out.extend((1..=right).map(|i| 2.0 * signal[length - 1] - signal[length - 1 - i]));
    out.extend(std::iter::repeat_n(0.0, (pad + 1).saturating_sub(length)));
}

/// How [`pad_into`] extends a signal past its ends.
///
/// The modes match NumPy's `pad` and MNE's `reflect_limited`. The default `reflect` of
/// NumPy is `ReflectEven` here. `Reflect` is its odd type.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PadMode {
    /// Point reflection about each end sample, `2 * x[0] - x[k]`, for at most
    /// `frames - 1` samples, then zeros.
    #[default]
    ReflectLimited,
    /// Point reflection repeated as far as the pad reaches.
    Reflect,
    /// The signal mirrored about each end sample without repeating it.
    ReflectEven,
    /// The signal mirrored about each end, repeating the end sample.
    Symmetric,
    /// The other end of the signal, repeated.
    Wrap,
    /// The end sample repeated.
    Edge,
    /// Zeros, the default of NumPy's `constant`.
    Zeros,
    /// A straight line from zero at the far end of the pad to the end sample.
    LinearRamp,
    /// The mean of the whole signal.
    Mean,
    /// The median of the whole signal.
    Median,
    /// The minimum of the whole signal.
    Minimum,
    /// The maximum of the whole signal.
    Maximum,
}

/// Writes `signal` with `left` and `right` samples of `mode` padding into `out`. A pad
/// can be longer than the signal.
///
/// # Panics
///
/// Panics when `signal` is empty.
pub fn pad_into(signal: &[f64], left: usize, right: usize, mode: PadMode, out: &mut Vec<f64>) {
    let length = signal.len();
    assert!(length > 0, "padding needs at least one sample");
    out.clear();
    out.resize(left + length + right, 0.0);
    out[left..left + length].copy_from_slice(signal);
    let (first, last) = (signal[0], signal[length - 1]);
    let fill = |out: &mut Vec<f64>, low: f64, high: f64| {
        out[..left].fill(low);
        out[left + length..].fill(high);
    };
    match mode {
        PadMode::Zeros => {}
        PadMode::ReflectLimited => {
            let reach = left.min(length - 1);
            for (slot, value) in out[left - reach..left]
                .iter_mut()
                .rev()
                .zip(&signal[1..=reach])
            {
                *slot = 2.0 * first - value;
            }
            let reach = right.min(length - 1);
            for (slot, value) in out[left + length..left + length + reach]
                .iter_mut()
                .zip(signal[..length - 1].iter().rev())
            {
                *slot = 2.0 * last - value;
            }
        }
        PadMode::Edge => fill(out, first, last),
        PadMode::Reflect | PadMode::ReflectEven | PadMode::Symmetric if length == 1 => {
            // A single sample has nothing to mirror, so it is repeated.
            fill(out, first, last);
        }
        PadMode::Reflect => reflect_both(out, (left, right), true, false),
        PadMode::ReflectEven => reflect_both(out, (left, right), false, false),
        PadMode::Symmetric => reflect_both(out, (left, right), false, true),
        PadMode::Wrap => wrap_both(out, (left, right), length),
        PadMode::LinearRamp => {
            for (k, slot) in out[..left].iter_mut().enumerate() {
                *slot = linear_ramp(first, left, k);
            }
            for (k, slot) in out[left + length..].iter_mut().rev().enumerate() {
                *slot = linear_ramp(last, right, k);
            }
        }
        PadMode::Mean => {
            let mean = signal.iter().sum::<f64>() / length as f64;
            fill(out, mean, mean);
        }
        PadMode::Median => {
            let middle = median(&mut signal.to_vec());
            fill(out, middle, middle);
        }
        PadMode::Minimum => {
            let least = signal.iter().copied().fold(f64::INFINITY, f64::min);
            fill(out, least, least);
        }
        PadMode::Maximum => {
            let most = signal.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            fill(out, most, most);
        }
    }
}

/// Returns value `k` of a ramp pad of `width` samples, counted from its far end. The
/// ramp starts at zero and would reach `edge` one sample after the pad.
#[doc(hidden)]
pub fn linear_ramp(edge: f64, width: usize, k: usize) -> f64 {
    let step = edge / width as f64;
    if step == 0.0 {
        k as f64 / width as f64 * edge
    } else {
        k as f64 * step
    }
}

/// Reflects until both pads are full. Each pass reflects at most the samples already in
/// place.
fn reflect_both(
    out: &mut [f64],
    (mut left, mut right): (usize, usize),
    odd: bool,
    include_edge: bool,
) {
    while left > 0 || right > 0 {
        let total = out.len();
        let mut old_length = total - left - right;
        let edge_offset = usize::from(include_edge);
        if !include_edge {
            old_length -= 1;
        }
        if left > 0 {
            let chunk = old_length.min(left);
            let source = left - edge_offset + chunk;
            let edge = out[left];
            for i in 0..chunk {
                let value = out[source - i];
                out[left - chunk + i] = if odd { 2.0 * edge - value } else { value };
            }
            left -= chunk;
        }
        if right > 0 {
            let chunk = old_length.min(right);
            let source = total - right + edge_offset - 2;
            let edge = out[total - right - 1];
            for i in 0..chunk {
                let value = out[source - i];
                out[total - right + i] = if odd { 2.0 * edge - value } else { value };
            }
            right -= chunk;
        }
    }
}

/// Wraps until both pads are full. Each pass copies whole periods of the samples already
/// in place.
fn wrap_both(out: &mut [f64], (mut left, mut right): (usize, usize), original: usize) {
    while left > 0 || right > 0 {
        let total = out.len();
        let period = (total - left - right) / original * original;
        let (mut next_left, mut next_right) = (0, 0);
        if left > 0 {
            let chunk = period.min(left);
            let start = left + period - chunk;
            let destination = if left > period {
                next_left = left - period;
                left - period
            } else {
                0
            };
            out.copy_within(start..start + chunk, destination);
        }
        if right > 0 {
            let chunk = period.min(right);
            let start = total - right - period;
            if right > period {
                next_right = right - period;
            }
            out.copy_within(start..start + chunk, total - right);
        }
        (left, right) = (next_left, next_right);
    }
}
