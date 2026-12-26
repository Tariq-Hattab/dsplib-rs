// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The extension modes of the transforms, which continue a signal past its ends.

use serde::{Deserialize, Serialize};

/// How the transform extends a signal past its ends.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DwtMode {
    /// Zeros.
    Zero,
    /// The end value repeated.
    Constant,
    /// Mirrored, repeating the end value. The default.
    #[default]
    Symmetric,
    /// Repeated periodically.
    Periodic,
    /// Extend each end along the line through its two nearest samples.
    /// For a single sample, repeat that value.
    Smooth,
    /// Repeat the last sample if the length is odd, then extend periodically.
    /// Each band has half the resulting length.
    Periodization,
    /// Mirrored without repeating the end value. Needs two or more samples.
    Reflect,
    /// Mirrored, repeating the end value, with the sign flipped.
    Antisymmetric,
    /// Reflected through the end value. Needs two or more samples.
    Antireflect,
}

impl DwtMode {
    /// Sample `index` of `signal` extended by this mode. The transform handles
    /// [`DwtMode::Periodization`] itself.
    pub(super) fn extended(self, signal: &[f64], index: isize) -> f64 {
        let length = signal.len() as isize;
        if (0..length).contains(&index) {
            return signal[index as usize];
        }
        let first = signal[0];
        let last = signal[signal.len() - 1];
        match self {
            Self::Zero => 0.0,
            Self::Constant if index < 0 => first,
            Self::Constant => last,
            Self::Periodic | Self::Periodization => signal[index.rem_euclid(length) as usize],
            Self::Smooth if length == 1 => first,
            Self::Smooth if index < 0 => first + (-index) as f64 * (first - signal[1]),
            Self::Smooth => last + (index - length + 1) as f64 * (last - signal[signal.len() - 2]),
            Self::Symmetric | Self::Antisymmetric => {
                let (mut at, mut flips) = (index, 0_u32);
                while !(0..length).contains(&at) {
                    at = if at < 0 { -1 - at } else { 2 * length - 1 - at };
                    flips += 1;
                }
                let value = signal[at as usize];
                if self == Self::Antisymmetric && flips % 2 == 1 {
                    -value
                } else {
                    value
                }
            }
            Self::Reflect | Self::Antireflect => {
                let period = 2 * length - 2;
                let (turns, at) = (index.div_euclid(period), index.rem_euclid(period));
                let inside = at < length;
                let value = if inside {
                    signal[at as usize]
                } else {
                    signal[(period - at) as usize]
                };
                match (self, inside) {
                    (Self::Reflect, _) => value,
                    (_, true) => value + turns as f64 * 2.0 * (last - first),
                    (_, false) => 2.0 * last - value + turns as f64 * 2.0 * (last - first),
                }
            }
        }
    }
}
