// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Samples stored frame by frame.

use super::PlanarBuf;
use super::planar::frames;
use crate::Result;

/// A borrowed interleaved block: frame `i` is `samples[i * channels..(i + 1) * channels]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interleaved<'a> {
    samples: &'a [f64],
    channels: usize,
    frames: usize,
}

impl<'a> Interleaved<'a> {
    /// Views `samples` as frames of `channels` values.
    ///
    /// # Errors
    ///
    /// Returns an error when `channels` is zero, or `samples` is empty or does
    /// not split into whole frames.
    pub fn new(samples: &'a [f64], channels: usize) -> Result<Self> {
        Ok(Self {
            samples,
            channels,
            frames: frames(samples.len(), channels)?,
        })
    }

    /// The number of channels.
    #[must_use]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The number of samples in each channel.
    #[must_use]
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// The whole block, frame after frame.
    #[must_use]
    pub fn samples(&self) -> &'a [f64] {
        self.samples
    }

    /// Copies the block into planar order.
    #[must_use]
    pub fn to_planar(&self) -> PlanarBuf {
        PlanarBuf::from(*self)
    }
}
