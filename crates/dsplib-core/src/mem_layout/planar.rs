// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Samples stored channel by channel.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use super::Interleaved;
use crate::execution::workers::{StageLimited, in_worker_pool, job_bytes};
use crate::{DspError, Result, invalid};

fn interleave(samples: &[f64], channels: usize, frames: usize) -> Vec<f64> {
    let mut out = vec![0.0; samples.len()];
    for (channel, row) in samples.chunks_exact(frames).enumerate() {
        for (frame, &value) in row.iter().enumerate() {
            out[frame * channels + channel] = value;
        }
    }
    out
}

/// A borrowed planar block: channel `i` is
/// `samples[i * frames..(i + 1) * frames]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Planar<'a> {
    samples: &'a [f64],
    channels: usize,
    frames: usize,
}

impl<'a> Planar<'a> {
    /// Views `samples` as `channels` rows of equal length.
    ///
    /// # Errors
    ///
    /// Returns an error when `channels` is zero, or `samples` is empty or does
    /// not split into `channels` equal rows.
    pub fn new(samples: &'a [f64], channels: usize) -> Result<Self> {
        let frames = frames(samples.len(), channels)?;
        Ok(Self {
            samples,
            channels,
            frames,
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

    /// The whole block, channel after channel.
    #[must_use]
    pub fn samples(&self) -> &'a [f64] {
        self.samples
    }

    /// The samples of one channel.
    ///
    /// # Panics
    ///
    /// Panics when `index` is not below [`channels`](Self::channels).
    #[must_use]
    pub fn channel(&self, index: usize) -> &'a [f64] {
        assert!(index < self.channels, "channel {index} is out of range");
        &self.samples[index * self.frames..(index + 1) * self.frames]
    }

    /// The channels in order.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &'a [f64]> + 'a {
        self.samples.chunks_exact(self.frames)
    }

    /// Copies the block into interleaved frames: the first sample of every
    /// channel, then the second sample of every channel, and so on.
    #[must_use]
    pub fn to_interleaved(&self) -> Vec<f64> {
        interleave(self.samples, self.channels, self.frames)
    }

    /// Copies the block into a buffer that holds its own samples.
    #[must_use]
    pub fn to_buf(&self) -> PlanarBuf {
        let piece = (job_bytes() / size_of::<f64>()).max(1);
        let mut samples = vec![0.0; self.samples.len()];
        let copied = in_worker_pool(|| {
            samples
                .par_chunks_mut(piece)
                .zip(self.samples.par_chunks(piece))
                .limited_for_each(|(target, source)| target.copy_from_slice(source));
        });
        if copied.is_err() {
            samples.copy_from_slice(self.samples);
        }
        PlanarBuf {
            samples,
            channels: self.channels,
            frames: self.frames,
        }
    }
}

/// A planar block that holds its own samples. [`Planar`] borrows them.
///
/// It serializes as `{"samples": [...], "channels": n}`. Deserialization checks the shape as
/// [`new`](Self::new) does.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Stored", into = "Stored")]
pub struct PlanarBuf {
    samples: Vec<f64>,
    channels: usize,
    frames: usize,
}

#[derive(Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
struct Stored {
    samples: Vec<f64>,
    channels: usize,
}

/// The schema of the serialized form.
#[cfg(feature = "schemars")]
impl schemars::JsonSchema for PlanarBuf {
    fn schema_name() -> String {
        "PlanarBuf".to_owned()
    }

    fn json_schema(generator: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
        Stored::json_schema(generator)
    }
}

impl TryFrom<Stored> for PlanarBuf {
    type Error = DspError;

    fn try_from(stored: Stored) -> Result<Self> {
        Self::new(stored.samples, stored.channels)
    }
}

impl From<PlanarBuf> for Stored {
    fn from(block: PlanarBuf) -> Self {
        Self {
            samples: block.samples,
            channels: block.channels,
        }
    }
}

impl From<Interleaved<'_>> for PlanarBuf {
    fn from(block: Interleaved<'_>) -> Self {
        let (channels, frames) = (block.channels(), block.frames());
        let mut samples = vec![0.0; block.samples().len()];
        for (frame, values) in block.samples().chunks_exact(channels).enumerate() {
            for (channel, &value) in values.iter().enumerate() {
                samples[channel * frames + frame] = value;
            }
        }
        Self {
            samples,
            channels,
            frames,
        }
    }
}

impl PlanarBuf {
    /// Takes `samples` as `channels` rows of equal length.
    ///
    /// # Errors
    ///
    /// Returns an error when `channels` is zero, or `samples` is empty or does
    /// not split into `channels` equal rows.
    pub fn new(samples: Vec<f64>, channels: usize) -> Result<Self> {
        let frames = frames(samples.len(), channels)?;
        Ok(Self {
            samples,
            channels,
            frames,
        })
    }

    /// Creates `channels` rows of `frames` zeros.
    ///
    /// # Errors
    ///
    /// Returns an error when either dimension is zero, the sample count overflows,
    /// or the buffer would exceed `isize::MAX` bytes.
    pub fn zeros(channels: usize, frames: usize) -> Result<Self> {
        let len = channels
            .checked_mul(frames)
            .ok_or_else(|| invalid("the planar block size overflows"))?;
        crate::execution::bytes(len, size_of::<f64>())?;
        Self::new(vec![0.0; len], channels)
    }

    /// Copies rows of equal length into one block.
    ///
    /// # Errors
    ///
    /// Returns an error when there are no rows, or the rows are empty or of
    /// different lengths.
    pub fn from_rows<R: AsRef<[f64]>>(rows: impl IntoIterator<Item = R>) -> Result<Self> {
        let mut samples = Vec::new();
        let mut channels = 0;
        let mut frames = None;
        for row in rows {
            let row = row.as_ref();
            if *frames.get_or_insert(row.len()) != row.len() {
                return Err(invalid("channel rows differ in length"));
            }
            samples.extend_from_slice(row);
            channels += 1;
        }
        Self::new(samples, channels)
    }

    /// Borrows the block.
    #[must_use]
    pub fn view(&self) -> Planar<'_> {
        Planar {
            samples: &self.samples,
            channels: self.channels,
            frames: self.frames,
        }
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

    /// The whole block, channel after channel.
    #[must_use]
    pub fn samples(&self) -> &[f64] {
        &self.samples
    }

    /// The whole block, mutable.
    #[must_use]
    pub fn samples_mut(&mut self) -> &mut [f64] {
        &mut self.samples
    }

    /// The samples of one channel.
    ///
    /// # Panics
    ///
    /// Panics when `index` is not below [`channels`](Self::channels).
    #[must_use]
    pub fn channel(&self, index: usize) -> &[f64] {
        assert!(index < self.channels, "channel {index} is out of range");
        &self.samples[index * self.frames..(index + 1) * self.frames]
    }

    /// The samples of one channel, mutable.
    ///
    /// # Panics
    ///
    /// Panics when `index` is not below [`channels`](Self::channels).
    #[must_use]
    pub fn channel_mut(&mut self, index: usize) -> &mut [f64] {
        assert!(index < self.channels, "channel {index} is out of range");
        &mut self.samples[index * self.frames..(index + 1) * self.frames]
    }

    /// The channels in order.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[f64]> {
        self.samples.chunks_exact(self.frames)
    }

    /// The channels in order, mutable.
    pub fn rows_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [f64]> {
        self.samples.chunks_exact_mut(self.frames)
    }

    /// Copies the block into interleaved frames.
    #[must_use]
    pub fn to_interleaved(&self) -> Vec<f64> {
        interleave(&self.samples, self.channels, self.frames)
    }

    /// Returns the samples, channel after channel, without a copy.
    #[must_use]
    pub fn into_samples(self) -> Vec<f64> {
        self.samples
    }
}

/// Returns the samples per channel.
pub(super) fn frames(len: usize, channels: usize) -> Result<usize> {
    if channels == 0 || len == 0 || !len.is_multiple_of(channels) {
        return Err(invalid(
            "a sample block needs one or more channels of equal, nonzero length",
        ));
    }
    Ok(len / channels)
}
