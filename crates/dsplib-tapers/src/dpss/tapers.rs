// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A set of tapers of one length, with their concentrations.

use crate::Sampling;

/// Checks the complete taper array before allocating any of its rows.
pub(super) fn checked_samples(length: usize, count: usize) -> crate::Result<usize> {
    let samples = length
        .checked_mul(count)
        .ok_or_else(|| dsplib_core::invalid("the taper sample count overflows"))?;
    dsplib_core::execution::bytes(samples, size_of::<f64>())?;
    Ok(samples)
}

/// A set of discrete prolate spheroidal (Slepian) sequences.
///
/// Build a set with [`dpss`](crate::dpss()) or [`dpss_sampled`](crate::dpss_sampled) and use it
/// for any number of signals. Pass the set to `multitaper_with` for spectral estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct Dpss {
    pub(super) length: usize,
    pub(super) time_bandwidth: f64,
    pub(super) half_bandwidth: f64,
    pub(super) sampling: Sampling,
    pub(super) concentrations: Vec<f64>,
    /// `count * length` values, one taper after another.
    pub(super) values: Vec<f64>,
}

impl Dpss {
    /// Returns the number of tapers in the set.
    #[must_use]
    pub fn count(&self) -> usize {
        self.concentrations.len()
    }

    /// Returns the number of samples in each taper.
    #[must_use]
    pub fn length(&self) -> usize {
        self.length
    }

    /// Returns the time-bandwidth product of the set.
    #[must_use]
    pub fn time_bandwidth(&self) -> f64 {
        self.time_bandwidth
    }

    /// Returns the half-bandwidth in cycles per sample: `time_bandwidth / length`,
    /// or `time_bandwidth / (length + 1)` for a periodic set.
    #[must_use]
    pub fn half_bandwidth(&self) -> f64 {
        self.half_bandwidth
    }

    /// Returns whether the tapers are symmetric or periodic.
    #[must_use]
    pub fn sampling(&self) -> Sampling {
        self.sampling
    }

    /// Returns the fraction of each taper's energy inside the band, in descending order.
    /// `MultitaperOptions::low_bias` selects tapers by this fraction.
    #[must_use]
    pub fn concentrations(&self) -> &[f64] {
        &self.concentrations
    }

    /// Returns one taper, or `None` past the end of the set.
    ///
    /// A symmetric taper has unit energy. A periodic one is the unit-energy
    /// taper of `length + 1` samples without its last sample.
    #[must_use]
    pub fn taper(&self, order: usize) -> Option<&[f64]> {
        if order >= self.count() {
            return None;
        }
        Some(&self.values[order * self.length..(order + 1) * self.length])
    }

    /// Returns every taper in order.
    pub fn tapers(&self) -> impl ExactSizeIterator<Item = &[f64]> {
        self.values.chunks_exact(self.length)
    }
}
