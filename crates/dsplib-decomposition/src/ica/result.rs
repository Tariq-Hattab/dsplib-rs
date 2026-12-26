// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A fitted independent component analysis (ICA), its sources and the removal
//! of components.

use crate::{Planar, PlanarBuf, Result};
use dsplib_core::execution::workers::{copy_block, each_frame_chunk, each_row, job_frames};
use dsplib_core::invalid;

/// A fit and the PCA whitening it ran on.
#[derive(Clone, Debug, PartialEq)]
pub struct IcaDecomposition {
    /// The fitted decomposition.
    pub fit: IcaFit,
    /// Picard's whitening `K`, `components × channels` row-major in
    /// principal-component order. `None` without whitening and for the other
    /// methods.
    pub whitening: Option<Vec<f64>>,
}

/// A fitted decomposition: `sources = unmixing (channels - mean)`.
#[derive(Clone, Debug, PartialEq)]
pub struct IcaFit {
    /// The number of input channels.
    pub channels: usize,
    /// The number of components.
    pub components: usize,
    /// `components × channels`, row-major.
    pub unmixing: Vec<f64>,
    /// `channels × components`, row-major: column `j` is component `j`'s map.
    pub mixing: Vec<f64>,
    /// The mean of each channel over the fitted data, subtracted before
    /// unmixing.
    pub mean: Vec<f64>,
    /// The passes or iterations run.
    pub iterations: usize,
    /// Whether the stopping rule was met before the iteration limit.
    pub converged: bool,
    /// One sign per component from extended Infomax or extended Picard: +1 for
    /// super-Gaussian and -1 for sub-Gaussian. `None` for the other fits.
    pub signs: Option<Vec<f64>>,
}

impl IcaFit {
    /// Returns the component activations of `block`, one row per component.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the channel count of `block`
    /// differs from [`Self::channels`], or the lengths of `unmixing`, `mixing`
    /// or `mean` do not match the channel and component counts.
    pub fn sources(&self, block: Planar<'_>) -> Result<PlanarBuf> {
        if block.channels() != self.channels {
            return Err(invalid("the channel count differs from the fit's"));
        }
        let matrix = self.components.checked_mul(self.channels);
        if matrix != Some(self.unmixing.len())
            || matrix != Some(self.mixing.len())
            || self.mean.len() != self.channels
        {
            return Err(invalid(
                "the fit's unmixing, mixing and mean do not match its channel and component counts",
            ));
        }
        self.selected_sources(block, &(0..self.components).collect::<Vec<_>>())
    }

    /// Computes the components numbered in `selected`, one row each. Each job covers a
    /// stretch of time and adds up the channels in order. Any split of a recording
    /// gives the same bits.
    fn selected_sources(&self, block: Planar<'_>, selected: &[usize]) -> Result<PlanarBuf> {
        let mut sources = PlanarBuf::zeros(selected.len(), block.frames())?;
        each_frame_chunk(
            &mut sources,
            job_frames(self.channels),
            |first, parts| -> Result<()> {
                for (out, &k) in parts.iter_mut().zip(selected) {
                    let row = &self.unmixing[k * self.channels..(k + 1) * self.channels];
                    for ((weight, channel), mean) in row.iter().zip(block.rows()).zip(&self.mean) {
                        let values = &channel[first..first + out.len()];
                        for (slot, value) in out.iter_mut().zip(values) {
                            *slot += weight * (value - mean);
                        }
                    }
                }
                Ok(())
            },
        )?;
        Ok(sources)
    }

    /// Returns the channels without the contribution of the `removed` components.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when an index in `removed` is at or
    /// above [`Self::components`], or for any reason [`Self::sources`]
    /// returns an error.
    pub fn remove(&self, block: Planar<'_>, removed: &[usize]) -> Result<PlanarBuf> {
        if removed.iter().any(|&k| k >= self.components) {
            return Err(invalid("a removed component index is out of range"));
        }
        if block.channels() != self.channels {
            self.sources(block)?;
        }
        if removed.is_empty() {
            return copy_block(block, Vec::new());
        }
        let sources = self.selected_sources(block, removed)?;
        let mut out = copy_block(block, Vec::new())?;
        each_row(&mut out, |c, row| -> Result<()> {
            for (position, &k) in removed.iter().enumerate() {
                let weight = self.mixing[c * self.components + k];
                for (slot, s) in row.iter_mut().zip(sources.channel(position)) {
                    *slot -= weight * s;
                }
            }
            Ok(())
        })?;
        Ok(out)
    }
}
