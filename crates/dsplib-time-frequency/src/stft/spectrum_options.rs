// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The settings that the spectrogram, the cross spectra and Welch's method share.

use serde::{Deserialize, Serialize};

use crate::stft::frame::Scaling;
use crate::{Detrend, Result};
use dsplib_core::invalid;

/// How the per-segment estimates are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Average {
    /// Welch's estimator takes the arithmetic mean. It typically has lower variance
    /// than the median for independent segments of Gaussian noise.
    #[default]
    Mean,
    /// The median, bias-corrected. It limits the effect of a minority of
    /// contaminated segments.
    Median,
}

/// Which frequencies a spectrum holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum Sides {
    /// Keep nonnegative frequencies. For power estimates, combine each pair of
    /// positive and negative frequencies. Count zero and Nyquist only once.
    #[default]
    OneSided,
    /// Every transform bin: zero and the positive frequencies first, then the
    /// negative ones.
    TwoSided,
}

/// The settings of `csd`, `coherence` and [`spectrogram`](fn@crate::spectrogram).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CrossSpectrumOptions {
    /// Sampling rate in hertz.
    pub fs: f64,
    /// The window samples. Their count is the segment length.
    pub window: Vec<f64>,
    /// Samples shared by neighboring segments. `None` takes half the window
    /// for `csd` and `coherence`, and an eighth for [`spectrogram`](fn@crate::spectrogram).
    #[serde(default)]
    pub noverlap: Option<usize>,
    /// Transform length. `None` takes the window length.
    #[serde(default)]
    pub nfft: Option<usize>,
    /// What is removed from each segment. [`CrossSpectrumOptions::new`] takes the mean.
    pub detrend: Detrend,
    /// One-sided or two-sided.
    #[serde(default)]
    pub sides: Sides,
    /// Density or per-bin power.
    #[serde(default)]
    pub scaling: Scaling,
    /// Mean or median over segments.
    #[serde(default)]
    pub average: Average,
}

impl CrossSpectrumOptions {
    /// Returns the default settings for a window: the mean removed, a one-sided
    /// density and the mean over segments.
    #[must_use]
    pub fn new(fs: f64, window: Vec<f64>) -> Self {
        Self {
            fs,
            window,
            noverlap: None,
            nfft: None,
            detrend: Detrend::Constant,
            sides: Sides::OneSided,
            scaling: Scaling::Density,
            average: Average::Mean,
        }
    }

    #[doc(hidden)]
    pub fn geometry(&self, default_overlap: usize) -> Result<(usize, usize, usize)> {
        let nperseg = self.window.len();
        if nperseg < 1 {
            return Err(invalid("the window needs at least one sample"));
        }
        let nfft = self.nfft.unwrap_or(nperseg);
        if nfft < nperseg {
            return Err(invalid(format!(
                "the transform length {nfft} is shorter than the window of {nperseg} samples"
            )));
        }
        let noverlap = self.noverlap.unwrap_or(default_overlap);
        if noverlap >= nperseg {
            return Err(invalid(format!(
                "the overlap of {noverlap} samples must be shorter than the window of {nperseg}"
            )));
        }
        Ok((nperseg, noverlap, nfft))
    }
}
