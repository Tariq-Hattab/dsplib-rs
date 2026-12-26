// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The stationary wavelet transform (SWT) and the multiresolution analysis (MRA)
//! of a signal.

use serde::{Deserialize, Serialize};

use super::{DwtMode, DwtWavelet, WaveletCoefficients, synthesize_periodized, wavedec, waverec};
use crate::Result;
use dsplib_core::invalid;

/// The deepest level of [`swt`]: how many times `samples` halves evenly.
#[must_use]
pub fn swt_max_level(samples: usize) -> usize {
    if samples == 0 {
        0
    } else {
        samples.trailing_zeros() as usize
    }
}

/// One level of a stationary transform. Both bands are as long as the signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SwtLevel {
    /// The approximation band. With `trim_approx`, only the deepest level holds one.
    pub approximation: Option<Vec<f64>>,
    /// The detail band.
    pub detail: Vec<f64>,
}

/// The settings of [`swt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SwtOptions {
    /// How many levels to compute. `None` takes [`swt_max_level`].
    #[serde(default)]
    pub level: Option<usize>,
    /// The level the decomposition starts from. The default is 0.
    #[serde(default)]
    pub start_level: usize,
    /// Keep only the deepest approximation. The default is false.
    #[serde(default)]
    pub trim_approx: bool,
    /// Scale the filters by `1 / sqrt(2)` to preserve energy across detail bands
    /// and the deepest approximation.
    /// Orthogonal wavelets only. The default is false.
    #[serde(default)]
    pub norm: bool,
}

fn orthogonal(wavelet: DwtWavelet) -> bool {
    !matches!(
        wavelet,
        DwtWavelet::Biorthogonal(..) | DwtWavelet::ReverseBiorthogonal(..)
    )
}

/// Computes the stationary transform of `signal`, with the levels from the
/// deepest to the first.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the signal length is odd or zero,
/// when the level is zero or exceeds [`swt_max_level`] less `start_level`, when
/// `norm` meets a wavelet that is not orthogonal, or when the wavelet order is
/// outside its family's range.
pub fn swt(signal: &[f64], wavelet: DwtWavelet, options: &SwtOptions) -> Result<Vec<SwtLevel>> {
    let n = signal.len();
    if n == 0 || !n.is_multiple_of(2) {
        return Err(invalid("the signal length must be even and positive"));
    }
    if options.norm && !orthogonal(wavelet) {
        return Err(invalid("the `norm` option needs an orthogonal wavelet"));
    }
    let available = swt_max_level(n).saturating_sub(options.start_level);
    let level = options.level.unwrap_or(swt_max_level(n));
    if level < 1 {
        return Err(invalid("the level must be at least one"));
    }
    if level > available {
        return Err(invalid(format!(
            "the level exceeds {available}, the most that this length and start level allow"
        )));
    }
    let [mut low, mut high, _, _] = wavelet.filter_bank()?;
    if options.norm {
        let scale = 1.0 / 2.0_f64.sqrt();
        low.iter_mut().for_each(|value| *value *= scale);
        high.iter_mut().for_each(|value| *value *= scale);
    }
    let taps = low.len();
    let mut approximation = signal.to_vec();
    let mut levels = Vec::with_capacity(level);
    for depth in options.start_level + 1..=options.start_level + level {
        let stride = 1_usize << (depth - 1);
        // The filter with `stride - 1` zeros between taps, applied periodically.
        let center = taps * stride / 2;
        let mut next = vec![0.0; n];
        let mut detail = vec![0.0; n];
        for index in 0..n {
            let (mut a, mut d) = (0.0, 0.0);
            for (tap, (l, h)) in low.iter().zip(&high).enumerate() {
                let reach = (tap * stride) % n;
                let value = approximation[(index + center % n + n - reach) % n];
                a += l * value;
                d += h * value;
            }
            next[index] = a;
            detail[index] = d;
        }
        approximation = next;
        levels.push(SwtLevel {
            approximation: Some(approximation.clone()),
            detail,
        });
    }
    levels.reverse();
    if options.trim_approx {
        for level in levels.iter_mut().skip(1) {
            level.approximation = None;
        }
    }
    Ok(levels)
}

/// Rebuilds the signal from its levels, ordered from the deepest to the first.
///
/// Only the deepest level's approximation is read. `norm` must equal the
/// forward transform's.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when there is no level, when the
/// deepest level has no approximation, when the bands differ in length or
/// their length is not a multiple of `2^levels`, or when the wavelet order is
/// outside its family's range.
pub fn iswt(levels: &[SwtLevel], wavelet: DwtWavelet, norm: bool) -> Result<Vec<f64>> {
    let mut output = levels
        .first()
        .and_then(|level| level.approximation.clone())
        .ok_or_else(|| invalid("the deepest level needs an approximation band"))?;
    let n = output.len();
    let count = levels.len();
    if levels.iter().any(|level| level.detail.len() != n) || swt_max_level(n) < count {
        return Err(invalid(
            "the bands must share a length that halves evenly once per level",
        ));
    }
    let [_, _, mut low, mut high] = wavelet.filter_bank()?;
    if norm {
        let scale = 2.0_f64.sqrt();
        low.iter_mut().for_each(|value| *value *= scale);
        high.iter_mut().for_each(|value| *value *= scale);
    }
    for (position, level) in levels.iter().enumerate() {
        let step = 1_usize << (count - position - 1);
        for first in 0..step {
            let indices: Vec<usize> = (first..n).step_by(step).collect();
            let pick = |source: &[f64], parity: usize| -> Vec<f64> {
                indices
                    .iter()
                    .skip(parity)
                    .step_by(2)
                    .map(|index| source[*index])
                    .collect()
            };
            let x1 =
                synthesize_periodized(&pick(&output, 0), &pick(&level.detail, 0), &low, &high)?;
            let x2 =
                synthesize_periodized(&pick(&output, 1), &pick(&level.detail, 1), &low, &high)?;
            let length = x2.len();
            for (slot, index) in indices.iter().enumerate() {
                output[*index] = (x1[slot] + x2[(slot + length - 1) % length]) / 2.0;
            }
        }
    }
    Ok(output)
}

/// Which transform [`mra`] projects with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MraTransform {
    /// The stationary transform with [`SwtOptions::norm`]. The default.
    #[default]
    Swt,
    /// The decimated transform in its [`DwtMode`].
    Dwt(DwtMode),
}

/// Splits the signal into additive components, the smooth one first and then the
/// details from the coarsest to the finest.
///
/// # Errors
///
/// The errors of [`swt`] and [`iswt`], or of [`wavedec`] and [`waverec`].
pub fn mra(
    signal: &[f64],
    wavelet: DwtWavelet,
    level: Option<usize>,
    transform: MraTransform,
) -> Result<Vec<Vec<f64>>> {
    match transform {
        MraTransform::Swt => {
            let options = SwtOptions {
                level,
                start_level: 0,
                trim_approx: true,
                norm: true,
            };
            let levels = swt(signal, wavelet, &options)?;
            let zero = vec![0.0; signal.len()];
            let blank: Vec<SwtLevel> = levels
                .iter()
                .enumerate()
                .map(|(index, _)| SwtLevel {
                    approximation: (index == 0).then(|| zero.clone()),
                    detail: zero.clone(),
                })
                .collect();
            let mut parts = Vec::with_capacity(levels.len() + 1);
            let mut only = blank.clone();
            only[0].approximation.clone_from(&levels[0].approximation);
            parts.push(iswt(&only, wavelet, true)?);
            for (index, level) in levels.iter().enumerate() {
                let mut only = blank.clone();
                only[index].detail.clone_from(&level.detail);
                parts.push(iswt(&only, wavelet, true)?);
            }
            Ok(parts)
        }
        MraTransform::Dwt(mode) => {
            let coefficients = wavedec(signal, wavelet, level, mode)?;
            let blank = WaveletCoefficients {
                approximation: vec![0.0; coefficients.approximation.len()],
                details: coefficients
                    .details
                    .iter()
                    .map(|detail| vec![0.0; detail.len()])
                    .collect(),
            };
            let finish = |only: &WaveletCoefficients| -> Result<Vec<f64>> {
                let mut part = waverec(only, wavelet, mode)?;
                part.truncate(signal.len());
                Ok(part)
            };
            let mut parts = Vec::with_capacity(coefficients.details.len() + 1);
            let mut only = blank.clone();
            only.approximation.clone_from(&coefficients.approximation);
            parts.push(finish(&only)?);
            for (index, detail) in coefficients.details.iter().enumerate() {
                let mut only = blank.clone();
                only.details[index].clone_from(detail);
                parts.push(finish(&only)?);
            }
            Ok(parts)
        }
    }
}

/// Adds the components of [`mra`].
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when there is no component or the
/// components differ in length.
pub fn imra(components: &[Vec<f64>]) -> Result<Vec<f64>> {
    let mut sum = components
        .first()
        .cloned()
        .ok_or_else(|| invalid("a multiresolution analysis needs a component"))?;
    for component in &components[1..] {
        if component.len() != sum.len() {
            return Err(invalid("the components differ in length"));
        }
        for (total, value) in sum.iter_mut().zip(component) {
            *total += value;
        }
    }
    Ok(sum)
}
