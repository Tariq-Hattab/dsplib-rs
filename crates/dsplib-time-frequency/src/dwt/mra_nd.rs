// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Multiresolution analysis (MRA) of arrays.

use serde::{Deserialize, Serialize};

use super::multidim::NdBands;
use super::multilevel::{MultilevelBands, Wavedec2, wavedecn, waverecn};
use super::nd::{NdArray, per_axis, resolve_axes, two_axes};
use super::stationary_nd::{iswtn, swtn};
use super::{DwtMode, DwtWavelet, SwtOptions, swt_max_level};
use crate::Result;
use dsplib_core::invalid;

/// Which transform [`mran`] and [`mra2`] project with.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum MraTransformNd {
    /// The stationary transform with [`SwtOptions::norm`]. The default.
    #[default]
    Swt,
    /// The decimated transform in these modes: one, or one per axis.
    Dwt(Vec<DwtMode>),
}

/// Splits `data` into additive components of its own size, laid out as [`wavedecn`] coefficients.
///
/// With the stationary transform, a `None` level takes the deepest that every
/// axis of `data` supports.
///
/// # Errors
///
/// The errors of [`swtn`] and [`iswtn`], or of [`wavedecn`] and [`waverecn`].
pub fn mran(
    data: &NdArray,
    wavelets: &[DwtWavelet],
    level: Option<usize>,
    axes: Option<&[usize]>,
    transform: &MraTransformNd,
) -> Result<MultilevelBands<NdArray>> {
    let axes = resolve_axes(data.ndim(), axes, true)?;
    let wavelets = per_axis(wavelets, axes.len(), "wavelets")?;
    let coeffs: MultilevelBands<NdArray> = match transform {
        MraTransformNd::Swt => {
            let options = SwtOptions {
                level: level.or_else(|| data.shape().iter().map(|s| swt_max_level(*s)).min()),
                start_level: 0,
                trim_approx: true,
                norm: true,
            };
            swtn(data, &wavelets, Some(&axes), &options)?.try_into()?
        }
        MraTransformNd::Dwt(modes) => wavedecn(data, &wavelets, modes, level, Some(&axes))?,
    };
    let project = |only: MultilevelBands<NdArray>| -> Result<NdArray> {
        let whole = match transform {
            MraTransformNd::Swt => iswtn(&Vec::from(only), &wavelets, Some(&axes), true)?,
            MraTransformNd::Dwt(modes) => waverecn(&only, &wavelets, modes, Some(&axes))?,
        };
        Ok(whole.leading(data.shape()))
    };
    let zeros = coeffs.try_map(|band| Ok(NdArray::zeros(band.shape())))?;
    let mut only = zeros.clone();
    only.approximation.clone_from(&coeffs.approximation);
    let approximation = project(only)?;
    let mut details = Vec::with_capacity(coeffs.details.len());
    for (index, level) in coeffs.details.iter().enumerate() {
        let mut parts = NdBands::new();
        for (key, band) in level {
            let mut only = zeros.clone();
            only.details[index].insert(key.clone(), band.clone());
            parts.insert(key.clone(), project(only)?);
        }
        details.push(parts);
    }
    Ok(MultilevelBands {
        approximation,
        details,
    })
}

/// Adds `part` to `sum`.
fn add(sum: &mut NdArray, part: &NdArray) -> Result<()> {
    if sum.shape() != part.shape() {
        return Err(invalid("the components differ in shape"));
    }
    for (total, value) in sum.values_mut().iter_mut().zip(part.values()) {
        *total += value;
    }
    Ok(())
}

/// Adds the components of [`mran`].
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the components differ in shape.
pub fn imran(components: &MultilevelBands<NdArray>) -> Result<NdArray> {
    let mut sum = components.approximation.clone();
    for part in components.details.iter().flat_map(NdBands::values) {
        add(&mut sum, part)?;
    }
    Ok(sum)
}

/// Splits `data` as [`mran`] does along two axes, the last two when `None`.
///
/// The components are laid out as the coefficients of [`super::wavedec2`].
///
/// # Errors
///
/// The errors of [`mran`], and [`crate::DspError::Invalid`] when the array
/// has one axis and `axes` is `None`.
pub fn mra2(
    data: &NdArray,
    wavelets: &[DwtWavelet],
    level: Option<usize>,
    axes: Option<[usize; 2]>,
    transform: &MraTransformNd,
) -> Result<Wavedec2> {
    let axes = two_axes(data.ndim(), axes)?;
    mran(data, wavelets, level, Some(&axes), transform)?.try_into()
}

/// Adds the components of [`mra2`].
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the components differ in shape.
pub fn imra2(components: &Wavedec2) -> Result<NdArray> {
    let mut sum = components.approximation.clone();
    for level in &components.details {
        for part in [&level.horizontal, &level.vertical, &level.diagonal] {
            add(&mut sum, part)?;
        }
    }
    Ok(sum)
}
