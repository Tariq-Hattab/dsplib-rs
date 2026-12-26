// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Stationary wavelet transforms (SWT) of arrays. Each level runs the
//! one-dimensional [`swt`] along each selected axis.

use std::borrow::Borrow;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::multidim::{Detail2, NdBands, synthesize_steps};
use super::multilevel::MultilevelBands;
use super::nd::{NdArray, axis_steps, counters, map_lanes, per_axis, resolve_axes, two_axes};
use super::{DwtMode, DwtWavelet, SwtOptions, swt, swt_max_level};
use crate::{DspError, Result};
use dsplib_core::invalid;

/// One level of a two-dimensional stationary transform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct Swt2Level {
    /// The approximation band. With `trim_approx`, only the deepest level
    /// holds one.
    pub approximation: Option<NdArray>,
    /// The three detail bands.
    pub details: Detail2,
}

impl TryFrom<Vec<NdBands>> for MultilevelBands<NdArray> {
    type Error = DspError;

    /// Keeps the deepest approximation and the details of each level of a
    /// [`swtn`] result. The other approximations are dropped.
    fn try_from(mut levels: Vec<NdBands>) -> Result<Self> {
        let all_approximation = levels
            .first()
            .and_then(|level| level.keys().next())
            .map(|key| "a".repeat(key.len()))
            .ok_or_else(|| invalid("the deepest level needs an approximation band"))?;
        let mut approximation = None;
        for level in levels.iter_mut().rev() {
            approximation = level.remove(&all_approximation);
        }
        Ok(Self {
            approximation: approximation
                .ok_or_else(|| invalid("the deepest level needs an approximation band"))?,
            details: levels,
        })
    }
}

impl From<MultilevelBands<NdArray>> for Vec<NdBands> {
    /// Returns the levels for [`iswtn`]. Only the deepest level holds the approximation.
    fn from(coeffs: MultilevelBands<NdArray>) -> Self {
        let mut levels = coeffs.details;
        let letters = levels
            .first()
            .and_then(|level| level.keys().next())
            .map_or(0, String::len);
        if levels.is_empty() {
            levels.push(NdBands::new());
        }
        levels[0].insert("a".repeat(letters), coeffs.approximation);
        levels
    }
}

/// Computes the stationary transform of an array, with the levels from the deepest to the first.
///
/// With `trim_approx`, only the deepest level holds its all-`a` band. A
/// `None` level takes the deepest that every transformed axis supports.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when an axis is repeated or past the
/// last, when `wavelets` does not fit the axes, and on the errors of [`swt`]
/// along each axis.
pub fn swtn(
    data: &NdArray,
    wavelets: &[DwtWavelet],
    axes: Option<&[usize]>,
    options: &SwtOptions,
) -> Result<Vec<NdBands>> {
    let axes = resolve_axes(data.ndim(), axes, true)?;
    let wavelets = per_axis(wavelets, axes.len(), "wavelets")?;
    let deepest = axes
        .iter()
        .map(|axis| swt_max_level(data.shape()[*axis]))
        .min()
        .unwrap_or(0);
    let level = options.level.unwrap_or(deepest);
    if level < 1 {
        return Err(invalid("the level must be at least one"));
    }
    let all_approximation = "a".repeat(axes.len());
    let mut approximation = data.clone();
    let mut levels = Vec::with_capacity(level);
    for depth in options.start_level..options.start_level + level {
        let one = SwtOptions {
            level: Some(1),
            start_level: depth,
            trim_approx: false,
            norm: options.norm,
        };
        let mut bands = vec![(String::new(), approximation)];
        for (axis, wavelet) in axes.iter().zip(&wavelets) {
            let mut next = Vec::with_capacity(bands.len() * 2);
            for (key, band) in &bands {
                let [low, high] = map_lanes([band], *axis, |[lane]| {
                    let level = swt(lane, *wavelet, &one)?
                        .pop()
                        .ok_or_else(|| invalid("a stationary step returned no level"))?;
                    Ok([level.approximation.unwrap_or_default(), level.detail])
                })?;
                next.push((format!("{key}a"), low));
                next.push((format!("{key}d"), high));
            }
            bands = next;
        }
        let mut bands: NdBands = bands.into_iter().collect();
        let deeper = if options.trim_approx {
            bands.remove(&all_approximation)
        } else {
            bands.get(&all_approximation).cloned()
        };
        approximation =
            deeper.ok_or_else(|| invalid("a stationary level lost its approximation"))?;
        levels.push(bands);
    }
    levels.reverse();
    if options.trim_approx {
        levels[0].insert(all_approximation, approximation);
    }
    Ok(levels)
}

/// [`iswtn`] over bands or references to bands.
fn inverse_levels<B: Borrow<NdArray>>(
    levels: &[BTreeMap<String, B>],
    wavelets: &[DwtWavelet],
    axes: Option<&[usize]>,
    norm: bool,
) -> Result<NdArray> {
    let no_approximation = || invalid("the deepest level needs an approximation band");
    let first = levels.first().ok_or_else(no_approximation)?;
    let letters = first.keys().next().map_or(0, String::len);
    let all_approximation = "a".repeat(letters);
    let mut output: NdArray = first
        .get(&all_approximation)
        .map(|band| band.borrow().clone())
        .ok_or_else(no_approximation)?;
    let shape = output.shape().to_vec();
    let axes = resolve_axes(shape.len(), axes, true)?;
    if axes.len() != letters {
        return Err(invalid(
            "the inverse needs one axis per letter of the band keys",
        ));
    }
    let mut steps = axis_steps(&axes, wavelets, &[DwtMode::Periodization])?;
    if norm {
        let scale = 2.0_f64.sqrt();
        for step in &mut steps {
            for filter in &mut step.bank[2..] {
                filter.iter_mut().for_each(|value| *value *= scale);
            }
        }
    }
    let count = levels.len();
    let same_shape = levels
        .iter()
        .flat_map(BTreeMap::values)
        .all(|band| band.borrow().shape() == shape);
    if !same_shape {
        return Err(invalid("the bands of every level must share one shape"));
    }
    if axes.iter().any(|axis| swt_max_level(shape[*axis]) < count) {
        return Err(invalid(
            "the bands must have a size that halves evenly once per level along each axis",
        ));
    }
    let mut odd_axis = vec![false; shape.len()];
    for (position, level) in levels.iter().enumerate() {
        let stride = 1_usize << (count - position - 1);
        for firsts in counters(&vec![stride; letters]) {
            let mut lattice: Vec<Vec<usize>> =
                shape.iter().map(|size| (0..*size).collect()).collect();
            for (first, axis) in firsts.iter().zip(&axes) {
                lattice[*axis] = (*first..shape[*axis]).step_by(stride).collect();
            }
            let mut sum = vec![0.0; lattice.iter().map(Vec::len).product()];
            let parities = counters(&vec![2; letters]);
            for odds in &parities {
                let mut picked = lattice.clone();
                for (odd, axis) in odds.iter().zip(&axes) {
                    picked[*axis] = lattice[*axis]
                        .iter()
                        .skip(*odd)
                        .step_by(2)
                        .copied()
                        .collect();
                    odd_axis[*axis] = *odd == 1;
                }
                let mut bands: NdBands = level
                    .iter()
                    .filter(|(key, _)| **key != all_approximation)
                    .map(|(key, band)| (key.clone(), band.borrow().take(&picked)))
                    .collect();
                bands.insert(all_approximation.clone(), output.take(&picked));
                let part = synthesize_steps(&bands, &steps)?;
                // Shift by one sample along each axis that used the odd-indexed samples.
                let rolled: Vec<Vec<usize>> = part
                    .shape()
                    .iter()
                    .zip(&odd_axis)
                    .map(|(size, odd)| {
                        let shift = if *odd { size - 1 } else { 0 };
                        (0..*size).map(|index| (index + shift) % size).collect()
                    })
                    .collect();
                for (total, value) in sum.iter_mut().zip(part.take(&rolled).values()) {
                    *total += value;
                }
            }
            let transforms = parities.len() as f64;
            sum.iter_mut().for_each(|total| *total /= transforms);
            output.put(&lattice, &sum);
        }
    }
    Ok(output)
}

/// Rebuilds the array from the levels of [`swtn`], ordered from the deepest to the first.
///
/// Only the deepest level's approximation is read. `norm` must equal the
/// forward transform's. `None` takes every axis.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when there is no level, when the
/// deepest level has no approximation, when the bands differ in shape, when a
/// transformed axis does not halve evenly once per level, when the axes are
/// not one per key letter, or when `wavelets` does not fit the axes.
pub fn iswtn(
    levels: &[NdBands],
    wavelets: &[DwtWavelet],
    axes: Option<&[usize]>,
    norm: bool,
) -> Result<NdArray> {
    inverse_levels(levels, wavelets, axes, norm)
}

/// Computes the stationary transform along two axes, the last two when `None`.
///
/// The levels come from the deepest to the first.
///
/// # Errors
///
/// The errors of [`swtn`], and [`crate::DspError::Invalid`] when the array
/// has one axis and `axes` is `None`.
pub fn swt2(
    data: &NdArray,
    wavelets: &[DwtWavelet],
    axes: Option<[usize; 2]>,
    options: &SwtOptions,
) -> Result<Vec<Swt2Level>> {
    let axes = two_axes(data.ndim(), axes)?;
    swtn(data, wavelets, Some(&axes), options)?
        .into_iter()
        .map(|mut bands| {
            Ok(Swt2Level {
                approximation: bands.remove("aa"),
                details: Detail2::take(&mut bands)?,
            })
        })
        .collect()
}

/// Rebuilds the array from the levels of [`swt2`], ordered from the deepest to
/// the first. `None` axes are the last two.
///
/// # Errors
///
/// The errors of [`iswtn`], and [`crate::DspError::Invalid`] when the bands
/// have one axis and `axes` is `None`.
pub fn iswt2(
    levels: &[Swt2Level],
    wavelets: &[DwtWavelet],
    axes: Option<[usize; 2]>,
    norm: bool,
) -> Result<NdArray> {
    let ndim = levels
        .first()
        .map_or(0, |level| level.details.diagonal.ndim());
    let axes = two_axes(ndim, axes)?;
    let keyed: Vec<BTreeMap<String, &NdArray>> = levels
        .iter()
        .map(|level| {
            let mut bands = level.details.bands();
            if let Some(approximation) = &level.approximation {
                bands.insert("aa".to_owned(), approximation);
            }
            bands
        })
        .collect();
    inverse_levels(&keyed, wavelets, Some(&axes), norm)
}
