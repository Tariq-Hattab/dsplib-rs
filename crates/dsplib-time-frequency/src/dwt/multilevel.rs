// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Multilevel transforms of arrays, their inverses, the fully separable
//! transform, and the packing of coefficients into one array or vector.

use std::collections::BTreeMap;
use std::ops::Range;

use serde::{Deserialize, Serialize};

use super::multidim::{Detail2, NdBands, analyze_steps, synthesize_steps};
use super::nd::{
    NdArray, axis_steps, coefficient_len, counters, map_lanes, per_axis, resolve_axes, two_axes,
};
use super::{DwtMode, DwtWavelet, WaveletCoefficients, wavedec, waverec};
use crate::{DspError, Result};
use dsplib_core::invalid;

/// The bands of a multilevel transform: one value for the deepest approximation
/// and one per detail band of each level.
///
/// The values are the coefficient arrays, their shapes, or their place in a packed array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct MultilevelBands<T> {
    /// The value of the deepest approximation.
    pub approximation: T,
    /// The detail bands of each level by key, the deepest level first.
    pub details: Vec<BTreeMap<String, T>>,
}

impl<T> MultilevelBands<T> {
    /// The same layout with `convert` applied to every value.
    pub(super) fn try_map<U>(
        &self,
        mut convert: impl FnMut(&T) -> Result<U>,
    ) -> Result<MultilevelBands<U>> {
        Ok(MultilevelBands {
            approximation: convert(&self.approximation)?,
            details: self
                .details
                .iter()
                .map(|level| {
                    level
                        .iter()
                        .map(|(key, value)| Ok((key.clone(), convert(value)?)))
                        .collect()
                })
                .collect::<Result<_>>()?,
        })
    }
}

impl MultilevelBands<NdArray> {
    /// The shape of every array, which [`wavedecn_size`] and
    /// [`unravel_coeffs`] read.
    #[must_use]
    pub fn shapes(&self) -> MultilevelBands<Vec<usize>> {
        MultilevelBands {
            approximation: self.approximation.shape().to_vec(),
            details: self
                .details
                .iter()
                .map(|level| {
                    level
                        .iter()
                        .map(|(key, band)| (key.clone(), band.shape().to_vec()))
                        .collect()
                })
                .collect(),
        }
    }
}

/// The coefficients of [`wavedec2`], a multilevel two-dimensional transform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct Wavedec2 {
    /// The approximation at the deepest level.
    pub approximation: NdArray,
    /// The detail bands of each level, the deepest level first.
    pub details: Vec<Detail2>,
}

impl From<Wavedec2> for MultilevelBands<NdArray> {
    fn from(coeffs: Wavedec2) -> Self {
        Self {
            approximation: coeffs.approximation,
            details: coeffs.details.into_iter().map(NdBands::from).collect(),
        }
    }
}

impl TryFrom<MultilevelBands<NdArray>> for Wavedec2 {
    type Error = DspError;

    /// Every level needs the bands `da`, `ad` and `dd`.
    fn try_from(coeffs: MultilevelBands<NdArray>) -> Result<Self> {
        Ok(Self {
            approximation: coeffs.approximation,
            details: coeffs
                .details
                .into_iter()
                .map(|mut level| Detail2::take(&mut level))
                .collect::<Result<_>>()?,
        })
    }
}

impl TryFrom<WaveletCoefficients> for MultilevelBands<NdArray> {
    type Error = DspError;

    /// A one-dimensional `wavedec` result with each detail under the key `d`.
    fn try_from(coeffs: WaveletCoefficients) -> Result<Self> {
        let array = |values: Vec<f64>| NdArray::new(vec![values.len()], values);
        Ok(Self {
            approximation: array(coeffs.approximation)?,
            details: coeffs
                .details
                .into_iter()
                .map(|detail| Ok(BTreeMap::from([("d".to_owned(), array(detail)?)])))
                .collect::<Result<_>>()?,
        })
    }
}

impl TryFrom<MultilevelBands<NdArray>> for WaveletCoefficients {
    type Error = DspError;

    /// Every level needs the band `d`.
    fn try_from(coeffs: MultilevelBands<NdArray>) -> Result<Self> {
        Ok(Self {
            approximation: coeffs.approximation.into_values(),
            details: coeffs
                .details
                .into_iter()
                .map(|mut level| {
                    level
                        .remove("d")
                        .map(NdArray::into_values)
                        .ok_or_else(|| invalid("a one-dimensional level needs the band `d`"))
                })
                .collect::<Result<_>>()?,
        })
    }
}

/// Returns the deepest level that every transformed axis of an array of `shape`
/// supports.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when there is no axis, when an axis is
/// repeated or past the last, when `wavelets` does not fit the axes, or when a
/// wavelet order is outside its family's range.
pub fn dwtn_max_level(
    shape: &[usize],
    wavelets: &[DwtWavelet],
    axes: Option<&[usize]>,
) -> Result<usize> {
    let axes = resolve_axes(shape.len(), axes, true)?;
    let wavelets = per_axis(wavelets, axes.len(), "wavelets")?;
    let mut deepest = None;
    for (axis, wavelet) in axes.iter().zip(wavelets) {
        let level = wavelet.max_level(shape[*axis])?;
        deepest = Some(deepest.map_or(level, |deepest: usize| deepest.min(level)));
    }
    deepest.ok_or_else(|| invalid("a wavelet transform needs at least one axis"))
}

/// Computes the multilevel transform of `data` along `axes`.
///
/// With `None`, use [`dwtn_max_level`]. An explicit level may go deeper.
/// `wavelets` and `modes` hold one item, or one per axis.
///
/// # Errors
///
/// The errors of [`dwtn_max_level`] and [`super::dwtn`].
pub fn wavedecn(
    data: &NdArray,
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    level: Option<usize>,
    axes: Option<&[usize]>,
) -> Result<MultilevelBands<NdArray>> {
    let axes = resolve_axes(data.ndim(), axes, true)?;
    let steps = axis_steps(&axes, wavelets, modes)?;
    let deepest = dwtn_max_level(data.shape(), wavelets, Some(&axes))?;
    let level = level.unwrap_or(deepest);
    let all_approximation = "a".repeat(axes.len());
    let mut approximation = data.clone();
    let mut details = Vec::with_capacity(level);
    for _ in 0..level {
        let mut bands = analyze_steps(&approximation, &steps)?;
        if let Some(next) = bands.remove(&all_approximation) {
            approximation = next;
        }
        details.push(bands);
    }
    details.reverse();
    Ok(MultilevelBands {
        approximation,
        details,
    })
}

/// Rebuilds the array that a multilevel transform came from.
///
/// A level may lack bands, which count as zeros. The result can hold one
/// sample more than the original along an axis.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the arrays differ in their number
/// of axes, when an approximation is not as large as the next level's details
/// or one sample larger, and on the errors of [`super::idwtn`]. With no detail
/// level the approximation is returned.
pub fn waverecn(
    coeffs: &MultilevelBands<NdArray>,
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    axes: Option<&[usize]>,
) -> Result<NdArray> {
    let mut approximation = coeffs.approximation.clone();
    if coeffs.details.is_empty() {
        return Ok(approximation);
    }
    let ndim = approximation.ndim();
    if coeffs
        .details
        .iter()
        .flat_map(BTreeMap::values)
        .any(|band| band.ndim() != ndim)
    {
        return Err(invalid(
            "all coefficient arrays need the same number of axes",
        ));
    }
    let axes = resolve_axes(ndim, axes, true)?;
    let steps = axis_steps(&axes, wavelets, modes)?;
    let all_approximation = "a".repeat(axes.len());
    for (index, level) in coeffs.details.iter().enumerate() {
        if let Some(detail) = level.values().next().filter(|_| index > 0) {
            let fits = approximation
                .shape()
                .iter()
                .zip(detail.shape())
                .all(|(a, d)| a == d || *a == d + 1);
            if !fits {
                return Err(invalid("an approximation does not fit the next level"));
            }
            approximation = approximation.leading(detail.shape());
        }
        let mut bands: BTreeMap<String, &NdArray> = level
            .iter()
            .map(|(key, band)| (key.clone(), band))
            .collect();
        bands.insert(all_approximation.clone(), &approximation);
        let next = synthesize_steps(&bands, &steps)?;
        approximation = next;
    }
    Ok(approximation)
}

/// Computes the multilevel transform along two axes, the last two when `None`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the array has one axis, and on
/// the errors of [`wavedecn`].
pub fn wavedec2(
    data: &NdArray,
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    level: Option<usize>,
    axes: Option<[usize; 2]>,
) -> Result<Wavedec2> {
    if data.ndim() < 2 {
        return Err(invalid(
            "a two-dimensional transform needs an array of two or more axes",
        ));
    }
    let axes = two_axes(data.ndim(), axes)?;
    wavedecn(data, wavelets, modes, level, Some(&axes))?.try_into()
}

/// Rebuilds the array that a [`wavedec2`] result came from.
///
/// An approximation one sample longer than the next level's details along an
/// axis loses that sample, at every level.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the axes are equal, when the
/// arrays differ in their number of axes, and on the errors of
/// [`super::idwtn`]. With no detail level the approximation is returned.
pub fn waverec2(
    coeffs: &Wavedec2,
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    axes: Option<[usize; 2]>,
) -> Result<NdArray> {
    let mut approximation = coeffs.approximation.clone();
    if coeffs.details.is_empty() {
        return Ok(approximation);
    }
    let axes = two_axes(approximation.ndim(), axes)?;
    let axes = resolve_axes(approximation.ndim(), Some(&axes), true)?;
    let steps = axis_steps(&axes, wavelets, modes)?;
    for level in &coeffs.details {
        let detail = level.horizontal.shape();
        if detail.len() != approximation.ndim() {
            return Err(invalid(
                "all coefficient arrays need the same number of axes",
            ));
        }
        let trimmed: Vec<usize> = approximation
            .shape()
            .iter()
            .zip(detail)
            .map(|(a, d)| if *a == d + 1 { *d } else { *a })
            .collect();
        approximation = approximation.leading(&trimmed);
        let mut bands = level.bands();
        bands.insert("aa".to_owned(), &approximation);
        let next = synthesize_steps(&bands, &steps)?;
        approximation = next;
    }
    Ok(approximation)
}

/// The transformed axes of coefficients whose keys hold `letters` letters.
fn coefficient_axes(ndim: usize, letters: usize, axes: Option<&[usize]>) -> Result<Vec<usize>> {
    if axes.is_none() && letters < ndim {
        return Err(invalid(
            "the coefficients cover only some of the axes, so `axes` must be given",
        ));
    }
    let axes = resolve_axes(ndim, axes, false)?;
    if axes.len() != letters {
        return Err(invalid(
            "the number of axes differs from the number of letters in the band keys",
        ));
    }
    Ok(axes)
}

/// Packs every band into one array and returns the place of each band.
///
/// `padding` fills the cells no band covers. `None` rejects coefficients that
/// leave such cells. `axes` are the transformed axes, every axis when `None`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the arrays differ in their number
/// of axes, when `axes` is not one axis per key letter, when a level lacks its
/// all-detail band, when a band does not fit its place, or when `padding` is
/// `None` and the bands do not fill the array.
pub fn coeffs_to_array(
    coeffs: &MultilevelBands<NdArray>,
    padding: Option<f64>,
    axes: Option<&[usize]>,
) -> Result<(NdArray, MultilevelBands<Vec<Range<usize>>>)> {
    let approximation = &coeffs.approximation;
    let ndim = approximation.ndim();
    let whole = |shape: &[usize]| -> Vec<Range<usize>> { shape.iter().map(|s| 0..*s).collect() };
    let Some(first) = coeffs.details.first() else {
        let slices = MultilevelBands {
            approximation: whole(approximation.shape()),
            details: Vec::new(),
        };
        return Ok((approximation.clone(), slices));
    };
    if coeffs
        .details
        .iter()
        .flat_map(BTreeMap::values)
        .any(|band| band.ndim() != ndim)
    {
        return Err(invalid(
            "all coefficient arrays need the same number of axes",
        ));
    }
    let letters = first.keys().next().map_or(0, String::len);
    let axes = coefficient_axes(ndim, letters, axes)?;
    let all_detail = "d".repeat(letters);
    let mut corners = Vec::with_capacity(coeffs.details.len());
    let mut shape = approximation.shape().to_vec();
    let mut count = approximation.values().len();
    for level in &coeffs.details {
        let detail = level
            .get(&all_detail)
            .ok_or_else(|| invalid(format!("a level lacks the band `{all_detail}`")))?;
        corners.push(shape.clone());
        for axis in &axes {
            shape[*axis] += detail.shape()[*axis];
        }
        count += level
            .values()
            .map(|band| band.values().len())
            .sum::<usize>();
    }
    let size: usize = shape.iter().product();
    if padding.is_none() && size != count {
        return Err(invalid("the bands leave gaps, so `padding` must be given"));
    }
    let mut array = NdArray::new(shape.clone(), vec![padding.unwrap_or(0.0); size])?;
    let place = whole(approximation.shape());
    array.assign(&place, approximation)?;
    let mut details = Vec::with_capacity(coeffs.details.len());
    for (level, corner) in coeffs.details.iter().zip(corners) {
        let mut places = BTreeMap::new();
        for (key, band) in level {
            if key.len() != letters {
                return Err(invalid("the band keys differ in length"));
            }
            let mut ranges = whole(&shape);
            for (letter, axis) in key.chars().zip(&axes) {
                let length = band.shape()[*axis];
                ranges[*axis] = match letter {
                    'a' => 0..length,
                    'd' => corner[*axis]..corner[*axis] + length,
                    _ => return Err(invalid(format!("unknown letter in the band key `{key}`"))),
                };
            }
            array.assign(&ranges, band)?;
            places.insert(key.clone(), ranges);
        }
        details.push(places);
    }
    let slices = MultilevelBands {
        approximation: place,
        details,
    };
    Ok((array, slices))
}

/// Cuts the bands at `slices` out of a packed `array`.
///
/// The result converts into [`Wavedec2`] or [`WaveletCoefficients`].
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when a slice does not fit the array.
pub fn array_to_coeffs(
    array: &NdArray,
    slices: &MultilevelBands<Vec<Range<usize>>>,
) -> Result<MultilevelBands<NdArray>> {
    slices.try_map(|ranges| array.slice(ranges))
}

/// Returns the band shapes of [`wavedecn`] on an array of `shape`.
///
/// `None` takes the deepest level that the shortest transformed axis supports under the
/// longest filter. This can be lower than the default of [`wavedecn`].
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when there is no axis, when an axis is
/// repeated or past the last, when `wavelets` or `modes` do not fit the axes,
/// or when a wavelet order is outside its family's range.
pub fn wavedecn_shapes(
    shape: &[usize],
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    level: Option<usize>,
    axes: Option<&[usize]>,
) -> Result<MultilevelBands<Vec<usize>>> {
    let axes = resolve_axes(shape.len(), axes, true)?;
    let steps = axis_steps(&axes, wavelets, modes)?;
    let wavelets = per_axis(wavelets, axes.len(), "wavelets")?;
    let shortest = axes.iter().map(|axis| shape[*axis]).min();
    let mut longest: Option<(usize, DwtWavelet)> = None;
    for (wavelet, step) in wavelets.iter().zip(&steps) {
        let taps = step.bank[0].len();
        if longest.is_none_or(|(most, _)| taps > most) {
            longest = Some((taps, *wavelet));
        }
    }
    let (Some(shortest), Some((_, longest))) = (shortest, longest) else {
        return Err(invalid("a wavelet transform needs at least one axis"));
    };
    let level = match level {
        Some(level) => level,
        None => longest.max_level(shortest)?,
    };
    let keys: Vec<String> = counters(&vec![2; axes.len()])
        .iter()
        .skip(1)
        .map(|key| {
            key.iter()
                .map(|d| if *d == 0 { 'a' } else { 'd' })
                .collect()
        })
        .collect();
    let mut approximation = shape.to_vec();
    let mut details = Vec::with_capacity(level);
    for _ in 0..level {
        for step in &steps {
            approximation[step.axis] = coefficient_len(approximation[step.axis], step);
        }
        details.push(
            keys.iter()
                .map(|key| (key.clone(), approximation.clone()))
                .collect(),
        );
    }
    details.reverse();
    Ok(MultilevelBands {
        approximation,
        details,
    })
}

/// Returns the number of coefficients in arrays of `shapes`.
#[must_use]
pub fn wavedecn_size(shapes: &MultilevelBands<Vec<usize>>) -> usize {
    let size = |shape: &Vec<usize>| shape.iter().product::<usize>();
    size(&shapes.approximation)
        + shapes
            .details
            .iter()
            .flat_map(BTreeMap::values)
            .map(size)
            .sum::<usize>()
}

/// Packs every band into one vector. Returns the vector, each band's range in it
/// and the band shapes.
///
/// The approximation comes first, then each level in key order.
#[must_use]
pub fn ravel_coeffs(
    coeffs: &MultilevelBands<NdArray>,
) -> (
    Vec<f64>,
    MultilevelBands<Range<usize>>,
    MultilevelBands<Vec<usize>>,
) {
    let shapes = coeffs.shapes();
    let mut values = Vec::with_capacity(wavedecn_size(&shapes));
    let mut place = |band: &NdArray| {
        let start = values.len();
        values.extend_from_slice(band.values());
        start..values.len()
    };
    let slices = MultilevelBands {
        approximation: place(&coeffs.approximation),
        details: coeffs
            .details
            .iter()
            .map(|level| {
                level
                    .iter()
                    .map(|(key, band)| (key.clone(), place(band)))
                    .collect()
            })
            .collect(),
    };
    (values, slices, shapes)
}

/// Cuts the bands out of a vector of `values`, with the `slices` and `shapes`
/// that [`ravel_coeffs`] returned.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the slices and the shapes differ
/// in their levels or keys, when a slice passes the end of the values, or when
/// a slice does not hold as many values as its shape.
pub fn unravel_coeffs(
    values: &[f64],
    slices: &MultilevelBands<Range<usize>>,
    shapes: &MultilevelBands<Vec<usize>>,
) -> Result<MultilevelBands<NdArray>> {
    if slices.details.len() != shapes.details.len() {
        return Err(invalid("the slices and shapes differ in level count"));
    }
    let band = |range: &Range<usize>, shape: &Vec<usize>| -> Result<NdArray> {
        let picked = values
            .get(range.clone())
            .ok_or_else(|| invalid("a coefficient slice passes the end of the values"))?;
        NdArray::new(shape.clone(), picked.to_vec())
    };
    let mut details = Vec::with_capacity(slices.details.len());
    for (level_slices, level_shapes) in slices.details.iter().zip(&shapes.details) {
        let mut level = NdBands::new();
        for (key, range) in level_slices {
            let shape = level_shapes
                .get(key)
                .ok_or_else(|| invalid(format!("the shapes lack the band `{key}`")))?;
            level.insert(key.clone(), band(range, shape)?);
        }
        details.push(level);
    }
    Ok(MultilevelBands {
        approximation: band(&slices.approximation, &shapes.approximation)?,
        details,
    })
}

/// The coefficients of [`fswavedecn`], a fully separable transform.
///
/// Matches PyWavelets' `FswavedecnResult`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct SeparableCoefficients {
    /// One array holds all coefficients and has as many axes as the data.
    pub coeffs: NdArray,
    /// For each transformed axis, the range of each of its bands along that
    /// axis: the approximation, then the details from the deepest level.
    pub coeff_slices: Vec<Vec<Range<usize>>>,
    /// The wavelet of each transformed axis.
    pub wavelets: Vec<DwtWavelet>,
    /// The extension mode of each transformed axis.
    pub modes: Vec<DwtMode>,
    /// The transformed axes.
    pub axes: Vec<usize>,
}

impl SeparableCoefficients {
    /// The number of levels along each transformed axis.
    #[must_use]
    pub fn levels(&self) -> Vec<usize> {
        self.coeff_slices
            .iter()
            .map(|bands| bands.len().saturating_sub(1))
            .collect()
    }

    /// The place of the band at `levels`, one band index per transformed axis.
    fn place(&self, levels: &[usize]) -> Result<Vec<Range<usize>>> {
        if levels.len() != self.axes.len() || self.axes.len() != self.coeff_slices.len() {
            return Err(invalid("a band needs one index per transformed axis"));
        }
        let mut ranges: Vec<Range<usize>> =
            self.coeffs.shape().iter().map(|size| 0..*size).collect();
        for ((axis, level), bands) in self.axes.iter().zip(levels).zip(&self.coeff_slices) {
            let range = bands.get(*level).ok_or_else(|| {
                invalid("a band index is above the number of levels along its axis")
            })?;
            *ranges
                .get_mut(*axis)
                .ok_or_else(|| invalid("the array has no such axis"))? = range.clone();
        }
        Ok(ranges)
    }

    /// The band at `levels`, one index per transformed axis. Index 0 is the
    /// approximation and index 1 the deepest detail.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when there is not one index per
    /// transformed axis, or when an index passes the levels of its axis.
    pub fn band(&self, levels: &[usize]) -> Result<NdArray> {
        self.coeffs.slice(&self.place(levels)?)
    }

    /// Replaces the band at `levels` with `band`.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::band`], and [`crate::DspError::Invalid`] when
    /// `band` and the band it replaces differ in shape.
    pub fn set_band(&mut self, levels: &[usize], band: &NdArray) -> Result<()> {
        let place = self.place(levels)?;
        self.coeffs.assign(&place, band)
    }

    /// The band that is the approximation along every transformed axis.
    ///
    /// # Errors
    ///
    /// The errors of [`Self::band`].
    pub fn approx(&self) -> Result<NdArray> {
        self.band(&vec![0; self.axes.len()])
    }

    /// The index of every band but the approximation, in sorted order.
    #[must_use]
    pub fn detail_keys(&self) -> Vec<Vec<usize>> {
        let bases: Vec<usize> = self.levels().iter().map(|levels| levels + 1).collect();
        let mut keys = counters(&bases);
        keys.retain(|key| key.iter().any(|level| *level != 0));
        keys
    }
}

/// Computes a whole multilevel transform along each axis in turn.
///
/// `wavelets`, `modes` and `levels` hold one item, or one per axis. A `None`
/// level takes the maximum level of its axis.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when an axis is repeated or past the
/// last, when `wavelets`, `modes` or `levels` do not fit the axes, and on the
/// errors of [`wavedec`].
pub fn fswavedecn(
    data: &NdArray,
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    levels: &[Option<usize>],
    axes: Option<&[usize]>,
) -> Result<SeparableCoefficients> {
    let axes = resolve_axes(data.ndim(), axes, true)?;
    let wavelets = per_axis(wavelets, axes.len(), "wavelets")?;
    let modes = per_axis(modes, axes.len(), "modes")?;
    let levels = per_axis(levels, axes.len(), "levels")?;
    let mut coeffs = data.clone();
    let mut coeff_slices = Vec::with_capacity(axes.len());
    for (index, axis) in axes.iter().enumerate() {
        let mut lengths = Vec::new();
        let [next] = map_lanes([&coeffs], *axis, |[lane]| {
            let bands = wavedec(lane, wavelets[index], levels[index], modes[index])?;
            if lengths.is_empty() {
                lengths.push(bands.approximation.len());
                lengths.extend(bands.details.iter().map(Vec::len));
            }
            let mut joined = bands.approximation;
            joined.extend(bands.details.into_iter().flatten());
            Ok([joined])
        })?;
        let mut start = 0;
        coeff_slices.push(
            lengths
                .into_iter()
                .map(|length| {
                    start += length;
                    start - length..start
                })
                .collect(),
        );
        coeffs = next;
    }
    Ok(SeparableCoefficients {
        coeffs,
        coeff_slices,
        wavelets,
        modes,
        axes,
    })
}

/// Rebuilds the array that a fully separable transform came from.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when an axis is repeated or past the
/// last, when the slices, wavelets or modes are not one per axis, when a slice
/// passes the end of its axis, and on the errors of [`waverec`].
pub fn fswaverecn(result: &SeparableCoefficients) -> Result<NdArray> {
    let axes = resolve_axes(result.coeffs.ndim(), Some(&result.axes), true)?;
    if axes.len() != result.coeff_slices.len() {
        return Err(invalid("the result needs one slice list per axis"));
    }
    let wavelets = per_axis(&result.wavelets, axes.len(), "wavelets")?;
    let modes = per_axis(&result.modes, axes.len(), "modes")?;
    let mut array = result.coeffs.clone();
    for (index, axis) in axes.iter().enumerate() {
        let [next] = map_lanes([&array], *axis, |[lane]| {
            let mut bands = result.coeff_slices[index].iter().map(|range| {
                lane.get(range.clone())
                    .map(<[f64]>::to_vec)
                    .ok_or_else(|| invalid("a coefficient slice passes the end of its axis"))
            });
            let approximation = bands
                .next()
                .ok_or_else(|| invalid("an axis needs its approximation slice"))??;
            let coefficients = WaveletCoefficients {
                approximation,
                details: bands.collect::<Result<_>>()?,
            };
            Ok([waverec(&coefficients, wavelets[index], modes[index])?])
        })?;
        array = next;
    }
    Ok(array)
}
