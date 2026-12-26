// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Single-level transforms of arrays. Each runs the one-dimensional step along
//! one axis after another.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use super::nd::{AxisStep, NdArray, axis_steps, map_lanes, resolve_axes, two_axes};
use super::{DwtMode, DwtWavelet, analyze, synthesize_in};
use crate::Result;
use dsplib_core::invalid;

/// The bands of one level by key. A key has one letter per transformed axis,
/// in the order of the axes: `a` for approximation and `d` for detail.
pub type NdBands = BTreeMap<String, NdArray>;

/// The three detail bands of one two-dimensional level.
///
/// PyWavelets calls them `cH`, `cV` and `cD`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct Detail2 {
    /// The band `da`: detail along the first axis.
    pub horizontal: NdArray,
    /// The band `ad`: detail along the second axis.
    pub vertical: NdArray,
    /// The band `dd`: detail along both axes.
    pub diagonal: NdArray,
}

impl Detail2 {
    /// The bands under their `da`, `ad` and `dd` keys.
    pub(super) fn bands(&self) -> BTreeMap<String, &NdArray> {
        BTreeMap::from([
            ("da".to_owned(), &self.horizontal),
            ("ad".to_owned(), &self.vertical),
            ("dd".to_owned(), &self.diagonal),
        ])
    }

    /// Removes the `da`, `ad` and `dd` bands from `bands` and returns them.
    pub(super) fn take(bands: &mut NdBands) -> Result<Self> {
        let mut band = |key: &str| {
            bands
                .remove(key)
                .ok_or_else(|| invalid(format!("a two-dimensional level needs the band `{key}`")))
        };
        Ok(Self {
            horizontal: band("da")?,
            vertical: band("ad")?,
            diagonal: band("dd")?,
        })
    }
}

impl From<Detail2> for NdBands {
    fn from(detail: Detail2) -> Self {
        Self::from([
            ("da".to_owned(), detail.horizontal),
            ("ad".to_owned(), detail.vertical),
            ("dd".to_owned(), detail.diagonal),
        ])
    }
}

/// The analysis of `data` along each step in turn.
pub(super) fn analyze_steps(data: &NdArray, steps: &[AxisStep]) -> Result<NdBands> {
    let mut bands = vec![(String::new(), data.clone())];
    for step in steps {
        let mut next = Vec::with_capacity(bands.len() * 2);
        for (key, band) in &bands {
            let [approximation, detail] = map_lanes([band], step.axis, |[lane]| {
                let (a, d) = analyze(lane, &step.bank[0], &step.bank[1], step.mode)?;
                Ok([a, d])
            })?;
            next.push((format!("{key}a"), approximation));
            next.push((format!("{key}d"), detail));
        }
        bands = next;
    }
    Ok(bands.into_iter().collect())
}

/// The synthesis of `bands` along each step, the last step first. A missing
/// band counts as zeros.
pub(super) fn synthesize_steps<B: Borrow<NdArray>>(
    bands: &BTreeMap<String, B>,
    steps: &[AxisStep],
) -> Result<NdArray> {
    let (first, shape) = bands
        .iter()
        .next()
        .map(|(key, band)| (key, band.borrow().shape()))
        .ok_or_else(|| invalid("an inverse wavelet step needs a band"))?;
    if bands.keys().any(|key| key.len() != first.len()) {
        return Err(invalid("the band keys differ in length"));
    }
    if let Some(key) = bands
        .keys()
        .find(|key| key.contains(|c| c != 'a' && c != 'd'))
    {
        return Err(invalid(format!(
            "the band key `{key}` holds a letter other than `a` and `d`"
        )));
    }
    if bands.values().any(|band| band.borrow().shape() != shape) {
        return Err(invalid("the bands of one level must share a shape"));
    }
    if first.len() != steps.len() {
        return Err(invalid(
            "the band keys need one letter per transformed axis",
        ));
    }
    if steps.iter().any(|step| step.axis >= shape.len()) {
        return Err(invalid("the array has no such axis"));
    }
    let mut joined: Option<NdBands> = None;
    for (depth, step) in steps.iter().enumerate().rev() {
        let [low, high] = [&step.bank[2], &step.bank[3]];
        let join = |a: &NdArray, d: &NdArray| -> Result<NdArray> {
            let [array] = map_lanes([a, d], step.axis, |[a, d]| {
                Ok([synthesize_in(a, d, low, high, step.mode)?])
            })?;
            Ok(array)
        };
        let pair = |key: &str| -> Result<NdArray> {
            let band = |letter: char| -> Option<&NdArray> {
                let child = format!("{key}{letter}");
                match &joined {
                    Some(joined) => joined.get(&child),
                    None => bands.get(&child).map(Borrow::borrow),
                }
            };
            match (band('a'), band('d')) {
                (Some(a), Some(d)) => join(a, d),
                (Some(a), None) => join(a, &NdArray::zeros(a.shape())),
                (None, Some(d)) => join(&NdArray::zeros(d.shape()), d),
                (None, None) => Err(invalid("an inverse wavelet step needs a band")),
            }
        };
        let parents: BTreeSet<String> = match &joined {
            Some(joined) => joined.keys().map(|key| key[..depth].to_owned()).collect(),
            None => bands.keys().map(|key| key[..depth].to_owned()).collect(),
        };
        let mut next = NdBands::new();
        for parent in parents {
            let array = pair(&parent)?;
            next.insert(parent, array);
        }
        joined = Some(next);
    }
    let whole = match joined {
        Some(mut joined) => joined.remove(""),
        None => bands.get("").map(|band| band.borrow().clone()),
    };
    whole.ok_or_else(|| invalid("an inverse wavelet step needs a band"))
}

/// Computes one level of the transform along `axes`, every axis when `None`.
///
/// `wavelets` and `modes` hold one item, or one per axis. An axis listed twice is
/// transformed twice.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when an axis is past the array's last,
/// when `wavelets` or `modes` do not fit the axes, when a wavelet order is
/// outside its family's range, or when the reflect or antireflect mode meets
/// an axis of one sample.
pub fn dwtn(
    data: &NdArray,
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    axes: Option<&[usize]>,
) -> Result<NdBands> {
    let axes = resolve_axes(data.ndim(), axes, false)?;
    analyze_steps(data, &axis_steps(&axes, wavelets, modes)?)
}

/// Rebuilds the array that one level of bands came from. A missing band counts as
/// zeros.
///
/// `None` takes the leading axes, one per key letter.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when there is no band, when a key is
/// not made of `a` and `d` or the keys differ in length, when the bands differ
/// in shape or do not fit the filter, when the axes are not one per key letter
/// or pass the array's last, or when `wavelets` or `modes` do not fit the axes.
pub fn idwtn(
    bands: &NdBands,
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    axes: Option<&[usize]>,
) -> Result<NdArray> {
    let letters = bands.keys().next().map_or(0, String::len);
    let axes: Vec<usize> = axes.map_or_else(|| (0..letters).collect(), <[usize]>::to_vec);
    synthesize_steps(bands, &axis_steps(&axes, wavelets, modes)?)
}

/// Computes the approximation and the three detail bands of one level along two
/// axes, the last two when `None`.
///
/// # Errors
///
/// The errors of [`dwtn`], and [`crate::DspError::Invalid`] when the array has
/// one axis and `axes` is `None`.
pub fn dwt2(
    data: &NdArray,
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    axes: Option<[usize; 2]>,
) -> Result<(NdArray, Detail2)> {
    let axes = two_axes(data.ndim(), axes)?;
    let mut bands = dwtn(data, wavelets, modes, Some(&axes))?;
    let details = Detail2::take(&mut bands)?;
    let approximation = bands
        .remove("aa")
        .ok_or_else(|| invalid("a two-dimensional level needs the band `aa`"))?;
    Ok((approximation, details))
}

/// Rebuilds an array from its approximation, horizontal, vertical and diagonal
/// bands, in that order.
///
/// A missing band counts as zeros. `None` axes are the last two.
///
/// # Errors
///
/// The errors of [`idwtn`], and [`crate::DspError::Invalid`] when every band
/// is missing.
pub fn idwt2(
    bands: [Option<&NdArray>; 4],
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
    axes: Option<[usize; 2]>,
) -> Result<NdArray> {
    let keyed: BTreeMap<String, &NdArray> = ["aa", "da", "ad", "dd"]
        .into_iter()
        .zip(bands)
        .filter_map(|(key, band)| band.map(|band| (key.to_owned(), band)))
        .collect();
    let ndim = keyed
        .values()
        .next()
        .map(|band| band.ndim())
        .ok_or_else(|| invalid("an inverse wavelet step needs a band"))?;
    let axes = two_axes(ndim, axes)?;
    synthesize_steps(&keyed, &axis_steps(&axes, wavelets, modes)?)
}
