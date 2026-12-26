// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A row-major n-dimensional array, and the helpers that run a
//! one-dimensional transform along one of its axes.

use std::ops::Range;

use serde::{Deserialize, Serialize};

use super::{DwtMode, DwtWavelet};
use crate::{DspError, Planar, Result};
use dsplib_core::invalid;

/// An n-dimensional array of samples in row-major order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Parts", into = "Parts")]
pub struct NdArray {
    shape: Vec<usize>,
    values: Vec<f64>,
}

/// The serialized form of an [`NdArray`].
#[derive(Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
struct Parts {
    shape: Vec<usize>,
    values: Vec<f64>,
}

/// The schema of the serialized form.
#[cfg(feature = "schemars")]
impl schemars::JsonSchema for NdArray {
    fn schema_name() -> String {
        "NdArray".to_owned()
    }

    fn json_schema(generator: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
        Parts::json_schema(generator)
    }
}

impl TryFrom<Parts> for NdArray {
    type Error = DspError;

    fn try_from(parts: Parts) -> Result<Self> {
        Self::new(parts.shape, parts.values)
    }
}

impl From<NdArray> for Parts {
    fn from(array: NdArray) -> Self {
        Self {
            shape: array.shape,
            values: array.values,
        }
    }
}

impl From<Planar<'_>> for NdArray {
    /// The block as a `(channels, frames)` array.
    fn from(block: Planar<'_>) -> Self {
        Self {
            shape: vec![block.channels(), block.frames()],
            values: block.samples().to_vec(),
        }
    }
}

impl NdArray {
    /// An array of `shape` over row-major `values`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when `shape` has no axis or an
    /// axis of size zero, or when its product is not the number of values.
    pub fn new(shape: Vec<usize>, values: Vec<f64>) -> Result<Self> {
        let size = shape
            .iter()
            .try_fold(1_usize, |size, axis| size.checked_mul(*axis));
        if shape.is_empty() || shape.contains(&0) || size != Some(values.len()) {
            return Err(invalid(format!(
                "an array of shape {shape:?} needs one or more axes, no empty axis, and as many \
                 values as its shape holds, not {}",
                values.len()
            )));
        }
        Ok(Self { shape, values })
    }

    /// Creates an array of zeros with a shape returned by a transform.
    pub(super) fn zeros(shape: &[usize]) -> Self {
        Self {
            shape: shape.to_vec(),
            values: vec![0.0; shape.iter().product()],
        }
    }

    /// The size of each axis.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of axes.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// The values in row-major order.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The values in row-major order, mutable.
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// The row-major values, without the shape.
    #[must_use]
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }

    /// The flat position of every element picked by `indices`, a list of
    /// positions per axis, in the row-major order of the picked block.
    fn offsets(&self, indices: &[Vec<usize>]) -> Vec<usize> {
        let mut stride = self.values.len();
        let mut offsets = vec![0];
        for (size, picked) in self.shape.iter().zip(indices) {
            stride /= size;
            offsets = offsets
                .iter()
                .flat_map(|offset| picked.iter().map(move |index| offset + index * stride))
                .collect();
        }
        offsets
    }

    /// The block picked by `indices`, a list of positions per axis.
    pub(super) fn take(&self, indices: &[Vec<usize>]) -> Self {
        Self {
            shape: indices.iter().map(Vec::len).collect(),
            values: self
                .offsets(indices)
                .into_iter()
                .map(|offset| self.values[offset])
                .collect(),
        }
    }

    /// Writes `values` over the block picked by `indices`.
    pub(super) fn put(&mut self, indices: &[Vec<usize>], values: &[f64]) {
        for (offset, value) in self.offsets(indices).into_iter().zip(values) {
            self.values[offset] = *value;
        }
    }

    /// `ranges` as positions per axis, checked against the shape.
    fn positions(&self, ranges: &[Range<usize>]) -> Result<Vec<Vec<usize>>> {
        let fits = ranges.len() == self.ndim()
            && ranges
                .iter()
                .zip(&self.shape)
                .all(|(range, size)| range.start < range.end && range.end <= *size);
        if !fits {
            return Err(invalid(format!(
                "the ranges {ranges:?} do not pick a block of an array of shape {:?}",
                self.shape
            )));
        }
        Ok(ranges.iter().map(|range| range.clone().collect()).collect())
    }

    /// The block inside `ranges`, one range per axis.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when there is not one range per
    /// axis, or when a range is empty or passes the end of its axis.
    pub fn slice(&self, ranges: &[Range<usize>]) -> Result<Self> {
        Ok(self.take(&self.positions(ranges)?))
    }

    /// Writes `source` over the block inside `ranges`, one range per axis.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when there is not one range per
    /// axis, when a range is empty or passes the end of its axis, or when
    /// `source` does not have the block's shape.
    pub fn assign(&mut self, ranges: &[Range<usize>], source: &Self) -> Result<()> {
        let positions = self.positions(ranges)?;
        if !positions
            .iter()
            .map(Vec::len)
            .eq(source.shape.iter().copied())
        {
            return Err(invalid(format!(
                "an array of shape {:?} does not fill the ranges {ranges:?}",
                source.shape
            )));
        }
        self.put(&positions, &source.values);
        Ok(())
    }

    /// The leading block of `shape`. Each axis of the array is at least that long.
    pub(super) fn leading(self, shape: &[usize]) -> Self {
        if self.shape == shape {
            return self;
        }
        let indices: Vec<Vec<usize>> = shape.iter().map(|size| (0..*size).collect()).collect();
        self.take(&indices)
    }
}

/// Runs `step` on each lane of `inputs` along `axis`, and gathers the lanes it
/// returns into arrays. The inputs must share a shape.
pub(super) fn map_lanes<const N: usize, const M: usize>(
    inputs: [&NdArray; N],
    axis: usize,
    mut step: impl FnMut([&[f64]; N]) -> Result<[Vec<f64>; M]>,
) -> Result<[NdArray; M]> {
    let shape = inputs[0].shape();
    if inputs.iter().any(|input| input.shape() != shape) {
        return Err(invalid("the bands of one level must share a shape"));
    }
    let length = shape[axis];
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut lanes: [Vec<f64>; N] = std::array::from_fn(|_| vec![0.0; length]);
    let mut outputs: [Vec<f64>; M] = std::array::from_fn(|_| Vec::new());
    let mut produced = 0;
    for block in 0..outer {
        for column in 0..inner {
            for (lane, input) in lanes.iter_mut().zip(inputs) {
                for (index, slot) in lane.iter_mut().enumerate() {
                    *slot = input.values[(block * length + index) * inner + column];
                }
            }
            let results = step(std::array::from_fn(|input| lanes[input].as_slice()))?;
            if block == 0 && column == 0 {
                produced = results.first().map_or(0, Vec::len);
                for output in &mut outputs {
                    *output = vec![0.0; outer * produced * inner];
                }
            }
            for (output, result) in outputs.iter_mut().zip(&results) {
                for (index, value) in result.iter().enumerate() {
                    output[(block * produced + index) * inner + column] = *value;
                }
            }
        }
    }
    let mut shape = shape.to_vec();
    shape[axis] = produced;
    Ok(outputs.map(|values| NdArray {
        shape: shape.clone(),
        values,
    }))
}

/// The axes of a transform: `axes`, or every axis of the array when `None`.
pub(super) fn resolve_axes(
    ndim: usize,
    axes: Option<&[usize]>,
    unique: bool,
) -> Result<Vec<usize>> {
    let axes: Vec<usize> = axes.map_or_else(|| (0..ndim).collect(), <[usize]>::to_vec);
    if axes.iter().any(|axis| *axis >= ndim) {
        return Err(invalid("the array has no such axis"));
    }
    let repeated = axes
        .iter()
        .enumerate()
        .any(|(index, axis)| axes[..index].contains(axis));
    if unique && repeated {
        return Err(invalid("the axes must be distinct"));
    }
    Ok(axes)
}

/// The two given axes, or the last two when `None`.
pub(super) fn two_axes(ndim: usize, axes: Option<[usize; 2]>) -> Result<[usize; 2]> {
    match axes {
        Some(axes) => Ok(axes),
        None if ndim >= 2 => Ok([ndim - 2, ndim - 1]),
        None => Err(invalid(
            "a two-dimensional transform needs an array of two or more axes",
        )),
    }
}

/// One item per axis: `items` itself, or its single item for every axis.
pub(super) fn per_axis<T: Copy>(items: &[T], axes: usize, what: &str) -> Result<Vec<T>> {
    match items {
        [item] => Ok(vec![*item; axes]),
        _ if items.len() == axes => Ok(items.to_vec()),
        _ => Err(invalid(format!(
            "the number of {what} must be one or the number of transformed axes"
        ))),
    }
}

/// Lists all index combinations for the axis sizes in `bases`. The last index changes fastest.
pub(super) fn counters(bases: &[usize]) -> Vec<Vec<usize>> {
    let mut counters = vec![Vec::new()];
    for base in bases {
        counters = counters
            .iter()
            .flat_map(|counter| {
                (0..*base).map(move |digit| {
                    let mut counter = counter.clone();
                    counter.push(digit);
                    counter
                })
            })
            .collect();
    }
    counters
}

/// The band length of one step on `size` samples.
pub(super) fn coefficient_len(size: usize, step: &AxisStep) -> usize {
    if step.mode == DwtMode::Periodization {
        size.div_ceil(2)
    } else {
        (size + step.bank[0].len() - 1) / 2
    }
}

/// The filters and the extension mode of one transformed axis.
pub(super) struct AxisStep {
    /// The axis the step runs along.
    pub axis: usize,
    /// Low-pass and high-pass filters for decomposition, then the pair for reconstruction.
    pub bank: [Vec<f64>; 4],
    /// The extension mode.
    pub mode: DwtMode,
}

/// The steps of a transform over `axes`, in the order of `axes`.
pub(super) fn axis_steps(
    axes: &[usize],
    wavelets: &[DwtWavelet],
    modes: &[DwtMode],
) -> Result<Vec<AxisStep>> {
    let wavelets = per_axis(wavelets, axes.len(), "wavelets")?;
    let modes = per_axis(modes, axes.len(), "modes")?;
    axes.iter()
        .zip(wavelets)
        .zip(modes)
        .map(|((axis, wavelet), mode)| {
            Ok(AxisStep {
                axis: *axis,
                bank: wavelet.filter_bank()?,
                mode,
            })
        })
        .collect()
}
