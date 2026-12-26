// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Wavelet packets of arrays: every node of a level, and the reconstruction from
//! a level.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::multidim::{NdBands, analyze_steps, synthesize_steps};
use super::nd::{NdArray, axis_steps, coefficient_len, counters, resolve_axes, two_axes};
use super::{DwtMode, DwtWavelet, PacketOrder, wavelet_packet_paths};
use crate::Result;
use dsplib_core::invalid;

/// One node of a wavelet packet tree over an array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct WaveletPacketNodeNd {
    /// The path from the root. An n-dimensional level adds one `a` or `d` per
    /// transformed axis. A two-dimensional level adds one of `a`, `h`, `v`, `d`.
    pub path: String,
    /// The node's coefficients.
    pub data: NdArray,
}

/// The two-dimensional letter of each n-dimensional part, in natural node order.
const PARTS_2D: [(char, &str); 4] = [('a', "aa"), ('h', "da"), ('v', "ad"), ('d', "dd")];

/// The paths of a level of a transform over `axes` axes, in natural order: `a`
/// before `d`.
#[must_use]
pub fn wavelet_packet_paths_nd(level: usize, axes: usize) -> Vec<String> {
    if level == 0 {
        return Vec::new();
    }
    counters(&vec![2; level * axes])
        .iter()
        .map(|path| {
            path.iter()
                .map(|d| if *d == 0 { 'a' } else { 'd' })
                .collect()
        })
        .collect()
}

/// The paths of a two-dimensional level in `order`.
///
/// Frequency order lists a grid row by row with `2^level` paths per row. Rows follow the first
/// axis and columns the second, from the lowest frequency band to the highest.
#[must_use]
pub fn wavelet_packet_paths_2d(level: usize, order: PacketOrder) -> Vec<String> {
    if level == 0 {
        return Vec::new();
    }
    match order {
        PacketOrder::Natural => counters(&vec![4; level])
            .iter()
            .map(|path| path.iter().map(|part| PARTS_2D[*part].0).collect())
            .collect(),
        PacketOrder::Frequency => {
            let gray = wavelet_packet_paths(level, PacketOrder::Frequency);
            let letter = |row: char, column: char| match (row, column) {
                ('a', 'a') => 'a',
                ('d', 'a') => 'h',
                ('a', _) => 'v',
                _ => 'd',
            };
            gray.iter()
                .flat_map(|row| {
                    gray.iter().map(move |column| {
                        row.chars()
                            .zip(column.chars())
                            .map(|(row, column)| letter(row, column))
                            .collect()
                    })
                })
                .collect()
        }
    }
}

/// A two-dimensional path in n-dimensional letters, or the reverse.
fn translate(path: &str, to_2d: bool) -> Result<String> {
    let unknown = || invalid(format!("`{path}` is not a wavelet packet path"));
    if to_2d {
        let letters: Vec<char> = path.chars().collect();
        letters
            .chunks(2)
            .map(|pair| {
                let part: String = pair.iter().collect();
                PARTS_2D
                    .iter()
                    .find(|(_, long)| *long == part)
                    .map(|(short, _)| *short)
                    .ok_or_else(unknown)
            })
            .collect()
    } else {
        path.chars()
            .map(|letter| {
                PARTS_2D
                    .iter()
                    .find(|(short, _)| *short == letter)
                    .map(|(_, long)| *long)
                    .ok_or_else(unknown)
            })
            .collect()
    }
}

/// Computes the nodes of one level of the wavelet packet tree of an array.
///
/// `None` takes the wavelet's maximum level for the shortest transformed axis. A deeper
/// level is rejected. Matches `get_level` of PyWavelets' `WaveletPacketND`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when an axis is repeated or past the
/// last, when there is no axis, when the level is zero or above the maximum,
/// when `modes` does not fit the axes, when the wavelet order is outside its
/// family's range, or on the mode's own limits.
pub fn wavelet_packet_level_nd(
    data: &NdArray,
    wavelet: DwtWavelet,
    modes: &[DwtMode],
    axes: Option<&[usize]>,
    level: Option<usize>,
) -> Result<Vec<WaveletPacketNodeNd>> {
    let axes = resolve_axes(data.ndim(), axes, true)?;
    let steps = axis_steps(&axes, &[wavelet], modes)?;
    let shortest = axes
        .iter()
        .map(|axis| data.shape()[*axis])
        .min()
        .ok_or_else(|| invalid("a wavelet packet needs an axis to transform"))?;
    let deepest = wavelet.max_level(shortest)?;
    let level = level.unwrap_or(deepest);
    if level == 0 || level > deepest {
        return Err(invalid(format!(
            "a packet level must be from 1 to the maximum level {deepest}, not {level}"
        )));
    }
    let mut nodes = vec![WaveletPacketNodeNd {
        path: String::new(),
        data: data.clone(),
    }];
    for _ in 0..level {
        let mut next = Vec::with_capacity(nodes.len() << axes.len());
        for node in &nodes {
            for (key, band) in analyze_steps(&node.data, &steps)? {
                next.push(WaveletPacketNodeNd {
                    path: format!("{}{key}", node.path),
                    data: band,
                });
            }
        }
        nodes = next;
    }
    Ok(nodes)
}

/// Rebuilds the array of `shape` from every node of one level, in any order.
///
/// Each rebuilt node is cut to the size it had on the way down. Follows
/// `reconstruct` of PyWavelets' `WaveletPacketND`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the nodes are not the complete
/// set of one level, when their shapes do not fit the wavelet or `shape`, when
/// an axis is repeated or past the last, when `modes` does not fit the axes,
/// or when the wavelet order is outside its family's range.
pub fn wavelet_packet_reconstruct_nd(
    nodes: &[WaveletPacketNodeNd],
    wavelet: DwtWavelet,
    modes: &[DwtMode],
    axes: Option<&[usize]>,
    shape: &[usize],
) -> Result<NdArray> {
    let incomplete = || invalid("reconstruction needs every node of one level");
    let axes = resolve_axes(shape.len(), axes, true)?;
    let steps = axis_steps(&axes, &[wavelet], modes)?;
    let letters = axes.len();
    let length = nodes.first().map_or(0, |node| node.path.len());
    if letters == 0
        || length == 0
        || !length.is_multiple_of(letters)
        || length >= usize::BITS as usize
        || nodes.len() != 1 << length
    {
        return Err(incomplete());
    }
    if shape.contains(&0) || shape.iter().any(|&size| size > isize::MAX as usize) {
        return Err(invalid("the packet shape has an invalid axis length"));
    }
    let level = length / letters;
    // Trim each reconstructed node to its shape during decomposition.
    let mut shapes = vec![shape.to_vec()];
    for depth in 0..level {
        let mut next = shapes[depth].clone();
        for step in &steps {
            next[step.axis] = coefficient_len(next[step.axis], step);
        }
        shapes.push(next);
    }
    let mut current: BTreeMap<&str, NdArray> = BTreeMap::new();
    for node in nodes {
        if node.path.len() != length || !node.path.is_ascii() {
            return Err(incomplete());
        }
        if node.data.shape() != shapes[level] {
            return Err(invalid(
                "the packet node shape does not fit the requested array",
            ));
        }
        if current.insert(&node.path, node.data.clone()).is_some() {
            return Err(incomplete());
        }
    }
    for depth in (0..level).rev() {
        let split = depth * letters;
        let mut families: BTreeMap<&str, NdBands> = BTreeMap::new();
        for (path, data) in current {
            families
                .entry(&path[..split])
                .or_default()
                .insert(path[split..split + letters].to_owned(), data);
        }
        let mut parents = BTreeMap::new();
        for (path, bands) in families {
            if bands.len() != 1 << letters {
                return Err(incomplete());
            }
            let parent = synthesize_steps(&bands, &steps)?;
            if parent
                .shape()
                .iter()
                .zip(&shapes[depth])
                .any(|(got, want)| got < want)
            {
                return Err(invalid(
                    "the nodes are smaller than a level of this shape holds",
                ));
            }
            parents.insert(path, parent.leading(&shapes[depth]));
        }
        current = parents;
    }
    current.remove("").ok_or_else(incomplete)
}

/// Computes one level of the two-dimensional packet tree, in [`wavelet_packet_paths_2d`] order.
///
/// `None` axes are the last two. The level and the mode follow [`wavelet_packet_level_nd`].
/// Matches `get_level` of PyWavelets' `WaveletPacket2D`.
///
/// # Errors
///
/// The errors of [`wavelet_packet_level_nd`], and
/// [`crate::DspError::Invalid`] when the array has one axis and `axes` is
/// `None`.
pub fn wavelet_packet_level_2d(
    data: &NdArray,
    wavelet: DwtWavelet,
    modes: &[DwtMode],
    axes: Option<[usize; 2]>,
    level: Option<usize>,
    order: PacketOrder,
) -> Result<Vec<WaveletPacketNodeNd>> {
    let axes = two_axes(data.ndim(), axes)?;
    let mut nodes = BTreeMap::new();
    for node in wavelet_packet_level_nd(data, wavelet, modes, Some(&axes), level)? {
        nodes.insert(translate(&node.path, true)?, node.data);
    }
    let level = nodes.keys().next().map_or(0, String::len);
    wavelet_packet_paths_2d(level, order)
        .into_iter()
        .map(|path| {
            let data = nodes
                .remove(&path)
                .ok_or_else(|| invalid("a packet path is missing"))?;
            Ok(WaveletPacketNodeNd { path, data })
        })
        .collect()
}

/// Rebuilds the array of `shape` from every node of one two-dimensional level.
/// The nodes may come in any order.
///
/// Follows `reconstruct` of PyWavelets' `WaveletPacket2D`.
///
/// # Errors
///
/// The errors of [`wavelet_packet_reconstruct_nd`], and
/// [`crate::DspError::Invalid`] when a path holds a letter other than `a`,
/// `h`, `v` and `d`.
pub fn wavelet_packet_reconstruct_2d(
    nodes: &[WaveletPacketNodeNd],
    wavelet: DwtWavelet,
    modes: &[DwtMode],
    axes: Option<[usize; 2]>,
    shape: &[usize],
) -> Result<NdArray> {
    let axes = two_axes(shape.len(), axes)?;
    let nodes: Vec<WaveletPacketNodeNd> = nodes
        .iter()
        .map(|node| {
            Ok(WaveletPacketNodeNd {
                path: translate(&node.path, false)?,
                data: node.data.clone(),
            })
        })
        .collect::<Result<_>>()?;
    wavelet_packet_reconstruct_nd(&nodes, wavelet, modes, Some(&axes), shape)
}
