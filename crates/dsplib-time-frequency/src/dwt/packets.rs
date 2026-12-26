// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! One-dimensional wavelet packets: every node of a level, in natural or
//! frequency order, and the reconstruction from a level.

use serde::{Deserialize, Serialize};

use super::{DwtMode, DwtWavelet, analyze, synthesize_in};
use crate::Result;
use dsplib_core::invalid;

/// The order of a level's nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PacketOrder {
    /// By path, `a` before `d`. The default.
    #[default]
    Natural,
    /// By frequency band, lowest first.
    Frequency,
}

/// One node of a wavelet packet tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct WaveletPacketNode {
    /// The path from the root: `a` for approximation, `d` for detail, one letter per level.
    pub path: String,
    /// The node's coefficients.
    pub data: Vec<f64>,
}

/// The paths of a level in `order`.
#[must_use]
pub fn wavelet_packet_paths(level: usize, order: PacketOrder) -> Vec<String> {
    let mut paths = vec![String::new()];
    for _ in 0..level {
        paths = match order {
            PacketOrder::Natural => paths
                .iter()
                .flat_map(|path| [format!("{path}a"), format!("{path}d")])
                .collect(),
            // Gray code order: the second half mirrors the first.
            PacketOrder::Frequency => paths
                .iter()
                .map(|path| format!("a{path}"))
                .chain(paths.iter().rev().map(|path| format!("d{path}")))
                .collect(),
        };
    }
    if level == 0 {
        paths.clear();
    }
    paths
}

/// Computes the nodes of one level of the wavelet packet tree of a signal.
///
/// `None` takes the wavelet's maximum level for the signal. A deeper level is
/// rejected. Matches `get_level` of PyWavelets' `WaveletPacket`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the signal is empty, when the
/// level is zero or above the maximum, when the wavelet order is outside its
/// family's range, or on the mode's own limits.
pub fn wavelet_packet_level(
    signal: &[f64],
    wavelet: DwtWavelet,
    mode: DwtMode,
    level: Option<usize>,
    order: PacketOrder,
) -> Result<Vec<WaveletPacketNode>> {
    if signal.is_empty() {
        return Err(invalid("a wavelet transform needs at least one sample"));
    }
    let deepest = wavelet.max_level(signal.len())?;
    let level = level.unwrap_or(deepest);
    if level == 0 || level > deepest {
        return Err(invalid(format!(
            "a packet level must be from 1 to the maximum level {deepest}, not {level}"
        )));
    }
    let [low, high, _, _] = wavelet.filter_bank()?;
    let mut nodes = vec![WaveletPacketNode {
        path: String::new(),
        data: signal.to_vec(),
    }];
    for _ in 0..level {
        let mut next = Vec::with_capacity(nodes.len() * 2);
        for node in &nodes {
            let (approximation, detail) = analyze(&node.data, &low, &high, mode)?;
            next.push(WaveletPacketNode {
                path: format!("{}a", node.path),
                data: approximation,
            });
            next.push(WaveletPacketNode {
                path: format!("{}d", node.path),
                data: detail,
            });
        }
        nodes = next;
    }
    if order == PacketOrder::Frequency {
        let mut ordered = Vec::with_capacity(nodes.len());
        for path in wavelet_packet_paths(level, order) {
            let at = nodes
                .iter()
                .position(|node| node.path == path)
                .ok_or_else(|| invalid("a packet path is missing"))?;
            ordered.push(nodes.swap_remove(at));
        }
        nodes = ordered;
    }
    Ok(nodes)
}

/// Rebuilds the signal of `samples` samples from every node of one level. The
/// nodes may come in any order.
///
/// Matches `reconstruct` of PyWavelets' `WaveletPacket`.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the nodes are not the complete
/// set of one level, when their lengths do not fit the wavelet, or when the
/// wavelet order is outside its family's range.
pub fn wavelet_packet_reconstruct(
    nodes: &[WaveletPacketNode],
    wavelet: DwtWavelet,
    mode: DwtMode,
    samples: usize,
) -> Result<Vec<f64>> {
    let level = nodes.first().map_or(0, |node| node.path.len());
    if level == 0 || level >= usize::BITS as usize || nodes.len() != 1_usize << level {
        return Err(invalid("reconstruction needs every node of one level"));
    }
    if samples == 0 || samples > isize::MAX as usize {
        return Err(invalid("the packet signal has an invalid length"));
    }
    let [low, _, rec_low, rec_high] = wavelet.filter_bank()?;
    // Trim each reconstructed node to its length during decomposition.
    let mut lengths = vec![samples];
    for depth in 0..level {
        let length = if mode == DwtMode::Periodization {
            lengths[depth].div_ceil(2)
        } else {
            (lengths[depth] + low.len() - 1) / 2
        };
        lengths.push(length);
    }
    if nodes.iter().any(|node| node.data.len() != lengths[level]) {
        return Err(invalid(
            "the packet node length does not fit the requested signal",
        ));
    }
    let mut current: Vec<Vec<f64>> = Vec::with_capacity(nodes.len());
    for path in wavelet_packet_paths(level, PacketOrder::Natural) {
        let node = nodes
            .iter()
            .find(|node| node.path == path)
            .ok_or_else(|| invalid(format!("the level has no node `{path}`")))?;
        current.push(node.data.clone());
    }
    for depth in (0..level).rev() {
        let mut parents = Vec::with_capacity(current.len() / 2);
        for pair in current.as_chunks::<2>().0 {
            let mut parent = synthesize_in(&pair[0], &pair[1], &rec_low, &rec_high, mode)?;
            parent.truncate(lengths[depth]);
            parents.push(parent);
        }
        current = parents;
    }
    current
        .pop()
        .ok_or_else(|| invalid("reconstruction needs every node of one level"))
}
