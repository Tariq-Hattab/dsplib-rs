// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The binding to Infomap 2.16.1.

use std::ffi::c_char;

use super::{InfomapOptions, InfomapPartition};
use crate::graph::UndirectedGraph;
use crate::{DspError, Result};
use dsplib_core::invalid;

unsafe extern "C" {
    fn dsplib_infomap(
        nodes: usize,
        offsets: *const usize,
        neighbors: *const u32,
        weights: *const f32,
        seed: u32,
        trials: u32,
        core_loop_limit: u32,
        core_loop_threshold: f64,
        tune_iteration_limit: u32,
        tune_relative_threshold: f64,
        labels: *mut u32,
        lengths: *mut f64,
        best: *mut f64,
        one_level: *mut f64,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}

/// Runs [`infomap`](super::infomap) with `seed`, `trials` and the default search settings.
///
/// Module IDs start at zero. Each isolated node receives its own ID after the connected modules.
/// Only nodes with edges enter the search.
///
/// # Errors
///
/// Returns an error for an invalid trial count or an incomplete partition.
pub fn infomap_two_level(
    graph: &UndirectedGraph,
    seed: u32,
    trials: usize,
) -> Result<InfomapPartition> {
    super::infomap(
        graph,
        &InfomapOptions {
            seed,
            trials,
            ..InfomapOptions::default()
        },
    )
}

pub(super) fn run(graph: &UndirectedGraph, options: &InfomapOptions) -> Result<InfomapPartition> {
    let trials = options.trials;
    let core_limit = u32::try_from(options.core_loop_limit)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("Infomap core loop limit must be between 1 and u32::MAX"))?;
    let tune_limit = u32::try_from(options.tune_iteration_limit)
        .map_err(|_| invalid("Infomap tuning limit exceeds u32::MAX"))?;
    for (name, value) in [
        ("core loop threshold", options.core_loop_threshold),
        ("relative tuning threshold", options.tune_relative_threshold),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(invalid(format!(
                "Infomap {name} must be finite and nonnegative"
            )));
        }
    }
    let count = u32::try_from(trials)
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("Infomap needs from 1 to u32::MAX trials"))?;
    let n = graph.node_count();
    let mut lengths = Vec::new();
    lengths
        .try_reserve_exact(trials)
        .map_err(|_| invalid("Cannot allocate Infomap trial results"))?;
    lengths.resize(trials, 0.0_f64);
    if graph.entry_count() == 0 {
        return Ok(InfomapPartition {
            modules: (0..n as u32).collect(),
            module_count: n,
            codelength: 0.0,
            partition_codelength: 0.0,
            one_level_codelength: 0.0,
            trial_codelengths: lengths,
        });
    }
    let (offsets, neighbors, weights) = graph.as_csr();
    let mut modules = vec![u32::MAX; n];
    let mut error = [0u8; 512];
    let mut best = 0.0;
    let mut one = 0.0;
    // SAFETY: The graph holds validated CSR slices. Outputs hold n labels and
    // one length per trial. The synchronous call retains no pointers.
    let status = unsafe {
        dsplib_infomap(
            n,
            offsets.as_ptr(),
            neighbors.as_ptr(),
            weights.as_ptr(),
            options.seed,
            count,
            core_limit,
            options.core_loop_threshold,
            tune_limit,
            options.tune_relative_threshold,
            modules.as_mut_ptr(),
            lengths.as_mut_ptr(),
            &mut best,
            &mut one,
            error.as_mut_ptr().cast(),
            error.len(),
        )
    };
    if status != 0 {
        let message = String::from_utf8_lossy(error.split(|&x| x == 0).next().unwrap_or_default());
        return Err(DspError::Kernel(format!("Infomap: {message}")));
    }
    if !best.is_finite() || !one.is_finite() || !lengths.iter().all(|x| x.is_finite()) {
        return Err(DspError::NonFinite("Infomap codelength"));
    }
    let mut next = modules
        .iter()
        .copied()
        .filter(|&x| x != u32::MAX)
        .max()
        .map_or(0, |x| x + 1);
    for (i, label) in modules.iter_mut().enumerate() {
        if *label == u32::MAX {
            if offsets[i] != offsets[i + 1] || next as usize >= n {
                return Err(DspError::Kernel(format!("Infomap omitted node {i}")));
            }
            *label = next;
            next += 1;
        }
    }
    Ok(InfomapPartition {
        modules,
        module_count: next as usize,
        codelength: lengths.iter().copied().fold(f64::INFINITY, f64::min),
        partition_codelength: best,
        one_level_codelength: one,
        trial_codelengths: lengths,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_triangles_and_an_isolated_node() {
        let edges = [
            (0, 1, 1.),
            (1, 2, 1.),
            (2, 0, 1.),
            (3, 4, 1.),
            (4, 5, 1.),
            (5, 3, 1.),
            (2, 3, 0.5),
        ];
        let graph = UndirectedGraph::from_edges(7, &edges).unwrap();
        let fit = infomap_two_level(&graph, 42, 2).unwrap();
        assert_eq!(fit.trial_codelengths.len(), 2);
        assert_eq!(fit.module_count, 3);
        assert!(fit.modules[..3].iter().all(|m| *m == fit.modules[0]));
        assert!(fit.modules[3..6].iter().all(|m| *m == fit.modules[3]));
        assert_ne!(fit.modules[0], fit.modules[3]);
        assert_eq!(fit.modules[6], 2);
        assert!((fit.codelength - 2.053_332_956_489_973).abs() < 1e-12);
        assert_eq!(fit, infomap_two_level(&graph, 42, 2).unwrap());
    }

    #[test]
    fn edgeless_graph_and_invalid_trials() {
        let graph = UndirectedGraph::from_edges(3, &[]).unwrap();
        assert_eq!(infomap_two_level(&graph, 0, 1).unwrap().modules, [0, 1, 2]);
        assert!(infomap_two_level(&graph, 0, 0).is_err());
    }
}
