// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Weighted Leiden partitions from libleidenalg.

use std::ffi::c_char;

use super::partition::{LeidenPartition, compact};
use crate::graph::UndirectedGraph;
use crate::{DspError, Result};
use dsplib_core::invalid;

unsafe extern "C" {
    fn dsplib_leiden(
        nodes: usize,
        offsets: *const usize,
        neighbors: *const u32,
        weights: *const f32,
        resolution: f64,
        seed: u32,
        labels: *mut u32,
        score: *mut f64,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}

/// Maximizes weighted modularity with the Leiden algorithm until convergence.
///
/// Self-loops count once toward node strength. Isolated nodes remain singletons.
///
/// # Errors
///
/// Returns an error for a nonpositive or nonfinite resolution or a failed fit.
pub fn leiden(graph: &UndirectedGraph, resolution: f64, seed: u32) -> Result<LeidenPartition> {
    if !(resolution.is_finite() && resolution > 0.) {
        return Err(invalid("Leiden resolution must be positive and finite"));
    }
    let n = graph.node_count();
    if graph.entry_count() == 0 {
        return Ok(LeidenPartition {
            modules: (0..n as u32).collect(),
            modularity: 0.0,
        });
    }
    let (offsets, neighbors, weights) = graph.as_csr();
    let mut modules = vec![u32::MAX; n];
    let mut modularity = 0.0;
    let mut error = [0u8; 512];
    // SAFETY: The validated CSR spans n rows. Outputs hold n labels, one
    // score and a bounded error message. The bridge retains no pointers.
    let status = unsafe {
        dsplib_leiden(
            n,
            offsets.as_ptr(),
            neighbors.as_ptr(),
            weights.as_ptr(),
            resolution,
            seed,
            modules.as_mut_ptr(),
            &mut modularity,
            error.as_mut_ptr().cast(),
            error.len(),
        )
    };
    if status != 0 {
        let message = String::from_utf8_lossy(error.split(|&x| x == 0).next().unwrap_or_default());
        return Err(DspError::Kernel(format!("Leiden: {message}")));
    }
    if !modularity.is_finite() {
        return Err(DspError::NonFinite("Leiden modularity"));
    }
    compact(&mut modules);
    Ok(LeidenPartition {
        modules,
        modularity,
    })
}
