// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The Leiden partition and the numbering of its communities, shared by both solvers.

/// The communities that [`leiden`](super::leiden) finds and their modularity.
#[derive(Debug, Clone)]
pub struct LeidenPartition {
    /// The zero-based community number of each node, in node order.
    pub modules: Vec<u32>,
    /// Fraction of edge weight within communities. Subtract the expected fraction under
    /// the configuration model after scaling that expectation by the resolution.
    pub modularity: f64,
}

/// Renumbers `labels` from zero in order of first appearance. Returns their count.
pub(super) fn compact(labels: &mut [u32]) -> usize {
    let mut keys = vec![u32::MAX; labels.len()];
    let mut count = 0;
    for label in labels {
        let id = &mut keys[*label as usize];
        if *id == u32::MAX {
            *id = count;
            count += 1;
        }
        *label = *id;
    }
    count as usize
}

#[cfg(test)]
mod tests {
    use crate::graph::UndirectedGraph;
    use crate::leiden::leiden;

    #[test]
    fn empty_edges_keep_singletons() {
        let g = UndirectedGraph::from_edges(3, &[]).unwrap();
        let result = leiden(&g, 1., 0).unwrap();
        assert_eq!(result.modules, [0, 1, 2]);
        assert_eq!(result.modularity, 0.);
    }

    #[test]
    fn triangles_and_an_isolate() {
        let g = UndirectedGraph::from_edges(
            7,
            &[
                (0, 1, 1.),
                (0, 2, 1.),
                (1, 2, 1.),
                (2, 3, 0.25),
                (3, 4, 1.),
                (3, 5, 1.),
                (4, 5, 1.),
            ],
        )
        .unwrap();
        let fit = leiden(&g, 1., 42).unwrap();
        assert_eq!(fit.modules, [0, 0, 0, 1, 1, 1, 2]);
        assert!((fit.modularity - 0.46).abs() < 1e-12);
        assert!(leiden(&g, f64::NAN, 42).is_err());
    }
}
