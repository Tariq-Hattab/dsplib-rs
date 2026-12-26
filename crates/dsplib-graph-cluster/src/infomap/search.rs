// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The settings, the result and the entry point of an Infomap search.

use serde::{Deserialize, Serialize};

use super::two_level;
use crate::Result;
use crate::graph::UndirectedGraph;

/// Settings for [`infomap`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct InfomapOptions {
    /// Number of trials, from 1 to `u32::MAX`. The default is one trial.
    /// Infomap keeps the partition with the shortest codelength.
    pub trials: usize,
    /// Random seed for the optimizer. The default is zero.
    pub seed: u32,
    /// Maximum number of passes per level, from 1 to `u32::MAX`. The default is 10.
    pub core_loop_limit: usize,
    /// Minimum improvement in bits for a single node move. The default is `1e-16`.
    pub core_loop_threshold: f64,
    /// Maximum tuning iterations, up to `u32::MAX`. The default of zero leaves the count unlimited.
    pub tune_iteration_limit: usize,
    /// Minimum relative improvement for another tuning iteration. The default is `1e-5`.
    pub tune_relative_threshold: f64,
}

impl Default for InfomapOptions {
    fn default() -> Self {
        Self {
            trials: 1,
            seed: 0,
            core_loop_limit: 10,
            core_loop_threshold: 1e-16,
            tune_iteration_limit: 0,
            tune_relative_threshold: 1e-5,
        }
    }
}

/// Two-level Infomap partition.
#[derive(Clone, Debug, PartialEq)]
pub struct InfomapPartition {
    /// Zero-based module IDs in node order. Isolated nodes follow the connected modules.
    pub modules: Vec<u32>,
    /// The number of modules.
    pub module_count: usize,
    /// The shortest codelength of all trials, in bits.
    pub codelength: f64,
    /// Codelength of the returned partition in bits. Infomap can compute it again
    /// when it restores the best partition, so the value can differ from `codelength`.
    pub partition_codelength: f64,
    /// Entropy of the node visit rates in bits.
    pub one_level_codelength: f64,
    /// The codelength in bits of each trial, in trial order.
    pub trial_codelengths: Vec<f64>,
}

/// Runs Infomap 2.16.1 in two-level mode on a weighted undirected graph.
/// Each isolated node forms a separate module. Edgeless graphs have zero codelength.
///
/// # Method
///
/// The map equation counts the bits per step to name the next module and then
/// the node within it (Rosvall and Bergstrom, 2008, Eq. 1).
///
/// ```text
/// L = q H(Q) + sum_i (p_i + q_i) H(P_i)
/// ```
///
/// where:
///
/// - `L` is the mean codelength in bits per step. `H` is entropy in bits.
/// - `p_i` is the probability of visiting a node in module `i`.
/// - `q_i` is the probability of exiting module `i` on a step. Their sum is `q`.
/// - `Q` gives the distribution of destinations when a step changes module.
/// - `P_i` gives the distribution of node visits and exits in module `i`.
///
/// When the walk never changes module, the first term is zero.
///
/// # Errors
///
/// Returns an error for invalid search settings or an incomplete partition.
/// Trial and pass counts must be positive. Counts must fit in a `u32`.
/// Thresholds must be finite and nonnegative.
///
/// # Examples
///
/// Two triangles joined by one weak edge make two modules.
///
/// ```
/// use dsplib_graph_cluster::{InfomapOptions, UndirectedGraph, infomap};
///
/// let edges = [
///     (0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0),
///     (3, 4, 1.0), (4, 5, 1.0), (5, 3, 1.0),
///     (2, 3, 0.5),
/// ];
/// let graph = UndirectedGraph::from_edges(6, &edges)?;
/// let found = infomap(&graph, &InfomapOptions::default())?;
/// assert_eq!(found.module_count, 2);
/// assert!((found.codelength - 2.053_332_956_489_973).abs() < 1e-12);
/// # Ok::<(), dsplib_graph_cluster::DspError>(())
/// ```
pub fn infomap(graph: &UndirectedGraph, options: &InfomapOptions) -> Result<InfomapPartition> {
    two_level::run(graph, options)
}

#[cfg(test)]
mod tests {
    use super::{InfomapOptions, infomap};
    use crate::graph::UndirectedGraph;
    use crate::infomap::two_level::infomap_two_level;
    use dsplib_utils::random::MersenneTwister;

    /// Shannon entropy in bits of `weights` over their sum.
    fn entropy(weights: &[f64]) -> f64 {
        let total: f64 = weights.iter().sum();
        weights
            .iter()
            .filter(|&&w| w > 0.0)
            .map(|&w| -(w / total) * (w / total).log2())
            .sum()
    }

    fn two_triangles(self_loop: Option<f32>) -> UndirectedGraph {
        let mut edges = vec![
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 0, 1.0),
            (3, 4, 1.0),
            (4, 5, 1.0),
            (5, 3, 1.0),
            (2, 3, 0.5),
        ];
        if let Some(weight) = self_loop {
            edges.push((0, 0, weight));
        }
        UndirectedGraph::from_edges(6, &edges).unwrap()
    }

    #[test]
    fn two_triangles_codelength_is_the_map_equation_by_hand() {
        // Total strength 13. Each module has flow 6.5 / 13 and exit 0.5 / 13.
        // L = q H(Q) + sum over modules of (q_i + p_i) H(P_i) is equation 1 of
        // Rosvall and Bergstrom 2008.
        let graph = two_triangles(None);
        let fit = infomap(&graph, &InfomapOptions::default()).unwrap();
        let q = 0.5 / 13.0;
        let module_entropy = entropy(&[0.5, 2.0, 2.0, 2.5]);
        let by_hand = 2.0 * q * entropy(&[1.0, 1.0]) + 2.0 * (q + 0.5) * module_entropy;
        let found = fit.codelength;
        assert!((found - by_hand).abs() < 1e-14, "{found} against {by_hand}");
        // Infomap 2.16.1 reports 2.053332956489973 bits.
        assert!((found - 2.053_332_956_489_973).abs() < 1e-14);
        let one_module = fit.one_level_codelength;
        let one_level = entropy(&[2.0, 2.0, 2.5, 2.5, 2.0, 2.0]);
        assert!((one_module - one_level).abs() < 1e-14);
    }

    #[test]
    fn self_loop_adds_its_weight_once_and_never_exits() {
        // Node 0 has strength 3 and the total is 14. The self-loop stays
        // inside module 0 so both exits stay 0.5.
        let graph = two_triangles(Some(1.0));
        let fit = infomap(&graph, &InfomapOptions::default()).unwrap();
        let q = 0.5 / 14.0;
        let first = entropy(&[0.5, 3.0, 2.0, 2.5]);
        let second = entropy(&[0.5, 2.5, 2.0, 2.0]);
        let by_hand =
            2.0 * q * entropy(&[1.0, 1.0]) + (q + 7.5 / 14.0) * first + (q + 6.5 / 14.0) * second;
        let found = fit.codelength;
        assert!((found - by_hand).abs() < 1e-14, "{found} against {by_hand}");
        // Infomap 2.16.1 reports 2.0204968912716392 bits.
        assert!((found - 2.020_496_891_271_639_2).abs() < 1e-14);
    }

    /// A planted graph of `groups` groups of `size` nodes. An edge joins a
    /// pair with probability `inside` in a group and `between` across groups.
    fn planted(
        groups: usize,
        size: usize,
        inside: f64,
        between: f64,
        seed: u32,
    ) -> UndirectedGraph {
        let nodes = groups * size;
        let mut random = MersenneTwister::new(seed);
        let mut edges = Vec::new();
        for i in 0..nodes {
            for j in i + 1..nodes {
                let p = if i / size == j / size {
                    inside
                } else {
                    between
                };
                if random.random_sample() < p {
                    edges.push((i as u32, j as u32, 1.0));
                }
            }
        }
        UndirectedGraph::from_edges(nodes, &edges).unwrap()
    }

    #[test]
    fn tuning_shortens_the_codelength() {
        let graph = planted(8, 60, 0.14, 0.02, 1);
        let options = InfomapOptions {
            seed: 42,
            trials: 3,
            ..InfomapOptions::default()
        };
        let tuned = infomap(&graph, &options).unwrap();
        assert_eq!(tuned, infomap_two_level(&graph, 42, 3).unwrap());
        let first = infomap(
            &graph,
            &InfomapOptions {
                tune_iteration_limit: 1,
                ..options
            },
        )
        .unwrap();
        assert!(tuned.codelength < first.codelength);
    }

    #[test]
    fn rejects_invalid_search_settings() {
        let graph = two_triangles(None);
        let opts = InfomapOptions::default();
        for invalid in [
            InfomapOptions { trials: 0, ..opts },
            InfomapOptions {
                core_loop_limit: 0,
                ..opts
            },
            InfomapOptions {
                core_loop_threshold: f64::NAN,
                ..opts
            },
            InfomapOptions {
                tune_relative_threshold: f64::INFINITY,
                ..opts
            },
            InfomapOptions {
                tune_relative_threshold: -0.01,
                ..opts
            },
        ] {
            assert!(infomap(&graph, &invalid).is_err());
        }
    }

    /// Returns the result of `job`. Panics when `job` runs longer than ten seconds.
    fn within_ten_seconds<T: Send + 'static>(job: impl FnOnce() -> T + Send + 'static) -> T {
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || sender.send(job()));
        receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the search did not return in ten seconds")
    }

    #[test]
    fn a_graph_without_edges_keeps_every_node_alone() {
        let found = within_ten_seconds(|| {
            let graph = UndirectedGraph::from_edges(5, &[]).unwrap();
            infomap(&graph, &InfomapOptions::default())
        })
        .unwrap();
        assert_eq!(found.modules, [0, 1, 2, 3, 4]);
        assert_eq!(found.module_count, 5);
        assert_eq!(found.codelength, 0.0);
        assert_eq!(found.one_level_codelength, 0.0);
        assert_eq!(found.trial_codelengths, [0.0]);
    }

    #[test]
    fn a_graph_without_nodes_has_no_modules() {
        let found = within_ten_seconds(|| {
            let graph = UndirectedGraph::from_edges(0, &[]).unwrap();
            infomap(&graph, &InfomapOptions::default())
        })
        .unwrap();
        assert!(found.modules.is_empty());
        assert_eq!(found.module_count, 0);
        assert_eq!(found.codelength, 0.0);
    }

    #[test]
    fn a_zero_tune_threshold_stops_when_a_round_gains_nothing() {
        let found = within_ten_seconds(|| {
            let options = InfomapOptions {
                tune_relative_threshold: 0.0,
                ..InfomapOptions::default()
            };
            infomap(&two_triangles(None), &options)
        })
        .unwrap();
        assert_eq!(found.module_count, 2);
        assert!((found.codelength - 2.053_332_956_489_973).abs() < 1e-12);
    }
}
