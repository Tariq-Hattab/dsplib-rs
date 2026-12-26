// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Weighted modularity and deterministic partitions on fixed graphs.

use std::time::{Duration, Instant};

use serde::Deserialize;

use dsplib_graph_cluster::{UndirectedGraph, leiden};

#[derive(Deserialize)]
struct Graph {
    name: String,
    nodes: usize,
    #[serde(default)]
    edges: Vec<(u32, u32, f32)>,
}

fn graph(name: &str, isolates: usize) -> UndirectedGraph {
    #[derive(Deserialize)]
    struct Graphs {
        cases: Vec<Graph>,
    }
    let examples: Graphs =
        serde_json::from_slice(include_bytes!("data/infomap_reference.json")).unwrap();
    let data = examples
        .cases
        .into_iter()
        .find(|case| case.name == name)
        .unwrap();
    UndirectedGraph::from_edges(data.nodes + isolates, &data.edges).unwrap()
}

#[test]
fn weighted_karate_partition_matches_reference() {
    // leidenalg 0.12.0 and igraph 1.0.0. RBConfigurationVertexPartition
    // on sorted edges with one isolate and n_iterations=-1.
    let graph = graph("karate", 1);
    let fit = leiden(&graph, 1.25, 42).unwrap();
    let labels = [
        0, 0, 0, 0, 3, 3, 3, 0, 1, 1, 3, 0, 0, 0, 1, 1, 3, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2,
        1, 2, 1, 1, 4,
    ];
    assert_eq!(fit.modules.len(), labels.len());
    for i in 0..labels.len() {
        for j in 0..i {
            assert_eq!(fit.modules[i] == fit.modules[j], labels[i] == labels[j]);
        }
    }
    assert!((fit.modularity - 0.361_467_176_402_241_3).abs() < 1e-12);
}

#[test]
fn loop_weights_count_once_in_vertex_strength() {
    let graph = UndirectedGraph::from_edges(3, &[(0, 0, 2.), (1, 1, 4.), (0, 1, 1.)]).unwrap();
    let partition = leiden(&graph, 1.0, 42).unwrap();
    assert_eq!(partition.modules, [0, 1, 2]);
    let expected = 6. / 8. - (9. + 25.) / 64.;
    assert!((partition.modularity - expected).abs() < 1e-12);
}

#[test]
fn seeded_lfr_partition_is_repeatable() {
    let graph = graph("lfr-1000", 0);
    let expected = leiden(&graph, 1., 42).unwrap();
    assert_eq!(expected.modules.len(), graph.node_count());
    assert!(expected.modularity.is_finite());
    let mut times = [Duration::ZERO; 9];
    for elapsed in &mut times {
        let start = Instant::now();
        let fit = leiden(&graph, 1., 42).unwrap();
        *elapsed = start.elapsed();
        assert_eq!(fit.modules, expected.modules);
        assert_eq!(fit.modularity, expected.modularity);
    }
    times.sort_unstable();
    let backend = if cfg!(feature = "libleidenalg") {
        "libleidenalg"
    } else {
        "built-in"
    };
    eprintln!(
        "{backend} LFR-1000 median {:?} over {} fits, modularity {:.12}",
        times[times.len() / 2],
        times.len(),
        expected.modularity
    );
}
