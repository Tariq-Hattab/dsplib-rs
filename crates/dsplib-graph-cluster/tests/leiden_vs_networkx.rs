// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Checks modularity and two-block fits against NetworkX 3.5 on Zachary karate subgraphs.
//! The script `crates/dsplib-graph-cluster/scripts/make_reference_karate_partitions.py`
//! lists every partition.

use serde::Deserialize;

use dsplib_graph_cluster::{UndirectedGraph, degree_corrected_sbm, leiden};

#[test]
fn weighted_clique_modularity_matches_reference() {
    let mut edges = Vec::new();
    for j in 0..3 {
        for a in 6 * j..6 * (j + 1) {
            for b in 6 * j..a {
                edges.push((a, b, (1 + (a + b) % 4) as f32));
            }
        }
        edges.push((6 * j + 5, 6 * ((j + 1) % 3), 0.25));
    }
    let graph = UndirectedGraph::from_edges(18, &edges).unwrap();
    let fit = leiden(&graph, 1., 42).unwrap();
    let expected: Vec<u32> = (0..18).map(|i| i / 6).collect();
    assert!(same_partition(&fit.modules, &expected));
    assert!((fit.modularity - 0.660_130_718_954_248_5).abs() < 1e-12);
}

#[derive(Deserialize)]
struct Case {
    nodes: Vec<u32>,
    edges: Vec<(u32, u32, f32)>,
    resolution: f64,
    modularity: f64,
    partitions: Vec<Vec<u32>>,
    sbm_local: Vec<LocalFit>,
    sbm_optima: Vec<Vec<u32>>,
}

#[derive(Deserialize)]
struct LocalFit {
    labels: Vec<u32>,
    log_likelihood: f64,
}

fn cases() -> Vec<Case> {
    let cases: Vec<Case> = serde_json::from_str(include_str!(
        "data/karate_partitions_reference_networkx.json"
    ))
    .unwrap();
    assert_eq!(cases.len(), 2);
    cases
}

fn same_partition(a: &[u32], b: &[u32]) -> bool {
    a.len() == b.len() && (0..a.len()).all(|i| (0..i).all(|j| (a[i] == a[j]) == (b[i] == b[j])))
}

// Sum each community's internal edge fraction minus its null expectation
// directly from the original undirected edges, before any graph aggregation.
fn modularity(case: &Case, labels: &[u32]) -> f64 {
    let total: f64 = case.edges.iter().map(|e| f64::from(e.2)).sum();
    let mut volume = vec![0.0; labels.len()];
    let mut internal = 0.0;
    for &(i, j, w) in &case.edges {
        let (a, b) = (labels[i as usize] as usize, labels[j as usize] as usize);
        volume[a] += f64::from(w);
        volume[b] += f64::from(w);
        if a == b {
            internal += f64::from(w);
        }
    }
    let null: f64 = volume.iter().map(|v| (v / (2.0 * total)).powi(2)).sum();
    internal / total - case.resolution * null
}

#[test]
fn leiden_reaches_the_best_exhaustive_modularity() {
    for case in cases() {
        let graph = UndirectedGraph::from_edges(case.nodes.len(), &case.edges).unwrap();
        let mut reached_best = false;
        for seed in 0..64 {
            let fit = leiden(&graph, case.resolution, seed).unwrap();
            assert_eq!(fit.modules.len(), case.nodes.len());
            let score = modularity(&case, &fit.modules);
            assert!((score - fit.modularity).abs() < 1e-12);
            assert!(score <= case.modularity + 1e-12);
            let mut candidate = fit.modules.clone();
            for node in 0..candidate.len() {
                for group in 0..candidate.len() as u32 {
                    candidate[node] = group;
                    assert!(
                        modularity(&case, &candidate) <= score + 1e-12,
                        "Seed {seed} leaves a profitable move from node {node} to group {group}"
                    );
                }
                candidate[node] = fit.modules[node];
            }
            if case
                .partitions
                .iter()
                .any(|p| same_partition(p, &fit.modules))
            {
                assert!((score - case.modularity).abs() < 1e-12);
                reached_best = true;
            }
        }
        assert!(reached_best, "no optimal fit on {:?}", case.nodes);
    }
}

// Recompute the unweighted profile from observed edge counts. The reference
// compares rational likelihoods exactly before converting them to log scores.
fn profile(case: &Case, labels: &[u32]) -> f64 {
    let mut counts = [[0.0_f64; 2]; 2];
    for &(i, j, _) in &case.edges {
        let (a, b) = (labels[i as usize] as usize, labels[j as usize] as usize);
        counts[a][b] += 1.0;
        counts[b][a] += 1.0;
    }
    let volume = counts.map(|row| row[0] + row[1]);
    let mut score = 0.0;
    for (i, row) in counts.iter().enumerate() {
        for (j, &m) in row.iter().enumerate() {
            if m > 0.0 {
                score += 0.5 * m * (m / (volume[i] * volume[j])).ln();
            }
        }
    }
    score
}

#[test]
fn sbm_against_exhaustive_profile_likelihood() {
    for case in cases() {
        let graph = UndirectedGraph::from_edges(case.nodes.len(), &case.edges).unwrap();
        for seed in 0..64 {
            let labels = degree_corrected_sbm(&graph, 2, seed).unwrap();
            let local = case
                .sbm_local
                .iter()
                .find(|fit| same_partition(&labels, &fit.labels))
                .unwrap_or_else(|| panic!("seed {seed} is not locally optimal: {labels:?}"));
            assert!((profile(&case, &labels) - local.log_likelihood).abs() < 1e-12);
            assert!(
                case.sbm_optima.iter().any(|p| same_partition(&labels, p)),
                "seed {seed} misses the best fit on {:?}",
                case.nodes
            );
        }
    }
}
