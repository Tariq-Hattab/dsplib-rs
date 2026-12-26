// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2020 V.A. Traag
// SPDX-FileCopyrightText: 2022 Andrew Robbins
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: GPL-3.0-or-later

//! The built-in Leiden solver, for builds without the `libleidenalg` feature.
//!
//! It visits the nodes, draws the random numbers and adds the weights in the order of
//! libleidenalg 0.13.0 with igraph 1.0.0, so both give the same communities.

use std::collections::VecDeque;

use super::partition::{LeidenPartition, compact};
use crate::Result;
use crate::graph::UndirectedGraph;
use dsplib_core::invalid;
use dsplib_utils::MersenneTwister;

/// A node moves only if the gain exceeds this threshold.
const MIN_GAIN: f64 = 10.0 * f64::EPSILON;

/// The graph of one level: the original nodes, or the merged groups of the level below.
trait Network {
    fn node_count(&self) -> usize;

    /// Number of original nodes represented by node `v`.
    fn size(&self, v: usize) -> usize;

    /// Each edge once as two nodes and a weight. A loop has half its weight in the graph.
    fn edges(&self) -> impl Iterator<Item = (usize, usize, f64)>;

    /// The neighbors of `v` in ascending order, with the weights of [`Self::edges`].
    /// A loop comes twice.
    fn neighbors(&self, v: usize) -> impl Iterator<Item = (usize, f64)>;
}

impl Network for UndirectedGraph {
    fn node_count(&self) -> usize {
        self.node_count()
    }

    fn size(&self, _: usize) -> usize {
        1
    }

    fn edges(&self) -> impl Iterator<Item = (usize, usize, f64)> {
        (0..self.node_count()).flat_map(move |i| {
            let (nodes, weights) = self.row(i);
            let upper = nodes.partition_point(|&j| (j as usize) < i);
            nodes[upper..]
                .iter()
                .zip(&weights[upper..])
                .map(move |(&j, &w)| {
                    let scale = if j as usize == i { 0.5 } else { 1.0 };
                    (i, j as usize, scale * f64::from(w))
                })
        })
    }

    fn neighbors(&self, v: usize) -> impl Iterator<Item = (usize, f64)> {
        let (nodes, weights) = self.row(v);
        nodes.iter().zip(weights).flat_map(move |(&u, &w)| {
            let (copies, scale) = if u as usize == v { (2, 0.5) } else { (1, 1.0) };
            std::iter::repeat_n((u as usize, scale * f64::from(w)), copies)
        })
    }
}

/// A graph whose nodes are groups of nodes. Two groups can share two edges.
struct Merged {
    sizes: Vec<usize>,
    edges: Vec<(u32, u32, f64)>,
    offsets: Vec<usize>,
    neighbors: Vec<(u32, f64)>,
}

impl Merged {
    /// Merges the nodes of each group and adds the weights of their edges.
    fn new<N: Network>(network: &N, groups: &Groups) -> Self {
        let count = groups.nodes.len();
        let mut members = vec![Vec::new(); count];
        for (v, &group) in groups.labels.iter().enumerate() {
            members[group as usize].push(v);
        }
        let mut edges = Vec::new();
        let mut links = Links::new(count);
        for (a, nodes) in members.iter().enumerate() {
            for &v in nodes {
                for (u, w) in network.neighbors(v).take_while(|&(u, _)| u <= v) {
                    let w = if u == v { 0.5 * w } else { w };
                    links.add(groups.labels[u] as usize, w);
                }
            }
            for &b in &links.groups {
                edges.push((a as u32, b as u32, links.weights[b]));
            }
            links.clear();
        }
        let mut rows = vec![Vec::new(); count];
        // Of two edges between the same groups, the later one comes first.
        for &(a, b, w) in edges.iter().rev() {
            rows[a as usize].push((b, w));
            rows[b as usize].push((a, w));
        }
        let mut offsets = vec![0];
        let mut neighbors = Vec::with_capacity(2 * edges.len());
        for mut row in rows {
            row.sort_by_key(|&(u, _)| u);
            neighbors.extend(row);
            offsets.push(neighbors.len());
        }
        Self {
            sizes: groups.sizes.clone(),
            edges,
            offsets,
            neighbors,
        }
    }
}

impl Network for Merged {
    fn node_count(&self) -> usize {
        self.sizes.len()
    }

    fn size(&self, v: usize) -> usize {
        self.sizes[v]
    }

    fn edges(&self) -> impl Iterator<Item = (usize, usize, f64)> {
        self.edges
            .iter()
            .map(|&(a, b, w)| (a as usize, b as usize, w))
    }

    fn neighbors(&self, v: usize) -> impl Iterator<Item = (usize, f64)> {
        self.neighbors[self.offsets[v]..self.offsets[v + 1]]
            .iter()
            .map(|&(u, w)| (u as usize, w))
    }
}

/// The weights between one node and the groups of its neighbors.
struct Links {
    weights: Vec<f64>,
    /// The groups with a weight, in the order of the neighbors.
    groups: Vec<usize>,
}

impl Links {
    fn new(count: usize) -> Self {
        Self {
            weights: vec![0.0; count],
            groups: Vec::new(),
        }
    }

    fn add(&mut self, group: usize, weight: f64) {
        if self.weights[group] == 0.0 {
            self.groups.push(group);
        }
        self.weights[group] += weight;
    }

    fn clear(&mut self) {
        for group in self.groups.drain(..) {
            self.weights[group] = 0.0;
        }
    }
}

/// A partition of the nodes of one level.
struct Groups {
    labels: Vec<u32>,
    /// The summed strengths of each group.
    volumes: Vec<f64>,
    /// Number of nodes at this level in each group.
    nodes: Vec<usize>,
    /// Number of original nodes in each group.
    sizes: Vec<usize>,
    /// The groups without nodes. The last one is filled first.
    empty: Vec<usize>,
}

impl Groups {
    /// Groups the nodes by labels that use every number from zero to the largest.
    fn new<N: Network>(network: &N, labels: Vec<u32>) -> Self {
        let count = labels.iter().max().map_or(0, |&label| label as usize + 1);
        let mut groups = Self {
            labels,
            volumes: vec![0.0; count],
            nodes: vec![0; count],
            sizes: vec![0; count],
            empty: Vec::new(),
        };
        for (v, &label) in groups.labels.iter().enumerate() {
            groups.nodes[label as usize] += 1;
            groups.sizes[label as usize] += network.size(v);
        }
        for (a, b, w) in network.edges() {
            groups.volumes[groups.labels[a] as usize] += w;
            groups.volumes[groups.labels[b] as usize] += w;
        }
        groups
    }

    /// Returns a group without nodes.
    fn empty_group(&mut self) -> usize {
        if self.empty.is_empty() {
            self.empty.push(self.nodes.len());
            self.volumes.push(0.0);
            self.nodes.push(0);
            self.sizes.push(0);
        }
        self.empty[self.empty.len() - 1]
    }

    fn move_node<N: Network>(&mut self, network: &N, v: usize, new: usize) {
        let old = self.labels[v] as usize;
        self.nodes[old] -= 1;
        self.sizes[old] -= network.size(v);
        if self.nodes[old] == 0 {
            self.empty.push(old);
        }
        if self.nodes[new] == 0 {
            self.empty.retain(|&group| group != new);
        }
        self.nodes[new] += 1;
        self.sizes[new] += network.size(v);
        for (_, w) in network.neighbors(v) {
            self.volumes[old] -= w;
            self.volumes[new] += w;
        }
        self.labels[v] = new as u32;
    }

    /// Drops the empty groups and numbers the others from the largest to the smallest.
    fn renumber(&mut self) {
        let mut order: Vec<usize> = (0..self.nodes.len())
            .filter(|&group| self.nodes[group] > 0)
            .collect();
        order.sort_by_key(|&group| std::cmp::Reverse((self.sizes[group], self.nodes[group])));
        let mut numbers = vec![0; self.nodes.len()];
        for (number, &group) in order.iter().enumerate() {
            numbers[group] = number as u32;
        }
        for label in &mut self.labels {
            *label = numbers[*label as usize];
        }
        self.volumes = order.iter().map(|&group| self.volumes[group]).collect();
        self.nodes = order.iter().map(|&group| self.nodes[group]).collect();
        self.sizes = order.iter().map(|&group| self.sizes[group]).collect();
        self.empty.clear();
    }
}

/// One level of the search with the values that every gain needs.
struct Level<'a, N> {
    network: &'a N,
    strengths: Vec<f64>,
    loops: Vec<f64>,
    /// Twice the summed edge weights.
    total: f64,
    resolution: f64,
}

impl<'a, N: Network> Level<'a, N> {
    fn new(network: &'a N, resolution: f64) -> Self {
        let mut strengths = vec![0.0; network.node_count()];
        let mut loops = strengths.clone();
        let mut total = 0.0;
        for (a, b, w) in network.edges() {
            total += w;
            strengths[a] += w;
            strengths[b] += w;
            if a == b {
                loops[a] = w;
            }
        }
        Self {
            network,
            strengths,
            loops,
            total: 2.0 * total,
            resolution,
        }
    }

    /// Adds the weights between `v` and the groups of its neighbors.
    fn link(&self, groups: &Groups, v: usize, links: &mut Links) {
        for (u, w) in self.network.neighbors(v) {
            let w = if u == v { 0.5 * w } else { w };
            links.add(groups.labels[u] as usize, w);
        }
    }

    /// The gain in modularity from moving `v` to the group `new`, times the total weight.
    fn gain(&self, groups: &Groups, links: &Links, v: usize, new: usize) -> f64 {
        let old = groups.labels[v] as usize;
        if new == old {
            return 0.0;
        }
        let strength = self.strengths[v];
        let expected = |volume: f64| self.resolution * strength * volume / self.total;
        let before = links.weights[old] - expected(groups.volumes[old]);
        let after = links.weights[new] + self.loops[v] - expected(groups.volumes[new] + strength);
        2.0 * (after - before)
    }

    /// Moves each queued node to the group with the largest gain above `MIN_GAIN`.
    /// Returns whether a node moved.
    fn move_nodes(&self, groups: &mut Groups, rng: &mut MersenneTwister) -> bool {
        let count = self.network.node_count();
        let mut queue = VecDeque::from(random_order(count, rng));
        let mut queued = vec![true; count];
        let mut links = Links::new(count);
        let mut any = false;
        while let Some(v) = queue.pop_front() {
            queued[v] = false;
            let old = groups.labels[v] as usize;
            self.link(groups, v, &mut links);
            let empty = (groups.nodes[old] > 1).then(|| groups.empty_group());
            let mut best = (old, MIN_GAIN);
            for &group in links.groups.iter().chain(&empty) {
                let gain = self.gain(groups, &links, v, group);
                if gain > best.1 {
                    best = (group, gain);
                }
            }
            links.clear();
            let new = best.0;
            if new == old {
                continue;
            }
            any = true;
            groups.move_node(self.network, v, new);
            for (u, _) in self.network.neighbors(v) {
                if !queued[u] && groups.labels[u] as usize != new {
                    queue.push_back(u);
                    queued[u] = true;
                }
            }
        }
        groups.renumber();
        any
    }

    /// Splits each group: every node starts alone and can join one random neighbor of
    /// its group when that does not lower the modularity.
    fn refine(&self, groups: &Groups, rng: &mut MersenneTwister) -> Groups {
        let count = self.network.node_count();
        let mut parts = Groups::new(self.network, (0..count as u32).collect());
        let mut links = Links::new(count);
        let mut choices = Vec::new();
        for v in random_order(count, rng) {
            if parts.nodes[parts.labels[v] as usize] != 1 {
                continue;
            }
            choices.clear();
            choices.extend(
                self.network
                    .neighbors(v)
                    .filter(|&(u, _)| groups.labels[u] == groups.labels[v])
                    .map(|(u, _)| parts.labels[u] as usize),
            );
            if choices.is_empty() || below(choices.len() + 1, rng) == 0 {
                continue;
            }
            let part = choices[below(choices.len(), rng)];
            self.link(&parts, v, &mut links);
            if part != parts.labels[v] as usize && self.gain(&parts, &links, v, part) >= 0.0 {
                parts.move_node(self.network, v, part);
            }
            links.clear();
        }
        parts.renumber();
        parts
    }

    /// Refines the groups and merges each part into one node. Returns the merged graph, the
    /// group of each merged node and the merged node of each node, or `None` when
    /// merging cannot help.
    fn merge(
        &self,
        groups: &Groups,
        rng: &mut MersenneTwister,
    ) -> Option<(Merged, Vec<u32>, Vec<u32>)> {
        let count = self.network.node_count();
        let parts = self.refine(groups, rng);
        if parts.nodes.len() == count || groups.nodes.len() == count {
            return None;
        }
        let mut labels = vec![0; parts.nodes.len()];
        for (&part, &group) in parts.labels.iter().zip(&groups.labels) {
            labels[part as usize] = group;
        }
        Some((Merged::new(self.network, &parts), labels, parts.labels))
    }
}

/// Draws a uniform integer below `count` by the multiplication method that igraph uses
/// (Lemire 2019).
fn below(count: usize, rng: &mut MersenneTwister) -> usize {
    let count = u32::try_from(count).expect("a 32-bit count");
    if count == 1 {
        return 0;
    }
    let threshold = count.wrapping_neg() % count;
    loop {
        let product = u64::from(rng.next_u32()) * u64::from(count);
        if product as u32 >= threshold {
            return (product >> 32) as usize;
        }
    }
}

/// Returns `0..count` in random order.
fn random_order(count: usize, rng: &mut MersenneTwister) -> Vec<usize> {
    let mut order: Vec<usize> = (0..count).collect();
    for i in (1..count).rev() {
        order.swap(i, below(i + 1, rng));
    }
    order
}

/// Improves the groups at every level, from the nodes to the largest merged groups.
/// Returns whether a node moved.
fn optimize(
    level: &Level<'_, UndirectedGraph>,
    groups: &mut Groups,
    rng: &mut MersenneTwister,
) -> bool {
    let mut any = level.move_nodes(groups, rng);
    let mut merged_node: Vec<u32> = (0..groups.labels.len() as u32).collect();
    let mut next = level.merge(groups, rng);
    let mut labels = None;
    while let Some((network, start, parts)) = next {
        for node in &mut merged_node {
            *node = parts[*node as usize];
        }
        let upper = Level::new(&network, level.resolution);
        let mut merged = Groups::new(&network, start);
        any |= upper.move_nodes(&mut merged, rng);
        next = upper.merge(&merged, rng);
        labels = Some(merged.labels);
    }
    if let Some(labels) = labels {
        let labels = merged_node.iter().map(|&node| labels[node as usize]);
        *groups = Groups::new(level.network, labels.collect());
    }
    groups.renumber();
    any
}

/// Compares the weight inside each group with the weight expected from its
/// node strengths. See Traag, Waltman and van Eck (2019), Eq. 1.
///
/// ```text
/// Q = sum_c [I_c / S - gamma (K_c / S)^2]
/// ```
///
/// where:
///
/// - `Q` is modularity and `gamma` is the resolution. Neither has units.
/// - `S` is the sum of all node strengths. The caller handles an edgeless graph.
/// - `K_c` is the sum of strengths in group `c`, in edge weight units.
/// - `I_c` counts internal edge weights twice and self-loop weights once.
fn modularity(level: &Level<'_, UndirectedGraph>, groups: &Groups) -> f64 {
    let inside: f64 = level
        .network
        .edges()
        .filter(|&(a, b, _)| groups.labels[a] == groups.labels[b])
        .map(|(_, _, w)| 2.0 * w)
        .sum();
    let expected: f64 = groups
        .volumes
        .iter()
        .map(|volume| (volume / level.total).powi(2))
        .sum();
    inside / level.total - level.resolution * expected
}

/// Maximizes weighted modularity with the Leiden algorithm until no node moves.
///
/// Self-loops count once toward node strength. Isolated nodes remain singletons.
///
/// # Errors
///
/// Returns an error when `resolution` is not finite and positive.
pub fn leiden(graph: &UndirectedGraph, resolution: f64, seed: u32) -> Result<LeidenPartition> {
    if !resolution.is_finite() || resolution <= 0. {
        return Err(invalid("Leiden resolution must be positive and finite"));
    }
    let labels = (0..graph.node_count() as u32).collect();
    if graph.entry_count() == 0 {
        return Ok(LeidenPartition {
            modules: labels,
            modularity: 0.,
        });
    }
    // igraph takes 4357 for the seed zero.
    let mut rng = MersenneTwister::new(if seed == 0 { 4357 } else { seed });
    let level = Level::new(graph, resolution);
    let mut groups = Groups::new(graph, labels);
    while optimize(&level, &mut groups, &mut rng) {}
    let modularity = modularity(&level, &groups);
    compact(&mut groups.labels);
    Ok(LeidenPartition {
        modules: groups.labels,
        modularity,
    })
}

#[cfg(all(test, feature = "libleidenalg"))]
mod tests {
    use super::leiden;
    use crate::graph::UndirectedGraph;
    use dsplib_utils::MersenneTwister;

    /// Random graphs with loops, weights of many sizes and isolated nodes.
    fn random_graph(nodes: u32, edges: usize, seed: u32) -> UndirectedGraph {
        let mut rng = MersenneTwister::new(seed);
        let edges: Vec<(u32, u32, f32)> = (0..edges)
            .map(|_| {
                let a = rng.interval(nodes - 1);
                let near = a / 8 * 8 + rng.interval(7);
                let b = if rng.random_sample() < 0.7 {
                    near.min(nodes - 1)
                } else {
                    rng.interval(nodes - 1)
                };
                let weight = if seed.is_multiple_of(2) {
                    1.0
                } else {
                    0.01 + rng.random_sample() as f32
                };
                (a, b, weight)
            })
            .collect();
        UndirectedGraph::from_edges(nodes as usize, &edges).unwrap()
    }

    #[test]
    fn matches_libleidenalg_on_random_graphs() {
        for (nodes, edges) in [(2, 3), (9, 12), (40, 90), (300, 900), (2_000, 9_000)] {
            for seed in 0..10 {
                let graph = random_graph(nodes, edges, seed);
                for resolution in [0.3, 1.0, 2.5] {
                    let ours = leiden(&graph, resolution, seed).unwrap();
                    let theirs = crate::leiden::leiden(&graph, resolution, seed).unwrap();
                    let what = format!("{nodes} nodes, seed {seed}, resolution {resolution}");
                    assert_eq!(ours.modules, theirs.modules, "{what}");
                    assert!(
                        (ours.modularity - theirs.modularity).abs() < 1e-12,
                        "{what}"
                    );
                }
            }
        }
    }
}
