// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Profile likelihood of the degree-corrected Poisson stochastic block model.
//!
//! Each undirected edge contributes one count in each direction. The number of
//! blocks is given. The fit ignores edge weights.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::UndirectedGraph;
use crate::Result;
use dsplib_core::invalid;
use dsplib_utils::MersenneTwister;

/// The number of random starts.
const STARTS: usize = 4;

/// Each start uses this many times `k` blocks, capped at the number of nodes.
const START_FACTOR: usize = 8;

/// The values of `x ln x`, which is zero at zero, with a table for small counts.
struct Terms(Vec<f64>);

impl Terms {
    const TABLE: usize = 1 << 17;

    /// Covers counts up to `largest` as far as the table allows.
    fn new(largest: usize) -> Self {
        Self((0..=largest.min(Self::TABLE)).map(Self::compute).collect())
    }

    fn compute(x: usize) -> f64 {
        if x == 0 {
            0.
        } else {
            (x as f64) * (x as f64).ln()
        }
    }

    fn get(&self, x: usize) -> f64 {
        self.0.get(x).copied().unwrap_or_else(|| Self::compute(x))
    }
}

/// A node and its best move at the time of the entry, ordered by gain.
struct Candidate {
    gain: f64,
    node: usize,
    version: u32,
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain
            .total_cmp(&other.gain)
            .then(other.node.cmp(&self.node))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Candidate {}

/// A partition into blocks and its edge counts.
struct Blocks<'a> {
    graph: &'a UndirectedGraph,
    terms: &'a Terms,
    count: usize,
    group: Vec<usize>,
    size: Vec<usize>,
    degree: Vec<usize>,
    /// The edge ends between each pair of blocks, row-major.
    matrix: Vec<usize>,
    /// The edges between the current node and each block.
    links: Vec<usize>,
    /// The blocks with such an edge.
    linked: Vec<usize>,
    /// The smallest gain in likelihood that counts.
    tolerance: f64,
}

impl<'a> Blocks<'a> {
    fn new(graph: &'a UndirectedGraph, terms: &'a Terms, group: Vec<usize>, count: usize) -> Self {
        let mut blocks = Self {
            graph,
            terms,
            count,
            group,
            size: vec![0; count],
            degree: vec![0; count],
            matrix: vec![0; count * count],
            links: vec![0; count],
            linked: Vec::new(),
            tolerance: 1e-12 * graph.entry_count() as f64,
        };
        for (node, &block) in blocks.group.iter().enumerate() {
            let (neighbors, _) = graph.row(node);
            blocks.size[block] += 1;
            blocks.degree[block] += neighbors.len();
            for &other in neighbors {
                blocks.matrix[block * count + blocks.group[other as usize]] += 1;
            }
        }
        blocks
    }

    /// The profile likelihood without the terms that every partition shares.
    fn likelihood(&self) -> f64 {
        let edges: f64 = self.matrix.iter().map(|&x| self.terms.get(x)).sum();
        let degrees: f64 = self.degree.iter().map(|&x| self.terms.get(x)).sum();
        0.5 * edges - degrees
    }

    fn find_links(&mut self, node: usize) {
        for block in self.linked.drain(..) {
            self.links[block] = 0;
        }
        for &other in self.graph.row(node).0 {
            let block = self.group[other as usize];
            if self.links[block] == 0 {
                self.linked.push(block);
            }
            self.links[block] += 1;
        }
    }

    /// The change in likelihood when a node with these links and `degree` edges joins `block`.
    fn join(&self, block: usize, degree: usize) -> f64 {
        let row = &self.matrix[block * self.count..][..self.count];
        let mut change =
            self.terms.get(self.degree[block]) - self.terms.get(self.degree[block] + degree);
        for &other in &self.linked {
            let (edges, added) = (row[other], self.links[other]);
            if other == block {
                change += 0.5 * (self.terms.get(edges + 2 * added) - self.terms.get(edges));
            } else {
                change += self.terms.get(edges + added) - self.terms.get(edges);
            }
        }
        change
    }

    /// Finds the best other block for `node` and the change in likelihood. Returns `None`
    /// for a node without edges and for the only node of a block.
    fn best_move(&mut self, node: usize) -> Option<(usize, f64)> {
        let old = self.group[node];
        let degree = self.graph.row(node).0.len();
        if degree == 0 || self.size[old] == 1 {
            return None;
        }
        self.find_links(node);
        for &other in &self.linked {
            self.matrix[other * self.count + old] -= self.links[other];
            self.matrix[old * self.count + other] -= self.links[other];
        }
        self.degree[old] -= degree;
        let mut best = (old, f64::NEG_INFINITY);
        for block in (0..self.count).filter(|&block| block != old) {
            let change = self.join(block, degree);
            if change > best.1 {
                best = (block, change);
            }
        }
        best.1 -= self.join(old, degree);
        for &other in &self.linked {
            self.matrix[other * self.count + old] += self.links[other];
            self.matrix[old * self.count + other] += self.links[other];
        }
        self.degree[old] += degree;
        Some(best)
    }

    fn move_node(&mut self, node: usize, new: usize) {
        let old = self.group[node];
        let degree = self.graph.row(node).0.len();
        self.find_links(node);
        for &other in &self.linked {
            self.matrix[other * self.count + old] -= self.links[other];
            self.matrix[old * self.count + other] -= self.links[other];
            self.matrix[other * self.count + new] += self.links[other];
            self.matrix[new * self.count + other] += self.links[other];
        }
        self.degree[old] -= degree;
        self.degree[new] += degree;
        self.size[old] -= 1;
        self.size[new] += 1;
        self.group[node] = new;
    }

    /// Visits the nodes in random order and makes every move that raises the likelihood,
    /// until none does.
    fn climb(&mut self, rng: &mut MersenneTwister) {
        let mut order: Vec<_> = (0..self.group.len()).collect();
        let mut moved = true;
        while moved {
            moved = false;
            rng.shuffle(&mut order);
            for &node in &order {
                if let Some((block, gain)) = self.best_move(node)
                    && gain > self.tolerance
                {
                    self.move_node(node, block);
                    moved = true;
                }
            }
        }
    }

    /// The change in likelihood when blocks `a` and `b` become one.
    fn merge_change(&self, a: usize, b: usize) -> f64 {
        let at = |i: usize, j: usize| self.matrix[i * self.count + j];
        let mut change = self.terms.get(self.degree[a]) + self.terms.get(self.degree[b])
            - self.terms.get(self.degree[a] + self.degree[b]);
        for c in (0..self.count).filter(|&c| c != a && c != b) {
            change += self.terms.get(at(a, c) + at(b, c))
                - self.terms.get(at(a, c))
                - self.terms.get(at(b, c));
        }
        change
            + 0.5
                * (self.terms.get(at(a, a) + at(b, b) + 2 * at(a, b))
                    - self.terms.get(at(a, a))
                    - self.terms.get(at(b, b)))
            - self.terms.get(at(a, b))
    }

    /// Merges pairs of blocks, best pair first, until `count` blocks remain. Each block
    /// joins at most one pair, so `count` must be at least half the blocks.
    fn merge(self, count: usize) -> Self {
        let mut pairs: Vec<(f64, usize, usize)> = (0..self.count)
            .flat_map(|a| (0..a).map(move |b| (a, b)))
            .map(|(a, b)| (self.merge_change(a, b), a, b))
            .collect();
        pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut target: Vec<Option<usize>> = vec![None; self.count];
        let mut excess = self.count - count;
        for (_, a, b) in pairs {
            if excess > 0 && target[a].is_none() && target[b].is_none() {
                target[a] = Some(b);
                target[b] = Some(b);
                excess -= 1;
            }
        }
        let mut numbers = vec![0; self.count];
        let mut next = 0;
        for block in 0..self.count {
            if target[block].is_none_or(|kept| kept == block) {
                numbers[block] = next;
                next += 1;
            }
        }
        let number = |block: usize| numbers[target[block].unwrap_or(block)];
        let group = self.group.iter().map(|&block| number(block)).collect();
        Self::new(self.graph, self.terms, group, count)
    }

    /// Moves each eligible node at most once per sweep, even if the likelihood falls.
    /// Higher gains take priority. Keep the best partition and repeat while the
    /// likelihood improves.
    fn sweep(&mut self) {
        let nodes = self.group.len();
        loop {
            let mut moves = Vec::new();
            let (mut change, mut best, mut kept) = (0., self.tolerance, 0);
            let mut version = vec![0_u32; nodes];
            let mut moved = vec![false; nodes];
            let mut queue = BinaryHeap::new();
            for node in 0..nodes {
                if let Some((_, gain)) = self.best_move(node) {
                    queue.push(Candidate {
                        gain,
                        node,
                        version: 0,
                    });
                }
            }
            while let Some(next) = queue.pop() {
                let node = next.node;
                if moved[node] || next.version != version[node] {
                    continue;
                }
                let Some((block, gain)) = self.best_move(node) else {
                    continue;
                };
                moves.push((node, self.group[node]));
                self.move_node(node, block);
                moved[node] = true;
                change += gain;
                if change > best {
                    (best, kept) = (change, moves.len());
                }
                for &other in self.graph.row(node).0 {
                    let node = other as usize;
                    if !moved[node]
                        && let Some((_, gain)) = self.best_move(node)
                    {
                        version[node] += 1;
                        queue.push(Candidate {
                            gain,
                            node,
                            version: version[node],
                        });
                    }
                }
            }
            for &(node, block) in moves[kept..].iter().rev() {
                self.move_node(node, block);
            }
            if kept == 0 {
                break;
            }
        }
    }
}

/// Returns each node's zero-based block from the best of four random starts.
///
/// Uses Karrer and Newman's (2011) unweighted profile likelihood and Peixoto's (2014) merges.
/// Compare several `seed` values on hard graphs. The fit can miss the best partition.
///
/// # Errors
///
/// Returns an error for a graph with self-loops and for an invalid `k`. `k` must be
/// at least 2 and at most the node count. `k * k` must not exceed the row entries
/// of the graph plus its nodes.
pub fn degree_corrected_sbm(graph: &UndirectedGraph, k: usize, seed: u32) -> Result<Vec<u32>> {
    let n = graph.node_count();
    let limit = graph.entry_count().saturating_add(n);
    if k < 2 || k > n || k.checked_mul(k).is_none_or(|len| len > limit) {
        return Err(invalid(
            "the block count must be at least 2 and at most the node count, and its square must not exceed the row entries plus the nodes",
        ));
    }
    if (0..n).any(|node| graph.row(node).0.binary_search(&(node as u32)).is_ok()) {
        return Err(invalid("the block model needs a graph without self-loops"));
    }
    let mut rng = MersenneTwister::new(seed);
    let terms = Terms::new(graph.entry_count());
    let mut best = (f64::NEG_INFINITY, Vec::new());
    for _ in 0..STARTS {
        let mut count = (START_FACTOR * k).min(n);
        let group = rng.permutation(n).into_iter().map(|i| i % count).collect();
        let mut blocks = Blocks::new(graph, &terms, group, count);
        blocks.climb(&mut rng);
        while count > k {
            count = count.div_ceil(2).max(k);
            blocks = blocks.merge(count);
            blocks.climb(&mut rng);
        }
        blocks.sweep();
        let likelihood = blocks.likelihood();
        if likelihood > best.0 {
            best = (likelihood, blocks.group);
        }
    }
    Ok(best.1.into_iter().map(|v| v as u32).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bipartite_blocks() {
        let pairs: Vec<_> = (0..6)
            .flat_map(|i| (6..12).map(move |j| (i, j, 1.)))
            .collect();
        let g = UndirectedGraph::from_edges(12, &pairs).unwrap();
        let fit = degree_corrected_sbm(&g, 2, 42).unwrap();
        assert!(fit[..6].iter().all(|v| *v == fit[0]));
        assert!(fit[6..].iter().all(|v| *v != fit[0]));
    }

    #[test]
    fn every_seed_finds_a_ring_of_cliques() {
        for (cliques, nodes) in [(2, 4), (5, 6), (10, 8)] {
            let mut edges = Vec::new();
            for first in (0..cliques * nodes).step_by(nodes as usize) {
                for a in first..first + nodes {
                    edges.extend((a + 1..first + nodes).map(|b| (a, b, 1.)));
                }
                let next = (first + nodes) % (cliques * nodes);
                edges.push((first + nodes - 1, next, 1.));
            }
            let g = UndirectedGraph::from_edges((cliques * nodes) as usize, &edges).unwrap();
            for seed in 0..50 {
                let fit = degree_corrected_sbm(&g, cliques as usize, seed).unwrap();
                let blocks: std::collections::BTreeSet<_> = fit.iter().collect();
                let what = format!("{cliques} cliques, seed {seed}: {fit:?}");
                assert_eq!(blocks.len(), cliques as usize, "{what}");
                for clique in fit.chunks(nodes as usize) {
                    assert!(clique.iter().all(|block| *block == clique[0]), "{what}");
                }
            }
        }
    }
}
