// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The weighted undirected graph that community detection reads.

use crate::Result;
use dsplib_core::invalid;

/// A weighted undirected graph with sorted rows and finite positive weights.
/// Each edge appears in both rows with equal weight. A self-loop appears once.
#[derive(Clone, Debug, PartialEq)]
pub struct UndirectedGraph {
    offsets: Vec<usize>,
    neighbors: Vec<u32>,
    weights: Vec<f32>,
}

impl UndirectedGraph {
    /// Builds a graph from one `(i, j, weight)` per edge in either direction.
    /// Weights for the same pair of nodes add up. An edge `(i, i, w)` forms a loop.
    /// Nodes without edges remain in the graph.
    ///
    /// # Examples
    ///
    /// Two observations of the same pair produce one neighbor in each row.
    ///
    /// ```
    /// use dsplib_graph_cluster::UndirectedGraph;
    ///
    /// let graph = UndirectedGraph::from_edges(3, &[(0, 1, 0.5), (1, 0, 0.25)])?;
    /// assert_eq!(graph.row(0).0, &[1]);
    /// assert_eq!(graph.row(1).1, &[0.75]);
    /// assert!(graph.row(2).0.is_empty());
    /// # Ok::<(), dsplib_graph_cluster::DspError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `node_count` is above `u32::MAX`, an endpoint is not below `node_count`,
    /// a weight is nonpositive or nonfinite, or a sum of weights overflows `f32`.
    pub fn from_edges(node_count: usize, edges: &[(u32, u32, f32)]) -> Result<Self> {
        check_node_count(node_count)?;
        let mut degree = vec![0_usize; node_count];
        for &(i, j, weight) in edges {
            if i as usize >= node_count || j as usize >= node_count {
                return Err(invalid(format!(
                    "edge ({i}, {j}) has an endpoint not below the {node_count} nodes"
                )));
            }
            check_weight(weight, i, j)?;
            degree[i as usize] += 1;
            if i != j {
                degree[j as usize] += 1;
            }
        }
        let mut offsets = Vec::with_capacity(node_count + 1);
        offsets.push(0);
        for &count in &degree {
            offsets.push(offsets[offsets.len() - 1] + count);
        }
        let mut cursor = offsets[..node_count].to_vec();
        let mut entries = vec![(0_u32, 0_f32); offsets[node_count]];
        for &(i, j, weight) in edges {
            entries[cursor[i as usize]] = (j, weight);
            cursor[i as usize] += 1;
            if i != j {
                entries[cursor[j as usize]] = (i, weight);
                cursor[j as usize] += 1;
            }
        }
        drop(cursor);
        // Sort each row and sum repeated neighbors in place.
        let mut write = 0;
        let mut start = 0;
        for node in 0..node_count {
            let end = offsets[node + 1];
            // Sum repeated weights in the same order at both ends of each edge.
            entries[start..end]
                .sort_unstable_by_key(|&(neighbor, weight)| (neighbor, weight.to_bits()));
            let row_start = write;
            let mut read = start;
            while read < end {
                let neighbor = entries[read].0;
                let mut sum = 0.0_f64;
                while read < end && entries[read].0 == neighbor {
                    sum += f64::from(entries[read].1);
                    read += 1;
                }
                let weight = sum as f32;
                check_weight(weight, node as u32, neighbor)?;
                entries[write] = (neighbor, weight);
                write += 1;
            }
            start = end;
            offsets[node] = row_start;
        }
        offsets[node_count] = write;
        entries.truncate(write);
        let (neighbors, weights) = entries.into_iter().unzip();
        Ok(Self {
            offsets,
            neighbors,
            weights,
        })
    }

    /// Builds a graph from compressed sparse rows (CSR) without copying them.
    ///
    /// The graph has `offsets.len() - 1` nodes. Row `i` spans
    /// `offsets[i]..offsets[i + 1]` in both `neighbors` and `weights`.
    ///
    /// # Examples
    ///
    /// Rows zero and one share an edge. The repeated final offset leaves row two empty.
    ///
    /// ```
    /// use dsplib_graph_cluster::UndirectedGraph;
    ///
    /// let graph = UndirectedGraph::from_csr(vec![0, 1, 2, 2], vec![1, 0], vec![0.5, 0.5])?;
    /// assert_eq!(graph, UndirectedGraph::from_edges(3, &[(0, 1, 0.5)])?);
    /// # Ok::<(), dsplib_graph_cluster::DspError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
    ///
    /// - the node count exceeds `u32::MAX`
    /// - `offsets` is empty, does not start at zero, decreases, or does not
    ///   end at the length of `neighbors` and `weights`
    /// - a row is not strictly ascending or holds a node that is not in the graph
    /// - a weight is nonpositive or nonfinite
    /// - an edge is missing from the other row or has another weight there
    pub fn from_csr(offsets: Vec<usize>, neighbors: Vec<u32>, weights: Vec<f32>) -> Result<Self> {
        let Some(node_count) = offsets.len().checked_sub(1) else {
            return Err(invalid("the row offsets are empty"));
        };
        check_node_count(node_count)?;
        if offsets[0] != 0
            || offsets.windows(2).any(|pair| pair[0] > pair[1])
            || offsets[node_count] != neighbors.len()
            || neighbors.len() != weights.len()
        {
            return Err(invalid(
                "the row offsets must start at 0, not decrease and end at the length of the neighbors and the weights",
            ));
        }
        for node in 0..node_count {
            let row = offsets[node]..offsets[node + 1];
            let mut previous = None;
            for (&neighbor, &weight) in neighbors[row.clone()].iter().zip(&weights[row]) {
                if neighbor as usize >= node_count || previous.is_some_and(|p| p >= neighbor) {
                    return Err(invalid(format!(
                        "row {node} must hold strictly ascending nodes below {node_count}"
                    )));
                }
                check_weight(weight, node as u32, neighbor)?;
                previous = Some(neighbor);
            }
        }
        // Each entry below the diagonal needs its mirror above the diagonal. Both
        // come in ascending row order, so one cursor per row pairs them.
        let mut cursor: Vec<usize> = (0..node_count)
            .map(|node| {
                let row = &neighbors[offsets[node]..offsets[node + 1]];
                offsets[node] + row.partition_point(|&n| n as usize <= node)
            })
            .collect();
        for node in 0..node_count {
            let row = offsets[node]..offsets[node + 1];
            for (&neighbor, &weight) in neighbors[row.clone()].iter().zip(&weights[row]) {
                let other = neighbor as usize;
                if other >= node {
                    break;
                }
                let at = cursor[other];
                if at >= offsets[other + 1]
                    || neighbors[at] as usize != node
                    || weights[at] != weight
                {
                    return Err(invalid(format!(
                        "edge ({node}, {other}) is not in row {other} with the same weight"
                    )));
                }
                cursor[other] = at + 1;
            }
        }
        if let Some(node) = (0..node_count).find(|&node| cursor[node] != offsets[node + 1]) {
            let neighbor = neighbors[cursor[node]];
            return Err(invalid(format!(
                "edge ({node}, {neighbor}) is not in row {neighbor}"
            )));
        }
        Ok(Self {
            offsets,
            neighbors,
            weights,
        })
    }

    /// The number of nodes.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.offsets.len() - 1
    }

    /// The number of row entries: two per edge between two nodes and one per
    /// self-loop.
    #[must_use]
    pub fn entry_count(&self) -> usize {
        self.neighbors.len()
    }

    /// Returns the neighbors of `node` in ascending order and the weight of each
    /// edge.
    ///
    /// # Panics
    ///
    /// Panics when `node` is not below [`node_count`](Self::node_count).
    #[must_use]
    pub fn row(&self, node: usize) -> (&[u32], &[f32]) {
        let range = self.offsets[node]..self.offsets[node + 1];
        (&self.neighbors[range.clone()], &self.weights[range])
    }

    #[cfg(any(feature = "infomap", feature = "libleidenalg"))]
    pub(super) fn as_csr(&self) -> (&[usize], &[u32], &[f32]) {
        (&self.offsets, &self.neighbors, &self.weights)
    }

    /// Returns the row offsets, the neighbors and the weights without a copy.
    #[must_use]
    pub fn into_parts(self) -> (Vec<usize>, Vec<u32>, Vec<f32>) {
        (self.offsets, self.neighbors, self.weights)
    }
}

fn check_node_count(node_count: usize) -> Result<()> {
    if u32::try_from(node_count).is_err() {
        return Err(invalid(format!(
            "{node_count} nodes is above the u32 index limit"
        )));
    }
    Ok(())
}

fn check_weight(weight: f32, i: u32, j: u32) -> Result<()> {
    if weight.is_finite() && weight > 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "edge ({i}, {j}) has weight {weight}: a weight must be finite and above zero"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::UndirectedGraph;

    #[test]
    fn edges_fill_both_rows_and_repeats_add() {
        let graph =
            UndirectedGraph::from_edges(4, &[(1, 0, 2.0), (0, 1, 1.0), (2, 2, 3.0), (0, 2, 0.5)])
                .unwrap();
        assert_eq!(graph.row(0), (&[1, 2][..], &[3.0, 0.5][..]));
        assert_eq!(graph.row(1), (&[0][..], &[3.0][..]));
        assert_eq!(graph.row(2), (&[0, 2][..], &[0.5, 3.0][..]));
        assert_eq!(graph.row(3), (&[][..], &[][..]));
        assert_eq!(graph.entry_count(), 5);
        let (offsets, neighbors, weights) = graph.clone().into_parts();
        assert_eq!(
            UndirectedGraph::from_csr(offsets, neighbors, weights).unwrap(),
            graph
        );
    }

    #[test]
    fn repeated_weights_must_have_a_finite_sum() {
        let edges = [(0, 1, f32::MAX), (1, 0, f32::MAX)];
        assert!(UndirectedGraph::from_edges(2, &edges).is_err());
        let loops = [(0, 0, f32::MAX), (0, 0, f32::MAX)];
        assert!(UndirectedGraph::from_edges(1, &loops).is_err());
        let graph = UndirectedGraph::from_edges(2, &edges[..1]).unwrap();
        assert_eq!(graph.row(1).1, &[f32::MAX]);
    }

    #[test]
    fn rows_that_disagree_are_rejected() {
        let asymmetric = UndirectedGraph::from_csr(vec![0, 1, 1], vec![1], vec![1.0]);
        assert!(asymmetric.is_err());
        let other_weight = UndirectedGraph::from_csr(vec![0, 1, 2], vec![1, 0], vec![1.0, 2.0]);
        assert!(other_weight.is_err());
        let unsorted =
            UndirectedGraph::from_csr(vec![0, 2, 3, 4], vec![2, 1, 0, 0], vec![1.0, 1.0, 1.0, 1.0]);
        assert!(unsorted.is_err());
        assert!(UndirectedGraph::from_edges(2, &[(0, 1, 0.0)]).is_err());
        assert!(UndirectedGraph::from_edges(2, &[(0, 2, 1.0)]).is_err());
    }
}
