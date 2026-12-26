# Cluster a weighted graph

| Goal | Function | Result |
| --- | --- | --- |
| Find groups with more internal weight than expected from node strengths | `leiden` | A label per node and the modularity |
| Separate nodes by their connection patterns into a given number of blocks | `degree_corrected_sbm` | A block label per node |
| Describe a random walk in as few bits per step as possible | `infomap_two_level` or `infomap` | Labels, module count and codelengths |

## Build the graph

Pass the node count and one triple per undirected edge to
`UndirectedGraph::from_edges`. The triples contain two zero-based node indices
and a finite positive weight. Repeated edges add their weights, including
edges listed in reverse order.

For compressed sparse rows, use `UndirectedGraph::from_csr`.
Each row needs distinct neighbors in ascending order. Include both directions
of each edge with equal weights and list a self-loop only once.

## Find communities with Leiden

The default build uses Rust Leiden. Here two triangles share one weak
connection. The last node has no edges.

```rust
use dsplib_graph_cluster::{DspError, UndirectedGraph, leiden};

fn main() -> Result<(), DspError> {
    let edges = [
        (0, 1, 1.0),
        (1, 2, 1.0),
        (2, 0, 1.0),
        (2, 3, 0.25),
        (3, 4, 1.0),
        (4, 5, 1.0),
        (5, 3, 1.0),
    ];
    let graph = UndirectedGraph::from_edges(7, &edges)?;
    let fit = leiden(&graph, 1.0, 42)?;
    let labels = &fit.modules;
    assert!(labels[..3].iter().all(|&label| label == labels[0]));
    assert!(labels[3..6].iter().all(|&label| label == labels[3]));
    assert_ne!(labels[0], labels[3]);
    assert!(!labels[..6].contains(&labels[6]));
    Ok(())
}
```

The last two arguments set the resolution and random seed. A resolution
of 1 gives standard modularity. Higher values favor smaller groups.
Each isolated node stays in a group of its own. Labels can change
between runs, so compare which nodes share a label.

With the `libleidenalg` feature, `leiden` uses libleidenalg and igraph.

## Group nodes by their neighbors

In a complete bipartite graph, every node connects to all nodes on the
other side. Nodes on the same side have identical neighbors and no
edges between them. A two-block model can recover the two sides.

```rust
use dsplib_graph_cluster::{DspError, UndirectedGraph, degree_corrected_sbm};

fn main() -> Result<(), DspError> {
    let edges: Vec<_> = (0..6)
        .flat_map(|left| (6..12).map(move |right| (left, right, 1.0)))
        .collect();
    let graph = UndirectedGraph::from_edges(12, &edges)?;
    let labels = degree_corrected_sbm(&graph, 2, 42)?;
    assert!(labels[..6].iter().all(|&label| label == labels[0]));
    assert!(labels[6..].iter().all(|&label| label != labels[0]));
    Ok(())
}
```

The fit ignores weights and rejects self-loops. For `n` nodes and `m`
distinct edges, choose a block count `k` with `2 <= k <= n` and
`k * k <= n + 2 * m`. The fit keeps the best of four random starts.
Compare several seeds when the structure is unclear.

## Compare Infomap trials

Enable `infomap` to run Infomap in two-level mode. Call
`infomap_two_level(graph, seed, trials)` with a borrowed graph and at
least one trial. For control over passes and stopping conditions,
pass `InfomapOptions` to `infomap`.

Use `trial_codelengths` to check how much the search varied across trials.
`codelength` is the smallest value. Compare it with `one_level_codelength`
on the same graph to measure the saving in bits per step. The library can
recompute the score when it restores the best partition, so
`partition_codelength` can differ slightly from `codelength`.
