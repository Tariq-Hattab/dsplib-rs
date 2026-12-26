# Find communities

Use `leiden` to find communities from edge weights. Use `degree_corrected_sbm`
for a fixed number of blocks when only the presence of an edge matters.
Both return one label per node in input order. Compare which nodes share
a label, since the numbers themselves have no meaning across runs.

## Two groups joined by a weak edge

List each edge once. `UndirectedGraph::from_edges` adds repeated weights,
even when the second edge reverses the first.

```rust
use dsplib::{DspError, UndirectedGraph, leiden};

fn main() -> Result<(), DspError> {
    let edges = [
        (0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0),
        (3, 4, 1.0), (4, 5, 1.0), (5, 3, 1.0),
        (2, 3, 0.05),
    ];
    let graph = UndirectedGraph::from_edges(6, &edges)?;
    let fit = leiden(&graph, 1.0, 42)?;
    assert_eq!(fit.modules[0], fit.modules[2]);
    assert_ne!(fit.modules[2], fit.modules[3]);
    Ok(())
}
```

The last two arguments set the resolution and random seed. Higher
resolutions favor smaller groups. With the `libleidenalg` feature, `leiden`
uses libleidenalg and igraph.

## Cluster correlated channels

Each of the four rows below holds three observations. The first two
channels rise together and the last two fall together. A positive
correlation cutoff keeps one pair in each group.

```rust
use dsplib::{BlockCorrelation, CorrelationMethod, CpuCorrelation, DspError, EdgeRule, UnitRows};
use dsplib::graph_cluster::{UndirectedGraph, leiden};

fn main() -> Result<(), DspError> {
    let samples = [1., 2., 3., 2., 4., 6., 3., 2., 1., 6., 4., 2.];
    let rows = UnitRows::new(&samples, 3, CorrelationMethod::Pearson)?;
    let edges = CpuCorrelation::default().edges(&rows.rows(), EdgeRule::AtLeast(0.9))?;
    let graph = UndirectedGraph::from_csr(edges.offsets, edges.columns, edges.values)?;
    let labels = leiden(&graph, 1.0, 42)?.modules;
    assert_eq!(labels[0], labels[1]);
    assert_eq!(labels[2], labels[3]);
    assert_ne!(labels[0], labels[2]);
    Ok(())
}
```

`from_csr` needs a positive weight and a matching reverse entry for
each edge. A separate top-k selection per row can keep only one
direction. For a graph of mutual neighbors, drop pairs without a reverse entry.

## Follow a random walk

Enable `infomap` to minimize the description length of a random walk
with the Infomap library.
