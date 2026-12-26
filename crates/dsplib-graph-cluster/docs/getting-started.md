# Get started with dsplib-graph-cluster

Use Rust 1.95 or newer. Add this dependency to `Cargo.toml` in a project
next to the `dsplib-rs` directory.

```toml
[dependencies]
dsplib-graph-cluster = { path = "../dsplib-rs/crates/dsplib-graph-cluster" }
```

Save the example in `src/main.rs` and run `cargo run`.

## Split a graph into two groups

One edge connects two groups of four nodes. Within each group, every
node connects to the other three. `leiden` finds both groups without
a preset count.

```rust
use dsplib_graph_cluster::{DspError, UndirectedGraph, leiden};

fn main() -> Result<(), DspError> {
    let mut edges = vec![(3, 4, 1.0)];
    for first in [0, 4] {
        for a in first..first + 4 {
            for b in a + 1..first + 4 {
                edges.push((a, b, 1.0));
            }
        }
    }
    let graph = UndirectedGraph::from_edges(8, &edges)?;
    let labels = leiden(&graph, 1.0, 42)?.modules;
    assert!(labels[..4].iter().all(|&label| label == labels[0]));
    assert!(labels[4..].iter().all(|&label| label == labels[4]));
    assert_ne!(labels[0], labels[4]);
    println!("Group labels: {labels:?}");
    Ok(())
}
```

The last two arguments set the resolution and random seed. Higher
resolutions favor smaller groups. To specify the number of groups,
use `degree_corrected_sbm`.
