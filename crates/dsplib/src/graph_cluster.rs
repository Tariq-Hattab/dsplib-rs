// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Group nodes in an undirected graph.
//!
#![doc = include_str!("../docs/graph-cluster.md")]
#![cfg_attr(
    feature = "infomap",
    doc = r#"
Use [`infomap_two_level`] for a seed and trial count, or [`infomap`] to
adjust the search settings. The shortest codelength is in bits per step.

```rust
use dsplib::{InfomapOptions, InfomapPartition, infomap};
use dsplib::graph_cluster::{UndirectedGraph, infomap_two_level};

let graph = UndirectedGraph::from_edges(4, &[(0, 1, 1.0), (2, 3, 1.0)])?;
let fit: InfomapPartition = infomap_two_level(&graph, 42, 3)?;
let options = InfomapOptions { seed: 42, trials: 3, ..Default::default() };
assert_eq!(fit, infomap(&graph, &options)?);
assert_eq!(fit.trial_codelengths.len(), 3);
assert_ne!(fit.modules[0], fit.modules[2]);
# Ok::<(), dsplib::DspError>(())
```
"#
)]

#[cfg(feature = "infomap")]
#[doc(inline)]
pub use dsplib_graph_cluster::{InfomapOptions, InfomapPartition, infomap, infomap_two_level};
#[doc(inline)]
pub use dsplib_graph_cluster::{LeidenPartition, UndirectedGraph, degree_corrected_sbm, leiden};
