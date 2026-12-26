// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! ARPACK and libleidenalg both link parts of igraph into the same executable.

#[test]
#[ignore = "requires dsplib-graph-cluster/libleidenalg and dsplib-decomposition/arpack"]
fn arpack_and_leiden_run_in_one_process() {
    #[cfg(not(feature = "libleidenalg"))]
    panic!("enable dsplib-graph-cluster/libleidenalg to exercise native Leiden");

    #[cfg(feature = "libleidenalg")]
    {
        use dsplib_decomposition::{FittedPca, PcaComponents, PcaOptions, PcaSolver};
        use dsplib_graph_cluster::{UndirectedGraph, leiden};

        let graph = UndirectedGraph::from_edges(4, &[(0, 1, 1.), (2, 3, 1.)]).unwrap();
        let partition = leiden(&graph, 1., 42).unwrap();
        assert_eq!(partition.modules[0], partition.modules[1]);
        assert_eq!(partition.modules[2], partition.modules[3]);
        assert_ne!(partition.modules[0], partition.modules[2]);
        assert!((partition.modularity - 0.5).abs() < 1e-12);

        // The centered columns are orthogonal with singular values 4 and 2.
        let data = [2., 1., -2., 1., 2., -1., -2., -1.];
        let options = PcaOptions {
            svd_solver: PcaSolver::Arpack,
            n_components: PcaComponents::Count(1),
            ..Default::default()
        };
        let fit = FittedPca::fit(&data, 4, 2, &options).unwrap();
        assert!((fit.singular_values[0] - 4.).abs() < 1e-10);
    }
}
