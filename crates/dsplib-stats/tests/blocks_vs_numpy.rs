// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Blocked float32 correlations, projections and sparse edges against NumPy.

use std::collections::BTreeMap;

use serde::Deserialize;

use dsplib_stats::{
    BlockCorrelation, CorrelationRows, CpuCorrelation, EdgeRule, Fisher, Projection, RowCut,
    RowLists, RowStatistics, RowSummary, SparseRows, Term, Transform,
};

#[derive(Deserialize)]
struct Reference {
    cases: BTreeMap<String, Case>,
}

#[derive(Deserialize)]
struct TermData {
    transform: String,
    columns: usize,
    matrix: Vec<f32>,
}

#[derive(Deserialize)]
struct ProjectionData {
    terms: Vec<TermData>,
    clamp: f64,
    exact_above: f32,
    output: Vec<f64>,
    scale: Vec<f64>,
}

#[derive(Deserialize)]
struct StatisticsData {
    cut: Vec<f64>,
    count: Vec<u32>,
    sum: Vec<f64>,
    group_counts: Vec<u32>,
    group_sums: Vec<f64>,
}

#[derive(Deserialize)]
struct EdgesData {
    offsets: Vec<usize>,
    columns: Vec<u32>,
    values: Vec<f64>,
}

#[derive(Deserialize)]
struct Case {
    frames: usize,
    values: Vec<f32>,
    weights: Option<Vec<f32>>,
    norms: Option<Vec<f32>>,
    projection: ProjectionData,
    groups: Vec<u32>,
    group_count: usize,
    exclude_offsets: Vec<usize>,
    exclude_members: Vec<u32>,
    smallest: usize,
    statistics_smallest: StatisticsData,
    statistics_cut: f32,
    statistics_at_least: StatisticsData,
    largest: usize,
    edges_largest: EdgesData,
    edge_limit: f32,
    edges_at_least: EdgesData,
}

fn reference() -> Reference {
    serde_json::from_slice(include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/correlation_reference_numpy.json"
    )))
    .expect("parse the correlation reference")
}

impl Case {
    fn rows(&self) -> CorrelationRows<'_> {
        CorrelationRows {
            values: &self.values,
            frames: self.frames,
            weights: self.weights.as_deref(),
            norms: self.norms.as_deref(),
        }
    }

    fn terms(&self) -> Vec<Term<'_>> {
        self.projection
            .terms
            .iter()
            .map(|t| Term {
                transform: match t.transform.as_str() {
                    "Correlation" => Transform::Correlation,
                    "Fisher" => Transform::Fisher,
                    _ => Transform::FisherSquared,
                },
                matrix: &t.matrix,
                columns: t.columns,
            })
            .collect()
    }

    fn statistics(&self, cut: RowCut) -> RowStatistics<'_> {
        RowStatistics {
            cut,
            groups: &self.groups,
            group_count: self.group_count,
            exclude: Some(RowLists {
                offsets: &self.exclude_offsets,
                members: &self.exclude_members,
            }),
        }
    }
}

fn check_projection(name: &str, case: &Case, engine: &mut dyn BlockCorrelation) {
    let terms = case.terms();
    let projection = Projection {
        terms: &terms,
        fisher: Fisher {
            clamp: case.projection.clamp,
            exact_above: Some(case.projection.exact_above),
        },
    };
    let got = engine.project(&case.rows(), &projection).unwrap();
    let want = &case.projection.output;
    assert_eq!(got.len(), want.len());
    assert_eq!(want.len(), case.projection.scale.len(), "{name} scales");
    let mut worst = 0f64;
    for (i, ((g, w), s)) in got.iter().zip(want).zip(&case.projection.scale).enumerate() {
        let error = (g - w).abs() / s;
        worst = worst.max(error);
        assert!(error <= 1e-5, "{name} output {i}: {g} vs {w}");
    }
    println!("{name} projection worst error relative to the absolute sum {worst:.2e}");
}

fn check_statistics(name: &str, got: &RowSummary, want: &StatisticsData) {
    assert_eq!(got.count, want.count, "{name} counts");
    assert_eq!(got.group_counts, want.group_counts, "{name} group counts");
    assert_eq!(got.cut.len(), want.cut.len(), "{name} cuts");
    assert_eq!(got.sum.len(), want.sum.len(), "{name} sums");
    assert_eq!(
        got.group_sums.len(),
        want.group_sums.len(),
        "{name} group sums"
    );
    for (a, (g, w)) in got.cut.iter().zip(&want.cut).enumerate() {
        assert!(
            (f64::from(*g) - w).abs() <= 1e-6,
            "{name} cut {a}: {g} vs {w}"
        );
    }
    let sums = got.sum.iter().zip(&want.sum);
    let group_sums = got.group_sums.iter().zip(&want.group_sums);
    for (i, (g, w)) in sums.chain(group_sums).enumerate() {
        assert!((g - w).abs() <= 1e-4, "{name} sum {i}: {g} vs {w}");
    }
}

fn check_edges(name: &str, got: &SparseRows, want: &EdgesData) {
    assert_eq!(got.offsets, want.offsets, "{name} offsets");
    assert_eq!(got.columns, want.columns, "{name} columns");
    assert_eq!(got.values.len(), want.values.len(), "{name} edge values");
    for (i, (g, w)) in got.values.iter().zip(&want.values).enumerate() {
        assert!(
            (f64::from(*g) - w).abs() <= 1e-6,
            "{name} value {i}: {g} vs {w}"
        );
    }
}

fn check_all(engine: &mut dyn BlockCorrelation) {
    check_fisher_endpoints(engine);
    for (name, case) in &reference().cases {
        check_projection(name, case, engine);
        let rows = case.rows();
        let smallest = engine
            .row_statistics(&rows, &case.statistics(RowCut::Smallest(case.smallest)))
            .unwrap();
        check_statistics(name, &smallest, &case.statistics_smallest);
        let at_least = engine
            .row_statistics(
                &rows,
                &case.statistics(RowCut::AtLeast(case.statistics_cut)),
            )
            .unwrap();
        check_statistics(name, &at_least, &case.statistics_at_least);
        let largest = engine
            .edges(&rows, EdgeRule::Largest(case.largest))
            .unwrap();
        check_edges(name, &largest, &case.edges_largest);
        let limited = engine
            .edges(&rows, EdgeRule::AtLeast(case.edge_limit))
            .unwrap();
        check_edges(name, &limited, &case.edges_at_least);
    }
}

fn check_fisher_endpoints(engine: &mut dyn BlockCorrelation) {
    let rows = CorrelationRows {
        values: &[
            0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, -0.5, 0.5, -0.5, 0.5,
        ],
        frames: 4,
        weights: None,
        norms: None,
    };
    let clamp = 1.0 - f64::EPSILON;
    let expected = f64::from(clamp.atanh() as f32);
    for exact_above in [None, Some(1.0)] {
        let projection = Projection {
            terms: &[Term {
                transform: Transform::Fisher,
                matrix: &[1.0, 0.0, 0.0],
                columns: 1,
            }],
            fisher: Fisher { clamp, exact_above },
        };
        let got = engine.project(&rows, &projection).unwrap();
        assert_eq!(got, [expected, expected, -expected]);
    }
}

#[test]
fn cpu_matches_reference() {
    check_all(&mut CpuCorrelation { block_rows: 64 });
    check_all(&mut CpuCorrelation::default());
}

#[test]
fn invalid_requests_are_rejected() {
    let reference = reference();
    let case = &reference.cases["unit"];
    let mut engine = CpuCorrelation::default();
    let rows = case.rows();
    let rejected = |cut| {
        engine
            .clone()
            .row_statistics(&rows, &case.statistics(cut))
            .is_err()
    };
    assert!(rejected(RowCut::Smallest(0)));
    assert!(rejected(RowCut::Smallest(301)));
    assert!(rejected(RowCut::AtLeast(f32::NAN)));
    assert!(engine.edges(&rows, EdgeRule::Largest(300)).is_err());
    let mut members = case.exclude_members.clone();
    members.swap(0, 1);
    let unsorted = RowStatistics {
        exclude: Some(RowLists {
            offsets: &case.exclude_offsets,
            members: &members,
        }),
        ..case.statistics(RowCut::Smallest(1))
    };
    assert!(engine.row_statistics(&rows, &unsorted).is_err());
    let mut values = case.values.clone();
    values[7] = f32::NAN;
    let bad = CorrelationRows {
        values: &values,
        ..rows
    };
    assert!(engine.edges(&bad, EdgeRule::Largest(3)).is_err());
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_matches_reference() {
    use dsplib_stats::{CudaCorrelation, CudaCorrelationOptions};
    for block_rows in [Some(64), Some(300), None] {
        let mut gpu = CudaCorrelation::new(&CudaCorrelationOptions {
            device_ordinal: 0,
            block_rows,
        })
        .expect("a CUDA device is needed for this test");
        check_all(&mut gpu);
        println!(
            "CUDA_REPORT {}",
            serde_json::to_string(gpu.report()).unwrap()
        );
    }
}

fn masked_ranks(engine: &mut dyn BlockCorrelation) {
    // Four unit rows. Excluding the strongest partner of row zero promotes column two.
    let values = [1., 0., 0.8, 0.6, 0.6, 0.8, 0., 1.];
    let rows = CorrelationRows {
        values: &values,
        frames: 2,
        weights: None,
        norms: None,
    };
    let mask = dsplib_stats::EdgeMask {
        excluded: RowLists {
            offsets: &[0, 1, 2, 2, 2],
            members: &[1, 0],
        },
        marked: &[0, 0, 1, 1],
    };
    let kept = engine
        .masked_edges(&rows, EdgeRule::Largest(1), Some(mask))
        .unwrap();
    assert_eq!(kept.columns, [2, 2, 1, 1]);
    assert_eq!(kept.offsets, [0, 1, 2, 3, 4]);
    let cut = engine
        .masked_edges(&rows, EdgeRule::AtLeast(0.7), Some(mask))
        .unwrap();
    assert_eq!(cut.columns, [2, 1]);
    assert_eq!(cut.offsets, [0, 0, 1, 2, 2]);
    assert!(
        engine
            .masked_edges(&rows, EdgeRule::Largest(3), Some(mask))
            .is_err()
    );
}

#[test]
fn exclude_before_ranking() {
    masked_ranks(&mut CpuCorrelation::default());
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_exclude_before_ranking() {
    let mut gpu = dsplib_stats::CudaCorrelation::new(&dsplib_stats::CudaCorrelationOptions {
        device_ordinal: 0,
        block_rows: Some(2),
    })
    .unwrap();
    masked_ranks(&mut gpu);
}

#[cfg(feature = "cuda")]
#[test]
fn fisher_cross_sums_pairs_and_handles_a_partial_block() {
    let mut gpu = dsplib_stats::CudaCorrelation::new(&Default::default()).unwrap();
    let input = dsplib_stats::SourceTargetRows {
        sources: &[1., 0., 0., 1., -1., 0.],
        targets: &[0.6, 0.8, 0., 1.],
        frames: 2,
    };
    let mut values = Vec::new();
    gpu.fisher_cross(
        &[
            input,
            dsplib_stats::SourceTargetRows {
                sources: &[1., 0., 0., 0., 1., 0., -1., 0., 0.],
                targets: &[0., 1., 0., 1., 0., 0.],
                frames: 3,
            },
        ],
        3.,
        2,
        |part| values.extend_from_slice(part),
    )
    .unwrap();
    let expected = [
        0.6f32.atanh(),
        3.,
        0.8f32.atanh() + 3.,
        3.,
        -0.6f32.atanh(),
        -3.,
    ];
    assert_eq!(values.len(), expected.len());
    for (a, b) in values.iter().zip(expected) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn blocked_design_products() {
    let a = [1., 2., 3., 4., 5., 6.];
    let b = [7., 8., 9.];
    let matrix = dsplib_stats::CudaDesignMatrix::new(0, 3, [a.as_slice(), b.as_slice()]).unwrap();
    let x = [1., 2., 3., 4., 5., 6.];
    assert_eq!(
        matrix.multiply(false, &x, 2).unwrap(),
        [22., 28., 49., 64., 76., 100.]
    );
    assert_eq!(
        matrix.multiply(true, &x, 2).unwrap(),
        [48., 60., 57., 72., 66., 84.]
    );
    assert!(matrix.multiply(true, &x, 3).is_err());
}
