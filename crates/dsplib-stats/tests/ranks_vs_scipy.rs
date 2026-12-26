// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Spearman and Pearson correlations of [`UnitRows`] against SciPy `spearmanr`
//! and NumPy `corrcoef`.

use std::collections::BTreeMap;

use serde::Deserialize;

use dsplib_stats::{
    BlockCorrelation, CorrelationMethod, CpuCorrelation, DspError, Fisher, Projection, Term,
    Transform, UnitRows,
};

/// The largest absolute difference from the float64 reference.
const TOLERANCE: f64 = 1e-6;

#[derive(Deserialize)]
struct Reference {
    cases: BTreeMap<String, Case>,
}

#[derive(Deserialize)]
struct Case {
    frames: usize,
    values: Vec<f32>,
    pearson: Vec<f64>,
    spearman: Vec<f64>,
}

fn reference() -> Reference {
    serde_json::from_slice(include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/rank_correlation_reference_scipy.json"
    )))
    .expect("parse the rank correlation reference")
}

/// Every correlation of the rows, from a projection onto the identity matrix.
fn correlations(engine: &mut dyn BlockCorrelation, rows: &UnitRows) -> Vec<f64> {
    let rows = rows.rows();
    let n = rows.rows();
    let mut identity = vec![0f32; n * n];
    identity.iter_mut().step_by(n + 1).for_each(|v| *v = 1.0);
    let projection = Projection {
        terms: &[Term {
            transform: Transform::Correlation,
            matrix: &identity,
            columns: n,
        }],
        fisher: Fisher {
            clamp: 0.999,
            exact_above: None,
        },
    };
    engine.project(&rows, &projection).unwrap()
}

fn check_all(engine: &mut dyn BlockCorrelation) {
    for (name, case) in &reference().cases {
        for (method, want) in [
            (CorrelationMethod::Pearson, &case.pearson),
            (CorrelationMethod::Spearman, &case.spearman),
        ] {
            let rows = UnitRows::new(&case.values, case.frames, method).unwrap();
            let got = correlations(engine, &rows);
            assert_eq!(got.len(), want.len());
            let mut worst = 0f64;
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                let error = (g - w).abs();
                worst = worst.max(error);
                assert!(error <= TOLERANCE, "{name} {method:?} {i}: {g} vs {w}");
            }
            println!("{name} {method:?} largest absolute error {worst:.2e}");
        }
    }
}

#[test]
fn cpu_matches_reference() {
    check_all(&mut CpuCorrelation { block_rows: 5 });
    check_all(&mut CpuCorrelation::default());
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_matches_reference() {
    use dsplib_stats::{CudaCorrelation, CudaCorrelationOptions};
    for block_rows in [Some(5), None] {
        let mut gpu = CudaCorrelation::new(&CudaCorrelationOptions {
            device_ordinal: 0,
            block_rows,
        })
        .expect("a CUDA device is needed for this test");
        check_all(&mut gpu);
    }
}

#[test]
fn spearman_ignores_a_monotone_change() {
    let reference = reference();
    let case = &reference.cases["monotone"];
    let pair = |method| {
        let rows = UnitRows::new(&case.values, case.frames, method).unwrap();
        // The second row is the exponential of the first.
        correlations(&mut CpuCorrelation::default(), &rows)[1]
    };
    assert!((pair(CorrelationMethod::Spearman) - 1.0).abs() <= TOLERANCE);
    assert!(pair(CorrelationMethod::Pearson) < 0.9);
}

#[test]
fn zeros_of_both_signs_tie() {
    let signed = [-0.0, 0.0, 0.0, -0.0, 1.0, -1.0];
    let plain = signed.map(|v| v + 0.0);
    let ranks = |values: &[f32]| {
        UnitRows::new(values, values.len(), CorrelationMethod::Spearman)
            .unwrap()
            .rows()
            .values
            .to_vec()
    };
    assert_eq!(ranks(&signed), ranks(&plain));
}

#[test]
fn invalid_rows_are_rejected() {
    let good = [1.0, 2.0, 4.0, 3.0, 1.0, 2.0];
    for method in [CorrelationMethod::Pearson, CorrelationMethod::Spearman] {
        let new = |values: &[f32], frames| UnitRows::new(values, frames, method);
        assert!(new(&good, 3).is_ok());
        for (values, frames) in [(&good[..], 0), (&good[..], 4), (&[][..], 3)] {
            assert!(matches!(new(values, frames), Err(DspError::Invalid(_))));
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut values = good;
            values[4] = bad;
            assert!(matches!(new(&values, 3), Err(DspError::NonFinite(_))));
        }
        // Row one is constant in the first two inputs. A single frame makes row zero constant.
        for (values, frames, row) in [
            (&[1.0, 2.0, 0.1, 0.1, 0.1, 0.1][..], 2, "row 1 "),
            (&[1.0, 2.0, 0.0, -0.0][..], 2, "row 1 "),
            (&[1.0, 2.0][..], 1, "row 0 "),
        ] {
            let error = new(values, frames).unwrap_err();
            assert!(
                matches!(&error, DspError::Invalid(message) if message.contains(row)),
                "{error}"
            );
        }
    }
}

#[test]
fn methods_have_stable_names() {
    assert_eq!(CorrelationMethod::default(), CorrelationMethod::Pearson);
    for (method, name) in [
        (CorrelationMethod::Pearson, "\"pearson\""),
        (CorrelationMethod::Spearman, "\"spearman\""),
    ] {
        assert_eq!(serde_json::to_string(&method).unwrap(), name);
        assert_eq!(
            serde_json::from_str::<CorrelationMethod>(name).unwrap(),
            method
        );
    }
}
