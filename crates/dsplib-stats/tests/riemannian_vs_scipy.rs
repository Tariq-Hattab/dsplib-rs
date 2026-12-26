// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The affine-invariant distance, geodesic and tangent space against SciPy 1.17.1, and their
//! defining identities.

use dsplib_stats::{
    DspError, distance_riemann, geodesic_riemann, mean_riemann, tangent_space, untangent_space,
};
use serde::Deserialize;

/// The rounding grows with the ratio of the largest to the smallest eigenvalue. That is 1.8e4 for
/// `units`, and more after the congruence.
const LIMIT: f64 = 1e-11;

#[derive(Deserialize)]
struct Reference {
    positions: Vec<f64>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    a: Vec<Vec<f64>>,
    b: Vec<Vec<f64>>,
    distance: f64,
    path: Vec<Vec<Vec<f64>>>,
    tangent: Vec<f64>,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("data/riemannian_reference_scipy.json"))
        .expect("read the reference")
}

/// Returns the largest absolute error divided by the largest magnitude in `want`.
fn worst(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    let scale = want.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
    got.iter()
        .zip(want)
        .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
        / scale
}

/// `W M W'` for a fixed invertible `W`, a unit upper triangle with a scale per channel.
fn congruence(matrix: &[f64], size: usize) -> Vec<f64> {
    let w = |r: usize, c: usize| match r.cmp(&c) {
        std::cmp::Ordering::Less => 0.5,
        std::cmp::Ordering::Equal => 1.0 + r as f64,
        std::cmp::Ordering::Greater => 0.0,
    };
    let mut result = vec![0.0; size * size];
    for r in 0..size {
        for c in 0..=r {
            let value: f64 = (0..size * size)
                .map(|i| w(r, i / size) * matrix[i] * w(c, i % size))
                .sum();
            result[r * size + c] = value;
            result[c * size + r] = value;
        }
    }
    result
}

#[test]
fn values_match_scipy() {
    let reference = reference();
    assert_eq!(reference.cases.len(), 4);
    for case in &reference.cases {
        let (a, b, size) = (case.a.concat(), case.b.concat(), case.a.len());
        let distance = distance_riemann(&a, &b, size).expect("definite matrices");
        let error = (distance / case.distance - 1.0).abs();
        eprintln!("{}: distance {error:e}", case.name);
        assert!(error < LIMIT, "{}: {error:e}", case.name);
        for (&position, want) in reference.positions.iter().zip(&case.path) {
            let got = geodesic_riemann(&a, &b, size, position).expect("definite matrices");
            let error = worst(&got, &want.concat());
            eprintln!("{} {position}: {error:e}", case.name);
            assert!(error < LIMIT, "{} {position}: {error:e}", case.name);
        }
        let tangent = tangent_space(std::slice::from_ref(&b), &a, size).expect("definite matrices");
        let error = worst(&tangent[0], &case.tangent);
        eprintln!("{}: tangent {error:e}", case.name);
        assert!(error < LIMIT, "{}: {error:e}", case.name);
    }
}

#[test]
fn the_distance_is_a_metric_that_ignores_a_congruence() {
    for case in reference().cases {
        let (a, b, size) = (case.a.concat(), case.b.concat(), case.a.len());
        let distance = |a: &[f64], b: &[f64]| distance_riemann(a, b, size).expect("definite");
        let forward = distance(&a, &b);
        let moved = distance(&congruence(&a, size), &congruence(&b, size));
        let errors = [
            distance(&a, &a),
            (distance(&b, &a) / forward - 1.0).abs(),
            (moved / forward - 1.0).abs(),
        ];
        eprintln!("{}: {errors:?}", case.name);
        assert!(errors.iter().all(|error| *error < LIMIT), "{}", case.name);
    }
}

#[test]
fn the_middle_of_a_geodesic_is_the_mean() {
    for case in reference().cases {
        let (a, b, size) = (case.a.concat(), case.b.concat(), case.a.len());
        let middle = geodesic_riemann(&a, &b, size, 0.5).expect("definite matrices");
        let mean = mean_riemann(&[a.clone(), b.clone()], size, None, 1e-12, 200)
            .expect("definite matrices");
        let half = distance_riemann(&a, &middle, size).expect("definite matrices");
        let errors = [
            worst(&middle, &mean),
            (2.0 * half / case.distance - 1.0).abs(),
        ];
        eprintln!("{}: {errors:?}", case.name);
        assert!(errors.iter().all(|error| *error < LIMIT), "{}", case.name);
    }
}

#[test]
fn tangent_vectors_go_there_and_back() {
    for case in reference().cases {
        let (a, b, size) = (case.a.concat(), case.b.concat(), case.a.len());
        let matrices = [a.clone(), b];
        let vectors = tangent_space(&matrices, &a, size).expect("definite matrices");
        let length = |vector: &[f64]| vector.iter().map(|v| v * v).sum::<f64>().sqrt();
        let back = untangent_space(&vectors, &a, size).expect("a definite reference");
        let errors = [
            length(&vectors[0]),
            (length(&vectors[1]) / case.distance - 1.0).abs(),
            worst(&back[0], &matrices[0]),
            worst(&back[1], &matrices[1]),
        ];
        eprintln!("{}: {errors:?}", case.name);
        assert!(errors.iter().all(|error| *error < LIMIT), "{}", case.name);
    }
    let none = tangent_space(&[], &[1.0], 1).expect("a definite reference");
    assert!(none.is_empty());
}

#[test]
fn invalid_input_is_an_error() {
    let good = vec![2.0, 0.5, 0.5, 1.0];
    for bad in [
        vec![2.0, 0.5, 0.4, 1.0],
        vec![1.0, 2.0, 2.0, 1.0],
        vec![0.0; 4],
        vec![f64::NAN, 0.0, 0.0, 1.0],
        vec![1.0; 3],
    ] {
        let one = std::slice::from_ref(&bad);
        let fine = std::slice::from_ref(&good);
        for result in [
            distance_riemann(&bad, &good, 2).map(|_| ()),
            distance_riemann(&good, &bad, 2).map(|_| ()),
            geodesic_riemann(&bad, &good, 2, 0.5).map(|_| ()),
            geodesic_riemann(&good, &bad, 2, 0.5).map(|_| ()),
            tangent_space(one, &good, 2).map(|_| ()),
            tangent_space(fine, &bad, 2).map(|_| ()),
            untangent_space(&[vec![0.0; 3]], &bad, 2).map(|_| ()),
        ] {
            assert!(matches!(result, Err(DspError::Invalid(_))), "{bad:?}");
        }
    }
    let far = [20.0, 0.0, 0.0, 1.0];
    for position in [f64::NAN, f64::INFINITY, 1e4] {
        let result = geodesic_riemann(&good, &far, 2, position);
        assert!(matches!(result, Err(DspError::Invalid(_))), "{position}");
    }
    for vector in [vec![0.0; 2], vec![f64::NAN; 3], vec![1e4, 0.0, 0.0]] {
        let result = untangent_space(&[vector], &good, 2);
        assert!(matches!(result, Err(DspError::Invalid(_))));
    }
    assert!(distance_riemann(&[], &[], 0).is_err());
}
