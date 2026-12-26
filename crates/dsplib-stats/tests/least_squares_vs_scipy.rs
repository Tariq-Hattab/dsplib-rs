// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Least-squares solvers, losses, bounds and Jacobian options against SciPy.
//!
//! Finite differences amplify even a one-bit change in the exponential.
//! Use the same math library on every platform for the decay and peak models.

use std::ops::{Add, Div, Mul, Sub};

use num_complex::Complex64;
use pxfm::{f_exp, f_sincos};
use serde_json::Value;

use dsplib_stats::least_squares::{
    JacobianScheme, JacobianSource, JacobianSparsity, LeastSquaresFit, LeastSquaresMethod,
    LeastSquaresOptions, RobustLoss, TrustRegionSolver, VariableScale, least_squares,
    least_squares_with_jacobian, least_squares_with_loss,
};

fn number(value: &Value) -> f64 {
    match value.as_str() {
        Some("inf") => f64::INFINITY,
        Some("-inf") => f64::NEG_INFINITY,
        _ => value.as_f64().unwrap(),
    }
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

fn options(settings: &Value) -> LeastSquaresOptions {
    let mut options = LeastSquaresOptions::default();
    for (key, value) in settings.as_object().unwrap() {
        match key.as_str() {
            "loss" => options.loss = serde_json::from_value::<RobustLoss>(value.clone()).unwrap(),
            "f_scale" => options.f_scale = number(value),
            "jac" if value == "3-point" => options.jacobian = JacobianScheme::ThreePoint,
            // `fit` hands these to the solver as a `JacobianSource`.
            "jac" => assert!(value == "callable" || value == "cs"),
            "x_scale" if value == "jac" => options.x_scale = VariableScale::Jacobian,
            "x_scale" if value.is_number() => {
                assert_eq!(number(value), 1.0);
                options.x_scale = VariableScale::Unit;
            }
            "x_scale" => options.x_scale = VariableScale::Given(numbers(value)),
            "method" => {
                options.method =
                    serde_json::from_value::<LeastSquaresMethod>(value.clone()).unwrap();
            }
            "tr_solver" => {
                assert_eq!(value, "lsmr");
                options.tr_solver = TrustRegionSolver::Lsmr;
            }
            "tr_options" => options.tr_options = serde_json::from_value(value.clone()).unwrap(),
            "diff_step" => options.diff_step = Some(number(value)),
            "ftol" => options.ftol = number(value),
            "xtol" => options.xtol = number(value),
            "gtol" => options.gtol = number(value),
            "max_nfev" => options.max_nfev = Some(value.as_u64().unwrap() as usize),
            other => panic!("unknown setting {other}"),
        }
    }
    options
}

#[test]
fn every_setting_matches_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/least_squares_reference_scipy.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    assert_eq!(reference["scipy_version"], "1.17.1");
    let (t, y) = (numbers(&reference["t"]), numbers(&reference["y"]));
    let rosenbrock = |x: &[f64], out: &mut [f64]| {
        out[0] = 10.0 * (x[1] - x[0] * x[0]);
        out[1] = 1.0 - x[0];
    };
    let decay = |x: &[f64], out: &mut [f64]| {
        for (index, slot) in out.iter_mut().enumerate() {
            *slot = x[0] + x[1] * f_exp(x[2] * t[index]) - y[index];
        }
    };
    let (mut worst_x, mut worst_cost, mut same_count) = (0.0_f64, 0.0_f64, 0);
    let cases = reference["cases"].as_array().unwrap();
    for case in cases {
        let x0 = numbers(&case["x0"]);
        let free = |sign: f64| vec![sign * f64::INFINITY; x0.len()];
        let lower = if case["lower"].is_null() {
            free(-1.0)
        } else {
            numbers(&case["lower"])
        };
        let upper = if case["upper"].is_null() {
            free(1.0)
        } else {
            numbers(&case["upper"])
        };
        let options = options(&case["settings"]);
        let fit = if case["problem"] == "rosenbrock" {
            least_squares(rosenbrock, 2, &x0, &lower, &upper, &options)
        } else {
            least_squares(decay, t.len(), &x0, &lower, &upper, &options)
        }
        .unwrap();
        let label = format!("{} {} {}", case["problem"], case["settings"], case["lower"]);
        let expected = numbers(&case["x"]);
        assert_eq!(fit.x.len(), expected.len());
        assert!(
            fit.x.iter().chain(&fit.residuals).all(|v| v.is_finite()),
            "{label}"
        );
        assert!(
            fit.cost.is_finite() && fit.optimality.is_finite(),
            "{label}"
        );
        let scale = expected.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        let error = fit
            .x
            .iter()
            .zip(&expected)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        let cost = number(&case["cost"]);
        let cost_error = (fit.cost - cost).abs() / cost.abs().max(1e-6);
        let same = fit.evaluations as u64 == case["nfev"].as_u64().unwrap()
            && u64::from(fit.status) == case["status"].as_u64().unwrap();
        same_count += usize::from(same);
        if !same || error > X_BOUND {
            println!(
                "{label}: x {error:e} cost {cost_error:e} nfev {} vs {} status {} vs {}",
                fit.evaluations, case["nfev"], fit.status, case["status"]
            );
        }
        worst_x = worst_x.max(error);
        worst_cost = worst_cost.max(cost_error);
    }
    println!(
        "least_squares x {worst_x:e} cost {worst_cost:e} same path {same_count} of {}",
        cases.len()
    );
    // Rosenbrock and decay fits can reach the same solution by a different path.
    assert!(same_count + 4 >= cases.len(), "{same_count} matching paths");
    assert!(worst_x <= X_BOUND, "{worst_x:e}");
    assert!(worst_cost <= COST_BOUND, "{worst_cost:e}");
}

/// Fits one case with the inputs and settings stored in the reference data.
fn fit(reference: &Value, case: &Value) -> LeastSquaresFit {
    let (t, y) = (numbers(&reference["t"]), numbers(&reference["y"]));
    let y_peak = numbers(&reference["y_peak"]);
    let x0 = numbers(&case["x0"]);
    let free = |sign: f64| vec![sign * f64::INFINITY; x0.len()];
    let lower = if case["lower"].is_null() {
        free(-1.0)
    } else {
        numbers(&case["lower"])
    };
    let upper = if case["upper"].is_null() {
        free(1.0)
    } else {
        numbers(&case["upper"])
    };
    let options = options(&case["settings"]);
    let samples = Samples { t, y, y_peak };
    let problem = case["problem"].as_str().unwrap();
    let count = if problem == "rosenbrock" {
        2
    } else {
        samples.t.len()
    };
    let mut analytic = |x: &[f64], out: &mut [f64]| jacobian(problem, &samples, x, out);
    let mut complex = |x: &[Complex64], out: &mut [Complex64]| residuals(problem, &samples, x, out);
    let source = match case["settings"]["jac"].as_str() {
        Some("callable") => JacobianSource::Analytic(&mut analytic),
        Some("cs") => JacobianSource::ComplexStep(&mut complex),
        _ => JacobianSource::FiniteDifference,
    };
    least_squares_with_jacobian(
        |x: &[f64], out: &mut [f64]| residuals(problem, &samples, x, out),
        source,
        count,
        &x0,
        (&lower, &upper),
        &options,
    )
    .unwrap_or_else(|error| panic!("{} {}: {error}", case["problem"], case["settings"]))
}

/// The stored samples of the decay and peak problems.
struct Samples {
    t: Vec<f64>,
    y: Vec<f64>,
    y_peak: Vec<f64>,
}

/// A value the residuals compute with: a float, or a complex number for the
/// complex-step Jacobian.
trait Scalar:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    fn of(value: f64) -> Self;
    fn exp(self) -> Self;
}

impl Scalar for f64 {
    fn of(value: f64) -> Self {
        value
    }

    fn exp(self) -> Self {
        f_exp(self)
    }
}

impl Scalar for Complex64 {
    fn of(value: f64) -> Self {
        Self::new(value, 0.0)
    }

    fn exp(self) -> Self {
        let (sin, cos) = f_sincos(self.im);
        Self::new(cos, sin) * f_exp(self.re)
    }
}

/// The residuals of `problem`, in the generator's order of operations.
fn residuals<T: Scalar>(problem: &str, samples: &Samples, x: &[T], out: &mut [T]) {
    match problem {
        "rosenbrock" => {
            out[0] = T::of(10.0) * (x[1] - x[0] * x[0]);
            out[1] = T::of(1.0) - x[0];
        }
        "decay" => {
            for (index, slot) in out.iter_mut().enumerate() {
                let t = T::of(samples.t[index]);
                *slot = x[0] + x[1] * (x[2] * t).exp() - T::of(samples.y[index]);
            }
        }
        "peak" => {
            for (index, slot) in out.iter_mut().enumerate() {
                let t = T::of(samples.t[index]);
                let offset = (t - x[1]) / x[2];
                *slot = x[0] * (T::of(-0.5) * (offset * offset)).exp() + x[3] + x[4] * t
                    - T::of(samples.y_peak[index]);
            }
        }
        other => panic!("unknown problem {other}"),
    }
}

/// The analytic Jacobian of `problem`, row by row.
fn jacobian(problem: &str, samples: &Samples, x: &[f64], out: &mut [f64]) {
    match problem {
        "rosenbrock" => out.copy_from_slice(&[-20.0 * x[0], 10.0, -1.0, 0.0]),
        "decay" => {
            for (row, &t) in out.as_chunks_mut::<3>().0.iter_mut().zip(&samples.t) {
                let grown = f_exp(x[2] * t);
                row.copy_from_slice(&[1.0, grown, x[1] * t * grown]);
            }
        }
        "peak" => {
            for (row, &t) in out.as_chunks_mut::<5>().0.iter_mut().zip(&samples.t) {
                let offset = (t - x[1]) / x[2];
                let bell = f_exp(-0.5 * (offset * offset));
                let slope = x[0] * bell * offset / x[2];
                row.copy_from_slice(&[bell, slope, slope * offset, 1.0, t]);
            }
        }
        other => panic!("unknown problem {other}"),
    }
}

#[test]
fn dogbox_lm_and_lsmr_match_reference() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/least_squares_reference_scipy.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference")).unwrap();
    let cases = reference["method_cases"].as_array().unwrap();
    let mut worst = std::collections::BTreeMap::<String, (f64, f64, usize, usize)>::new();
    for case in cases {
        let fit = fit(&reference, case);
        let settings = &case["settings"];
        let group = format!(
            "{} {}",
            settings["method"].as_str().unwrap(),
            settings["tr_solver"].as_str().unwrap_or("exact")
        );
        let expected = numbers(&case["x"]);
        assert_eq!(fit.x.len(), expected.len());
        assert!(
            fit.x.iter().chain(&fit.residuals).all(|v| v.is_finite()),
            "{group}"
        );
        assert!(
            fit.cost.is_finite() && fit.optimality.is_finite(),
            "{group}"
        );
        let scale = expected.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        let error = fit
            .x
            .iter()
            .zip(&expected)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
            / scale;
        let cost = number(&case["cost"]);
        let cost_error = (fit.cost - cost).abs() / cost.abs().max(1e-6);
        let same = fit.evaluations as u64 == case["nfev"].as_u64().unwrap()
            && u64::from(fit.status) == case["status"].as_u64().unwrap();
        if !same || error > X_BOUND {
            println!(
                "{} {settings} {}: x {error:e} cost {cost_error:e} nfev {} vs {} status {} vs {}",
                case["problem"],
                case["lower"],
                fit.evaluations,
                case["nfev"],
                fit.status,
                case["status"]
            );
        }
        let entry = worst.entry(group).or_insert((0.0, 0.0, 0, 0));
        entry.0 = entry.0.max(error);
        entry.1 = entry.1.max(cost_error);
        entry.2 += usize::from(same);
        entry.3 += 1;
    }
    for (group, (x, cost, same, count)) in &worst {
        println!("{group}: x {x:e} cost {cost:e} same path {same} of {count}");
    }
    for (group, (x, cost, same, count)) in &worst {
        assert!(*x <= X_BOUND, "{group} {x:e}");
        assert!(*cost <= METHOD_COST_BOUND, "{group} {cost:e}");
        assert_eq!(same, count, "{group}");
    }
}

#[test]
fn lm_rejects_unsupported_settings() {
    let fun = |x: &[f64], out: &mut [f64]| {
        out[0] = x[0];
        out[1] = x[0] - 1.0;
    };
    let free = ([f64::NEG_INFINITY], [f64::INFINITY]);
    let mut options = LeastSquaresOptions {
        method: LeastSquaresMethod::Lm,
        ..LeastSquaresOptions::default()
    };
    assert!(least_squares(fun, 2, &[1.0], &free.0, &free.1, &options).is_ok());
    assert!(least_squares(fun, 2, &[1.0], &[0.0], &free.1, &options).is_err());
    options.loss = RobustLoss::Huber;
    assert!(least_squares(fun, 2, &[1.0], &free.0, &free.1, &options).is_err());
    options.loss = RobustLoss::Linear;
    options.xtol = 1e-17;
    assert!(least_squares(fun, 2, &[1.0], &free.0, &free.1, &options).is_err());
}

#[test]
fn bad_settings_are_rejected() {
    let fun = |x: &[f64], out: &mut [f64]| out[0] = x[0];
    let free = ([f64::NEG_INFINITY], [f64::INFINITY]);
    let run = |options: &LeastSquaresOptions| {
        least_squares(fun, 1, &[1.0], &free.0, &free.1, options).is_err()
    };
    let mut options = LeastSquaresOptions::default();
    assert!(!run(&options));
    options.f_scale = 0.0;
    assert!(run(&options));
    options = LeastSquaresOptions::default();
    options.x_scale = VariableScale::Given(vec![1.0, 2.0]);
    assert!(run(&options));
    options = LeastSquaresOptions::default();
    options.max_nfev = Some(0);
    assert!(run(&options));
    let options = LeastSquaresOptions::default();
    assert!(least_squares(fun, 1, &[3.0], &[0.0], &[1.0], &options).is_err());
}

/// The largest accepted difference in the variables. Rounding in each finite difference
/// sets it.
const X_BOUND: f64 = 1e-6;
/// The largest accepted relative cost difference for the `trf` cases.
const COST_BOUND: f64 = 1e-9;
/// The largest accepted relative cost difference for the `dogbox`, `lm`, `lsmr`, callable
/// and `cs` cases.
const METHOD_COST_BOUND: f64 = 2e-8;

fn coupled(x: &[f64], f: &mut [f64]) {
    let (a, b, c) = (x[0], x[1], x[2]);
    f.copy_from_slice(&[
        a - 1.,
        2. * b + 2.,
        c - 3.,
        a + b - 0.5,
        b + c - 2.,
        a - 12.,
    ]);
}

fn weighted_cauchy(i: usize, z: f64) -> [f64; 3] {
    let weight = (i + 1) as f64;
    [
        weight * z.ln_1p(),
        weight / (1. + z),
        -weight / (1. + z).powi(2),
    ]
}

#[test]
fn custom_loss_and_grouped_differences_match_scipy() {
    let pattern =
        JacobianSparsity::from_csr(3, &[0, 1, 2, 3, 5, 7, 8], &[0, 1, 2, 0, 1, 1, 2, 0]).unwrap();
    assert_eq!(pattern.group_count(), 2);
    let start = [0., 0., 2.];
    let bounds = (&[0., -4., 1.][..], &[4., 0., 7.][..]);
    // SciPy 1.17.1 least_squares with the same loss, bounds, scale and tolerances.
    // The exact solver uses independent columns. The iterative solver uses jac_sparsity.
    for (method, expected, cost) in [
        (
            LeastSquaresMethod::Trf,
            [1.8511989419776644, -1.100522142183238, 3.0628469451431615],
            31.718966747346947,
        ),
        (
            LeastSquaresMethod::Dogbox,
            [1.8511990406177175, -1.1005221700042784, 3.062846962548432],
            31.718966747346915,
        ),
    ] {
        for jacobian in [JacobianScheme::TwoPoint, JacobianScheme::ThreePoint] {
            let mut options = LeastSquaresOptions {
                method,
                jacobian,
                f_scale: 1.7,
                ftol: 1e-11,
                xtol: 1e-11,
                gtol: 1e-11,
                ..Default::default()
            };
            let run = |source, options: &LeastSquaresOptions| {
                least_squares_with_loss(
                    coupled,
                    source,
                    weighted_cauchy,
                    6,
                    &start,
                    bounds,
                    options,
                )
                .unwrap()
            };
            let exact = run(JacobianSource::FiniteDifference, &options);
            let grouped = run(JacobianSource::SparseFiniteDifference(&pattern), &options);
            let mut iterative = options.clone();
            iterative.tr_solver = TrustRegionSolver::Lsmr;
            let dense = run(JacobianSource::FiniteDifference, &iterative);
            let compressed = run(JacobianSource::SparseFiniteDifference(&pattern), &iterative);
            assert_eq!(dense, compressed);
            for fit in [&exact, &grouped] {
                for (actual, reference) in fit.x.iter().zip(expected) {
                    assert!((actual - reference).abs() < X_BOUND, "{fit:?}");
                }
                assert!((fit.cost - cost).abs() < COST_BOUND * cost);
            }
            options.tr_solver = TrustRegionSolver::Lsmr;
            let sparse = least_squares_with_jacobian(
                coupled,
                JacobianSource::SparseFiniteDifference(&pattern),
                6,
                &start,
                bounds,
                &options,
            )
            .unwrap();
            // SciPy 1.17.1 with jac_sparsity and three-point differences.
            for (a, b) in sparse
                .x
                .iter()
                .zip([4., -1.4545454207323576, 3.227272552013756])
            {
                assert!((a - b).abs() < 4.0 * X_BOUND, "{sparse:?}");
            }
            assert!((sparse.cost - 39.056818181818386).abs() < COST_BOUND * sparse.cost);
        }
    }
}

#[test]
fn grouped_differences_use_one_call_per_disjoint_set_and_side() {
    let pattern =
        JacobianSparsity::from_csr(3, &[0, 1, 2, 3, 5, 7, 8], &[0, 1, 2, 0, 1, 1, 2, 0]).unwrap();
    for (jacobian, calls) in [
        (JacobianScheme::TwoPoint, 3),
        (JacobianScheme::ThreePoint, 5),
    ] {
        let mut actual = 0;
        let options = LeastSquaresOptions {
            jacobian,
            max_nfev: Some(1),
            ..Default::default()
        };
        least_squares_with_jacobian(
            |x, f| {
                actual += 1;
                coupled(x, f)
            },
            JacobianSource::SparseFiniteDifference(&pattern),
            6,
            &[0., 0., 2.],
            (&[0., -4., 1.], &[4., 0., 7.]),
            &options,
        )
        .unwrap();
        assert_eq!(actual, calls);
    }
}

#[test]
fn invalid_patterns_losses_and_solver_combinations_return_errors() {
    for offsets in [&[0, 2, 1][..], &[1, 1], &[0, 2], &[0]] {
        assert!(JacobianSparsity::from_csr(2, offsets, &[0]).is_err());
    }
    for cols in [[0, 0], [1, 0], [1, 2]] {
        assert!(JacobianSparsity::from_csr(2, &[0, 2], &cols).is_err());
    }
    let options = LeastSquaresOptions::default();
    let pattern = JacobianSparsity::from_csr(1, &[0, 1], &[0]).unwrap();
    let bounds = (&[f64::NEG_INFINITY][..], &[f64::INFINITY][..]);
    let lm = LeastSquaresOptions {
        method: LeastSquaresMethod::Lm,
        ..Default::default()
    };
    let exact = LeastSquaresOptions {
        tr_solver: TrustRegionSolver::Exact,
        ..Default::default()
    };
    let mut zero_iterations = LeastSquaresOptions {
        method: LeastSquaresMethod::Dogbox,
        ..Default::default()
    };
    zero_iterations.tr_options.maxiter = Some(0);
    for (rows, opts) in [(1, &lm), (1, &exact), (1, &zero_iterations), (2, &options)] {
        assert!(
            least_squares_with_jacobian(
                |_, _| panic!(),
                JacobianSource::SparseFiniteDifference(&pattern),
                rows,
                &[1.],
                bounds,
                opts
            )
            .is_err()
        );
    }
    for loss in [
        [f64::NAN, 1., 0.],
        [0., f64::INFINITY, 0.],
        [0., 1., f64::NAN],
    ] {
        assert!(
            least_squares_with_loss(
                |x, r| r[0] = x[0],
                JacobianSource::FiniteDifference,
                |_, _| loss,
                1,
                &[1.],
                bounds,
                &options
            )
            .is_err()
        );
    }
    assert!(
        least_squares_with_loss(
            |_, _| panic!(),
            JacobianSource::FiniteDifference,
            weighted_cauchy,
            1,
            &[1.],
            bounds,
            &lm
        )
        .is_err()
    );
}

#[test]
fn invalid_derivatives_and_overflow_cannot_signal_convergence() {
    let pattern = JacobianSparsity::from_csr(1, &[0, 1], &[0]).unwrap();
    let bounds = (&[f64::NEG_INFINITY][..], &[f64::INFINITY][..]);
    for method in [
        LeastSquaresMethod::Trf,
        LeastSquaresMethod::Dogbox,
        LeastSquaresMethod::Lm,
    ] {
        let options = LeastSquaresOptions {
            method,
            ..Default::default()
        };
        for jac in [
            JacobianSource::FiniteDifference,
            JacobianSource::SparseFiniteDifference(&pattern),
        ] {
            assert!(
                least_squares_with_jacobian(
                    |x, r| r[0] = (-x[0]).sqrt() + 1.0,
                    jac,
                    1,
                    &[0.],
                    bounds,
                    &options
                )
                .is_err()
            );
        }
    }
    for method in [LeastSquaresMethod::Trf, LeastSquaresMethod::Dogbox] {
        for source in [
            JacobianSource::FiniteDifference,
            JacobianSource::SparseFiniteDifference(&pattern),
        ] {
            assert!(
                least_squares_with_jacobian(
                    |_, r| r[0] = 1e200,
                    source,
                    1,
                    &[0.],
                    bounds,
                    &LeastSquaresOptions {
                        method,
                        ..Default::default()
                    }
                )
                .is_err()
            );
        }
    }
    for f_scale in [1e200, 1e-200] {
        let options = LeastSquaresOptions {
            f_scale,
            ..Default::default()
        };
        assert!(
            least_squares_with_loss(
                |x, r| r[0] = x[0],
                JacobianSource::FiniteDifference,
                |_, z| [z, 1., 0.],
                1,
                &[0.],
                bounds,
                &options
            )
            .is_err()
        );
    }
}
