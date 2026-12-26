// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Runs the MINPACK `LMDER` solver from SciPy 1.17.1 with Rust residual and Jacobian
//! callbacks.

use std::any::Any;
use std::ffi::{c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::slice;

use crate::least_squares::dense::{Dense, dot};
use crate::least_squares::jacobian::Problem;
use crate::least_squares::options::{LeastSquaresFit, LeastSquaresOptions};
use crate::least_squares::scale::VariableScale;

type Callback = unsafe extern "C" fn(
    *mut c_void,
    *mut c_int,
    *mut c_int,
    *mut f64,
    *mut f64,
    *mut f64,
    *mut c_int,
    *mut c_int,
) -> c_int;

unsafe extern "C" {
    fn dsplib_lmder(
        context: *mut c_void,
        callback: Callback,
        m: c_int,
        n: c_int,
        x: *mut f64,
        residuals: *mut f64,
        jacobian: *mut f64,
        leading_dimension: c_int,
        ftol: f64,
        xtol: f64,
        gtol: f64,
        max_evaluations: c_int,
        diag: *mut f64,
        mode: c_int,
        factor: f64,
        nprint: c_int,
        info: *mut c_int,
        nfev: *mut c_int,
        njev: *mut c_int,
        pivots: *mut c_int,
        qtf: *mut f64,
        wa1: *mut f64,
        wa2: *mut f64,
        wa3: *mut f64,
        wa4: *mut f64,
    );
}

struct Context<'p, 'a, 's, F> {
    problem: &'p mut Problem<'a, 's, F>,
    first: bool,
    panic: Option<Box<dyn Any + Send>>,
}

struct JacobianBuffer<'a>(slice::IterMut<'a, f64>);

impl Extend<f64> for JacobianBuffer<'_> {
    fn extend<I: IntoIterator<Item = f64>>(&mut self, entries: I) {
        for value in entries {
            *self.0.next().expect("Jacobian exceeds MINPACK storage") = value;
        }
    }
}

fn fill_jacobian<F: FnMut(&[f64], &mut [f64])>(
    problem: &mut Problem<'_, '_, F>,
    x: &[f64],
    residuals: &[f64],
    out: &mut [f64],
) {
    let mut buffer = JacobianBuffer(out.iter_mut());
    problem.jacobian_into(x, residuals, &mut buffer);
    assert_eq!(buffer.0.len(), 0, "Incomplete MINPACK Jacobian");
}

unsafe extern "C" fn evaluate<F: FnMut(&[f64], &mut [f64])>(
    context: *mut c_void,
    m: *mut c_int,
    n: *mut c_int,
    x: *mut f64,
    residuals: *mut f64,
    jacobian: *mut f64,
    _leading_dimension: *mut c_int,
    flag: *mut c_int,
) -> c_int {
    // SAFETY: LMDER calls synchronously with the context and disjoint arrays
    // from run. Trial steps use the same lengths in wa2 and wa4.
    let (context, x, residuals, flag) = unsafe {
        (
            &mut *context.cast::<Context<'_, '_, '_, F>>(),
            slice::from_raw_parts(x, *n as usize),
            slice::from_raw_parts_mut(residuals, *m as usize),
            &mut *flag,
        )
    };
    let result = catch_unwind(AssertUnwindSafe(|| match *flag {
        1 => {
            residuals.fill(0.0);
            (context.problem.fun)(x, residuals);
            if context.first && residuals.iter().any(|v| !v.is_finite()) {
                *flag = -1;
            }
            context.first = false;
        }
        2 => {
            // SAFETY: run sets the column stride to m and provides m*n entries.
            let out = unsafe { slice::from_raw_parts_mut(jacobian, residuals.len() * x.len()) };
            fill_jacobian(context.problem, x, residuals, out);
            if !dsplib_core::all_finite(out) {
                *flag = -3;
            }
        }
        _ => *flag = -2,
    }));
    if let Err(payload) = result {
        context.panic = Some(payload);
        *flag = -3;
    }
    0
}

pub(in crate::least_squares) fn run<F: FnMut(&[f64], &mut [f64])>(
    problem: &mut Problem<'_, '_, F>,
    x0: &[f64],
    options: &LeastSquaresOptions,
) -> Result<LeastSquaresFit, &'static str> {
    let (m, n) = (problem.m, x0.len());
    // MINPACK indexes its column-major Jacobian with signed C integers.
    let elements = m
        .checked_mul(n)
        .filter(|&size| size <= c_int::MAX as usize && size <= isize::MAX as usize / 8)
        .ok_or("Jacobian exceeds the MINPACK index range")?;
    let max_nfev = options.max_nfev.unwrap_or(100 * n);
    let limit =
        c_int::try_from(max_nfev).map_err(|_| "Evaluation limit exceeds the MINPACK range")?;
    let (mode, mut diag) = match &options.x_scale {
        VariableScale::Jacobian | VariableScale::MethodDefault => (1, vec![0.0; n]),
        VariableScale::Unit => (2, vec![1.0; n]),
        VariableScale::Given(sizes) => (2, sizes.iter().map(|size| 1.0 / size).collect()),
    };
    let mut x = x0.to_vec();
    let mut residuals = vec![0.0; m];
    let mut jacobian = vec![0.0; elements];
    let mut pivots = vec![0; n];
    let mut work = vec![0.0; 4 * n + m];
    let (qtf, rest) = work.split_at_mut(n);
    let (wa1, rest) = rest.split_at_mut(n);
    let (wa2, rest) = rest.split_at_mut(n);
    let (wa3, wa4) = rest.split_at_mut(n);
    let (mut info, mut nfev, mut njev) = (0, 0, 0);
    let mut context = Context {
        problem,
        first: true,
        panic: None,
    };
    // SAFETY: m >= n > 0 was checked by least_squares_with_jacobian.
    // All buffers remain live and disjoint until LMDER returns. The callback
    // receives the same F as the context and catches panics before returning to C.
    unsafe {
        dsplib_lmder(
            (&raw mut context).cast(),
            evaluate::<F>,
            m as c_int,
            n as c_int,
            x.as_mut_ptr(),
            residuals.as_mut_ptr(),
            jacobian.as_mut_ptr(),
            m as c_int,
            options.ftol,
            options.xtol,
            options.gtol,
            limit,
            diag.as_mut_ptr(),
            mode,
            100.0,
            0,
            &mut info,
            &mut nfev,
            &mut njev,
            pivots.as_mut_ptr(),
            qtf.as_mut_ptr(),
            wa1.as_mut_ptr(),
            wa2.as_mut_ptr(),
            wa3.as_mut_ptr(),
            wa4.as_mut_ptr(),
        );
    }
    if let Some(payload) = context.panic {
        resume_unwind(payload);
    }
    let status = match info {
        -3 => return Err("nonfinite Jacobian"),
        -1 => return Err("the residuals are not finite at the start"),
        1 => 2,
        2 => 3,
        3 => 4,
        4 => 1,
        5 => 0,
        6..=8 => return Err("MINPACK reached machine precision before convergence"),
        _ => return Err("MINPACK rejected the problem or callback"),
    };
    fill_jacobian(problem, &x, &residuals, &mut jacobian);
    if !dsplib_core::all_finite(&jacobian) {
        return Err("nonfinite Jacobian");
    }
    let j = Dense {
        rows: m,
        cols: n,
        values: jacobian,
    };
    let gradient = j.transpose_times(&residuals);
    Ok(LeastSquaresFit {
        cost: 0.5 * dot(&residuals, &residuals),
        optimality: gradient
            .iter()
            .fold(0.0, |most, value| most.max(value.abs())),
        x,
        residuals,
        evaluations: nfev as usize,
        status,
    })
}
