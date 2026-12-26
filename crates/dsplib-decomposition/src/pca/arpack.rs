// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Truncated singular value decomposition (SVD) with ARPACK on the smaller Gram operator.

use std::ffi::c_char;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, MatRef, Par};

use super::solvers::{flip_rows, kernel};
use crate::{DspError, Result};
use dsplib_core::invalid;
use dsplib_utils::random::MersenneTwister;

// ARPACK keeps global state between calls, so solves run one at a time.
static ARPACK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// The ARPACK routines as igraph translates them to C. Their integers and
// logicals have 32 bits.
unsafe extern "C" {
    fn igraphdsaupd_(
        ido: *mut i32,
        bmat: *mut c_char,
        n: *mut i32,
        which: *mut c_char,
        nev: *mut i32,
        tol: *mut f64,
        resid: *mut f64,
        ncv: *mut i32,
        v: *mut f64,
        ldv: *mut i32,
        iparam: *mut i32,
        ipntr: *mut i32,
        workspace: *mut f64,
        workl: *mut f64,
        lworkl: *mut i32,
        info: *mut i32,
    ) -> i32;
    fn igraphdseupd_(
        rvec: *mut i32,
        howmny: *mut c_char,
        select: *mut i32,
        d: *mut f64,
        z: *mut f64,
        ldz: *mut i32,
        sigma: *mut f64,
        bmat: *mut c_char,
        n: *mut i32,
        which: *mut c_char,
        nev: *mut i32,
        tol: *mut f64,
        resid: *mut f64,
        ncv: *mut i32,
        v: *mut f64,
        ldv: *mut i32,
        iparam: *mut i32,
        ipntr: *mut i32,
        workspace: *mut f64,
        workl: *mut f64,
        lworkl: *mut i32,
        info: *mut i32,
    ) -> i32;
}

fn multiply(a: MatRef<'_, f64>, x: &[f64], y: &mut [f64]) -> Result<()> {
    matmul(
        MatMut::from_column_major_slice_mut(y, a.nrows(), 1),
        Accum::Replace,
        a,
        MatRef::from_column_major_slice(x, a.ncols(), 1),
        1.0,
        Par::Seq,
    );
    if y.iter().any(|v| !v.is_finite()) {
        return Err(DspError::NonFinite("ARPACK matrix product"));
    }
    Ok(())
}

fn eigenvectors(a: MatRef<'_, f64>, k: usize, seed: u32) -> Result<Mat<f64>> {
    let size = a.ncols();
    if k == 0 || k >= size {
        return Err(invalid("ARPACK requires 0 < k < min(rows, columns)"));
    }
    let overflow = || invalid("PCA workspace exceeds the ARPACK integer range");
    let mut n = i32::try_from(size).map_err(|_| overflow())?;
    let mut nev = k as i32;
    let mut ncv = n.min(nev.saturating_mul(2).saturating_add(1).max(20));
    let mut lworkl = ncv
        .checked_add(8)
        .and_then(|v| v.checked_mul(ncv))
        .ok_or_else(overflow)?;
    let basis_len = n.checked_mul(ncv).ok_or_else(overflow)?;
    let iters = n.checked_mul(10).ok_or_else(overflow)?;
    let mut ldv = n;
    let mut rng = MersenneTwister::new(seed);
    let mut resid: Vec<_> = (0..size).map(|_| 2.0 * rng.random_sample() - 1.0).collect();
    let mut basis = vec![0.0; basis_len as usize];
    let mut workspace = vec![0.0; size * 3];
    let mut workl = vec![0.0; lworkl as usize];
    let mut scratch = vec![0.0; a.nrows()];
    let mut iparam = [0; 11];
    iparam[0] = 1; // Exact shifts.
    iparam[2] = iters;
    iparam[3] = 1; // Block size.
    iparam[6] = 1; // Standard symmetric eigenproblem.
    let mut ipntr = [0; 11];
    let mut bmat = b'I' as c_char;
    let mut which = [b'L' as c_char, b'M' as c_char];
    let mut tol = 0.0;
    let mut ido = 0;
    let mut info = 1; // Use the supplied starting residual.
    // ARPACK retains state between reverse communication calls.
    let _guard = ARPACK_LOCK.lock().map_err(|_| DspError::WorkerPanicked)?;
    loop {
        // SAFETY: All buffers have DSAUPD's required lengths for 0 < nev < ncv <= n.
        // The same allocations remain alive and exclusive until DSEUPD returns.
        unsafe {
            igraphdsaupd_(
                &mut ido,
                &mut bmat,
                &mut n,
                which.as_mut_ptr(),
                &mut nev,
                &mut tol,
                resid.as_mut_ptr(),
                &mut ncv,
                basis.as_mut_ptr(),
                &mut ldv,
                iparam.as_mut_ptr(),
                ipntr.as_mut_ptr(),
                workspace.as_mut_ptr(),
                workl.as_mut_ptr(),
                &mut lworkl,
                &mut info,
            );
        }
        match ido {
            -1 | 1 => {
                let span = |pointer: i32| -> Result<_> {
                    if pointer < 1 || pointer as usize > 2 * size + 1 {
                        return Err(DspError::Kernel("invalid ARPACK workspace offset".into()));
                    }
                    let start = pointer as usize - 1;
                    Ok(start..start + size)
                };
                multiply(a, &workspace[span(ipntr[0])?], &mut scratch)?;
                multiply(a.transpose(), &scratch, &mut workspace[span(ipntr[1])?])?;
            }
            99 => break,
            _ => {
                return Err(DspError::Kernel(format!(
                    "ARPACK returned unexpected IDO={ido}"
                )));
            }
        }
    }
    if info != 0 || iparam[4] != nev {
        return Err(DspError::Kernel(format!(
            "ARPACK dsaupd returned INFO={info} with {} of {k} converged eigenvalues",
            iparam[4]
        )));
    }
    let mut selected = vec![0; ncv as usize];
    let mut values = vec![0.0; k];
    let mut vectors = vec![0.0; size * k];
    let mut ldz = n;
    let mut rvec = 1;
    let mut how = b'A' as c_char;
    let mut sigma = 0.0;
    // SAFETY: DSAUPD converged for all k requested vectors. DSEUPD uses the
    // same workspaces and writes k values and a column-major size by k matrix.
    unsafe {
        igraphdseupd_(
            &mut rvec,
            &mut how,
            selected.as_mut_ptr(),
            values.as_mut_ptr(),
            vectors.as_mut_ptr(),
            &mut ldz,
            &mut sigma,
            &mut bmat,
            &mut n,
            which.as_mut_ptr(),
            &mut nev,
            &mut tol,
            resid.as_mut_ptr(),
            &mut ncv,
            basis.as_mut_ptr(),
            &mut ldv,
            iparam.as_mut_ptr(),
            ipntr.as_mut_ptr(),
            workspace.as_mut_ptr(),
            workl.as_mut_ptr(),
            &mut lworkl,
            &mut info,
        );
    }
    if info != 0 {
        return Err(DspError::Kernel(format!(
            "ARPACK dseupd returned INFO={info}"
        )));
    }
    if vectors.iter().any(|v| !v.is_finite()) {
        return Err(DspError::NonFinite("ARPACK eigenvectors"));
    }
    Ok(MatRef::from_column_major_slice(&vectors, size, k).to_owned())
}

pub(super) fn truncated_svd(
    x: &[f64],
    rows: usize,
    cols: usize,
    k: usize,
    seed: u32,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let x = MatRef::from_row_major_slice(x, rows, cols);
    let a = if rows < cols { x.transpose() } else { x };
    let q = eigenvectors(a, k, seed)?.qr().compute_thin_Q();
    // Reorthogonalize the Ritz vectors before decomposing the projected matrix.
    let svd = (a * &q).thin_svd().map_err(kernel)?;
    let singular_values = svd.S().column_vector().iter().copied().collect();
    let right = if rows < cols {
        svd.U().to_owned()
    } else {
        &q * svd.V()
    };
    let mut components = vec![0.0; k * cols];
    for (index, row) in components.chunks_exact_mut(cols).enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            *value = right[(j, index)];
        }
    }
    flip_rows(&mut components, cols);
    Ok((singular_values, components))
}
