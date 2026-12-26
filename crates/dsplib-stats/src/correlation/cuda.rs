// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Correlations in blocks on an NVIDIA GPU. The single-precision matrix product
//! of cuBLAS computes each block, and kernels compiled at run time reduce it.
//! Only the results per row leave the device.

use std::sync::Arc;
use std::time::Instant;

use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, StridedBatchedConfig};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DeviceRepr, LaunchConfig,
    PushKernelArg, ValidAsZeroBits,
};
use serde::Serialize;

use super::{
    BlockCorrelation, CorrelationRows, EdgeRule, PRODUCT_COLUMNS, Projection, RowCut,
    RowStatistics, RowSummary, SparseRows, Transform,
};
use crate::{DspError, Result};
use dsplib_core::invalid;

const KERNELS: &str = include_str!("kernels.cu");

/// Threads per thread block of every kernel.
const THREADS: u32 = 256;

/// The largest automatic block in rows.
const MAX_BLOCK_ROWS: usize = 8192;

/// Maximum rows per block. Each row needs its own index in the launch grid.
const MAX_GRID_ROWS: usize = 65_535;

/// Device bytes for the float32 partial products of a projection.
const PARTIAL_BYTES: usize = 256 << 20;

/// Frames are padded with zeros to a multiple of this count.
const FRAME_ALIGN: usize = 8;

fn gpu_error(error: impl std::fmt::Debug) -> DspError {
    DspError::Kernel(format!("CUDA correlation: {error:?}"))
}

fn int(v: usize) -> Result<i32> {
    i32::try_from(v).map_err(|_| invalid(format!("{v} exceeds the cuBLAS index range")))
}

fn grid(count: usize) -> Result<u32> {
    u32::try_from(count.div_ceil(THREADS as usize)).map_err(gpu_error)
}

fn launch(x: u32, y: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (x, y, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Device selection and the block size of [`CudaCorrelation`].
#[derive(Debug, Clone, Copy, Default, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CudaCorrelationOptions {
    /// CUDA device index, counting from zero. The default is zero.
    pub device_ordinal: usize,
    /// Maximum rows per block. A positive value sets the limit, capped at 65,535 rows.
    /// The default `None` budgets three quarters of free device memory for up to 8192
    /// rows. Automatic sizes of 32 or more round down to a multiple of 32.
    pub block_rows: Option<usize>,
}

/// Sizes and times of the last call of a [`CudaCorrelation`].
#[derive(Debug, Clone, Default, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct CudaCorrelationReport {
    /// Rows per block.
    pub block_rows: usize,
    /// Number of blocks.
    pub blocks: usize,
    /// Peak size of the tracked device buffers in bytes. This excludes the CUDA context
    /// and memory used internally by cuBLAS.
    pub peak_device_bytes: usize,
    /// Wall time of the input upload in seconds.
    pub upload_seconds: f64,
    /// Device time of the products and the correlations in milliseconds.
    pub correlation_ms: f64,
    /// Device time of the reductions in milliseconds.
    pub reduction_ms: f64,
    /// Wall time of the result downloads in seconds.
    pub download_seconds: f64,
}

struct Functions {
    finish: CudaFunction,
    fisher: CudaFunction,
    exact: CudaFunction,
    square: CudaFunction,
    add_partials: CudaFunction,
    statistics: CudaFunction,
    fisher_sum: CudaFunction,
    mask: CudaFunction,
    largest: CudaFunction,
    count: CudaFunction,
    at_least: CudaFunction,
}

/// Computes row blocks on an NVIDIA GPU in float32 without tensor cores.
/// Rounding near a cut or edge can change the result relative to [`super::CpuCorrelation`].
pub struct CudaCorrelation {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    functions: Functions,
    block_rows: Option<usize>,
    report: CudaCorrelationReport,
    /// Device bytes the buffers of the current call hold.
    held: usize,
}

impl std::fmt::Debug for CudaCorrelation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaCorrelation")
            .field("block_rows", &self.block_rows)
            .field("report", &self.report)
            .finish_non_exhaustive()
    }
}

/// The series on the device.
struct Resident {
    n: usize,
    frames: usize,
    /// Padded frames per row.
    ld: usize,
    x: CudaSlice<f32>,
    /// Samples multiplied by their frame weights. `None` means equal weights.
    xw: Option<CudaSlice<f32>>,
    weights: CudaSlice<f32>,
    norms: CudaSlice<f32>,
    weighted: bool,
    has_norms: bool,
}

/// The partial products and the float64 output rows of one block.
struct Accumulator {
    part: CudaSlice<f32>,
    acc: CudaSlice<f64>,
    /// Output columns per row.
    width: usize,
}

/// Device timing of one block.
struct Timing {
    start: CudaEvent,
    middle: CudaEvent,
    end: CudaEvent,
}

impl CudaCorrelation {
    /// Opens the device and compiles the kernels.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] for a zero block size. Returns
    /// [`DspError::Kernel`] when the driver, cuBLAS or the run-time compiler
    /// NVRTC is missing, or when a device call fails.
    pub fn new(options: &CudaCorrelationOptions) -> Result<Self> {
        if options.block_rows == Some(0) {
            return Err(invalid("CUDA correlation blocks need at least one row"));
        }
        // SAFETY: Library presence probes do not call driver symbols.
        let present = unsafe {
            cudarc::driver::sys::is_culib_present()
                && cudarc::cublas::sys::is_culib_present()
                && cudarc::nvrtc::sys::is_culib_present()
        };
        if !present {
            return Err(gpu_error(
                "the CUDA driver or cuBLAS or NVRTC is unavailable",
            ));
        }
        let context = CudaContext::new(options.device_ordinal).map_err(gpu_error)?;
        let stream = context.new_stream().map_err(gpu_error)?;
        let blas = CudaBlas::new(stream.clone()).map_err(gpu_error)?;
        let module = context
            .load_module(dsplib_core::cuda::compiled_kernel(
                &context,
                KERNELS,
                64 << 20,
            )?)
            .map_err(gpu_error)?;
        let load = |name: &str| module.load_function(name).map_err(gpu_error);
        let functions = Functions {
            finish: load("finish_correlations")?,
            fisher: load("fisher_block")?,
            exact: load("fisher_exact_rows")?,
            square: load("square_values")?,
            add_partials: load("add_partials")?,
            statistics: load("row_statistics")?,
            fisher_sum: load("fisher_sum")?,
            mask: load("mask_edges")?,
            largest: load("edges_largest")?,
            count: load("edges_count")?,
            at_least: load("edges_at_least")?,
        };
        Ok(Self {
            context,
            stream,
            blas,
            functions,
            block_rows: options.block_rows,
            report: CudaCorrelationReport::default(),
            held: 0,
        })
    }

    /// Returns the sizes and times of the last call.
    #[must_use]
    pub fn report(&self) -> &CudaCorrelationReport {
        &self.report
    }

    fn hold(&mut self, bytes: usize) {
        self.held += bytes;
        self.report.peak_device_bytes = self.report.peak_device_bytes.max(self.held);
    }

    fn release<T>(&mut self, buffer: CudaSlice<T>) {
        self.held -= buffer.num_bytes();
    }

    fn upload<T: DeviceRepr>(&mut self, values: &[T]) -> Result<CudaSlice<T>> {
        let buffer = self.stream.clone_htod(values).map_err(gpu_error)?;
        self.hold(buffer.num_bytes());
        Ok(buffer)
    }

    fn zeros<T: DeviceRepr + ValidAsZeroBits>(&mut self, count: usize) -> Result<CudaSlice<T>> {
        let buffer = self.stream.alloc_zeros(count.max(1)).map_err(gpu_error)?;
        self.hold(buffer.num_bytes());
        Ok(buffer)
    }

    fn download<T: DeviceRepr>(&mut self, source: &CudaSlice<T>, target: &mut [T]) -> Result<()> {
        let clock = Instant::now();
        self.stream
            .memcpy_dtoh(&source.slice(..target.len()), target)
            .map_err(gpu_error)?;
        self.report.download_seconds += clock.elapsed().as_secs_f64();
        Ok(())
    }

    fn event(&self) -> Result<CudaEvent> {
        self.stream
            .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(gpu_error)
    }

    fn timed(&mut self, timing: Timing) -> Result<()> {
        timing.end.synchronize().map_err(gpu_error)?;
        self.report.correlation_ms +=
            f64::from(timing.start.elapsed_ms(&timing.middle).map_err(gpu_error)?);
        self.report.reduction_ms +=
            f64::from(timing.middle.elapsed_ms(&timing.end).map_err(gpu_error)?);
        Ok(())
    }

    /// Copies the padded series to the device.
    fn resident(&mut self, rows: &CorrelationRows<'_>) -> Result<Resident> {
        self.report = CudaCorrelationReport::default();
        self.held = 0;
        let clock = Instant::now();
        let n = rows.validate()?;
        let frames = rows.frames;
        let ld = frames.next_multiple_of(FRAME_ALIGN);
        let pad = |weights: Option<&[f32]>| -> Vec<f32> {
            let mut out = vec![0f32; n * ld];
            for (dst, src) in out
                .chunks_exact_mut(ld)
                .zip(rows.values.chunks_exact(frames))
            {
                match weights {
                    Some(w) => dst
                        .iter_mut()
                        .zip(src.iter().zip(w))
                        .for_each(|(d, (v, c))| *d = v * c),
                    None => dst[..frames].copy_from_slice(src),
                }
            }
            out
        };
        let x = self.upload(&pad(None))?;
        let xw = match rows.weights {
            Some(w) => Some(self.upload(&pad(Some(w)))?),
            None => None,
        };
        let weights = self.upload(rows.weights.unwrap_or(&[1.0]))?;
        let norms = self.upload(rows.norms.unwrap_or(&[1.0]))?;
        self.stream.synchronize().map_err(gpu_error)?;
        self.report.upload_seconds = clock.elapsed().as_secs_f64();
        Ok(Resident {
            n,
            frames,
            ld,
            x,
            xw,
            weights,
            norms,
            weighted: rows.weights.is_some(),
            has_norms: rows.norms.is_some(),
        })
    }

    /// Rows per block when each row needs `per_row` device bytes and the call
    /// needs `fixed` more.
    fn rows_per_block(&mut self, n: usize, per_row: usize, fixed: usize) -> Result<usize> {
        let rows = match self.block_rows {
            Some(rows) => rows,
            None => {
                let (free, _) = self.context.mem_get_info().map_err(gpu_error)?;
                let budget = (free / 4 * 3).saturating_sub(fixed);
                let rows = (budget / per_row.max(1)).min(MAX_BLOCK_ROWS);
                if rows == 0 {
                    return Err(gpu_error("not enough free device memory for one row"));
                }
                if rows >= 32 { rows / 32 * 32 } else { rows }
            }
        }
        .min(n)
        .min(MAX_GRID_ROWS);
        self.report.block_rows = rows;
        self.report.blocks = n.div_ceil(rows);
        Ok(rows)
    }

    /// Fills `block` with the correlations of rows `first..first + count`.
    fn correlations(
        &mut self,
        r: &Resident,
        first: usize,
        count: usize,
        block: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let cfg = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: int(r.n)?,
            n: int(count)?,
            k: int(r.ld)?,
            alpha: 1.0f32,
            lda: int(r.ld)?,
            ldb: int(r.ld)?,
            beta: 0.0f32,
            ldc: int(r.n)?,
        };
        let right =
            r.xw.as_ref()
                .unwrap_or(&r.x)
                .slice(first * r.ld..(first + count) * r.ld);
        // SAFETY: x holds n columns of ld values. The view holds count columns from first.
        // The block holds at least n by count values.
        unsafe { self.blas.gemm(cfg, &r.x, &right, block) }.map_err(gpu_error)?;
        let (m, rows, start, norms) = (
            r.n as u64,
            count as u32,
            first as u64,
            i32::from(r.has_norms),
        );
        let mut builder = self.stream.launch_builder(&self.functions.finish);
        builder
            .arg(block)
            .arg(&m)
            .arg(&rows)
            .arg(&start)
            .arg(&r.norms)
            .arg(&norms);
        // SAFETY: The grid covers n columns and count rows. Norms hold n values when used.
        unsafe { builder.launch(launch(grid(r.n)?, rows)) }.map_err(gpu_error)?;
        Ok(())
    }

    /// Writes the Fisher transform of `block` to `z`.
    fn fisher(
        &mut self,
        r: &Resident,
        first: usize,
        count: usize,
        block: &CudaSlice<f32>,
        z: &mut CudaSlice<f32>,
        projection: &Projection<'_>,
    ) -> Result<()> {
        let (m, rows, start) = (r.n as u64, count as u32, first as u64);
        let clamp = projection.fisher.clamp;
        let clamp32 = clamp as f32;
        let limit = projection.fisher.exact_above.unwrap_or(f32::INFINITY);
        let mut builder = self.stream.launch_builder(&self.functions.fisher);
        builder
            .arg(block)
            .arg(&mut *z)
            .arg(&m)
            .arg(&rows)
            .arg(&start)
            .arg(&clamp32)
            .arg(&clamp)
            .arg(&limit);
        // SAFETY: The grid covers n columns and count rows of both buffers.
        unsafe { builder.launch(launch(grid(r.n)?, rows)) }.map_err(gpu_error)?;
        if projection.fisher.exact_above.is_some() {
            let (ld, frames) = (r.ld as u64, r.frames as u32);
            let (weighted, has_norms) = (i32::from(r.weighted), i32::from(r.has_norms));
            let mut builder = self.stream.launch_builder(&self.functions.exact);
            builder
                .arg(block)
                .arg(z)
                .arg(&m)
                .arg(&rows)
                .arg(&start)
                .arg(&r.x)
                .arg(&r.weights)
                .arg(&weighted)
                .arg(&ld)
                .arg(&frames)
                .arg(&r.norms)
                .arg(&has_norms)
                .arg(&clamp)
                .arg(&limit);
            // SAFETY: One warp per block row. Rows of x hold ld values. Weights hold
            // frames values and norms n values when used.
            unsafe { builder.launch(launch(grid(count * 32)?, 1)) }.map_err(gpu_error)?;
        }
        Ok(())
    }

    /// Adds the product of `source` with `matrix` to the output columns from `col0`.
    /// `source` holds `count` columns of `n` values. `matrix` holds `columns` columns.
    fn product(
        &mut self,
        [n, count]: [usize; 2],
        source: &CudaSlice<f32>,
        (matrix, columns): (&CudaSlice<f32>, usize),
        out: &mut Accumulator,
        col0: usize,
    ) -> Result<()> {
        let Accumulator { part, acc, width } = out;
        let width = *width;
        let block = count * columns;
        let group = (part.len() / block).max(1);
        let full = n / PRODUCT_COLUMNS;
        let rest = n % PRODUCT_COLUMNS;
        let gemm = |k: usize| -> Result<GemmConfig<f32>> {
            Ok(GemmConfig {
                transa: cublasOperation_t::CUBLAS_OP_T,
                transb: cublasOperation_t::CUBLAS_OP_N,
                m: int(count)?,
                n: int(columns)?,
                k: int(k)?,
                alpha: 1.0f32,
                lda: int(n)?,
                ldb: int(n)?,
                beta: 0.0f32,
                ldc: int(count)?,
            })
        };
        let mut pieces: Vec<(usize, usize, usize)> = (0..full)
            .step_by(group)
            .map(|q0| (q0 * PRODUCT_COLUMNS, group.min(full - q0), PRODUCT_COLUMNS))
            .collect();
        if rest > 0 {
            pieces.push((full * PRODUCT_COLUMNS, 1, rest));
        }
        for (start, batches, k) in pieces {
            let cfg = StridedBatchedConfig {
                gemm: gemm(k)?,
                batch_size: int(batches)?,
                stride_a: PRODUCT_COLUMNS as i64,
                stride_b: PRODUCT_COLUMNS as i64,
                stride_c: block as i64,
            };
            // SAFETY: Source holds count columns of n values and the matrix holds
            // columns of n values. Each batch reads k rows from start plus its stride.
            // The partial buffer holds at least batches outputs of count by columns values.
            unsafe {
                self.blas.gemm_strided_batched(
                    cfg,
                    &source.slice(start..),
                    &matrix.slice(start..),
                    part,
                )
            }
            .map_err(gpu_error)?;
            let (rows, cols, b, w, c0) = (
                count as u32,
                columns as u32,
                batches as u32,
                width as u32,
                col0 as u32,
            );
            let mut builder = self.stream.launch_builder(&self.functions.add_partials);
            builder
                .arg(&*part)
                .arg(&rows)
                .arg(&cols)
                .arg(&b)
                .arg(&mut *acc)
                .arg(&w)
                .arg(&c0);
            // SAFETY: The grid covers count rows and columns of acc. Partials hold batches blocks.
            unsafe { builder.launch(launch(grid(count)?, cols)) }.map_err(gpu_error)?;
        }
        Ok(())
    }
}

impl BlockCorrelation for CudaCorrelation {
    fn project(
        &mut self,
        rows: &CorrelationRows<'_>,
        projection: &Projection<'_>,
    ) -> Result<Vec<f64>> {
        let r = self.resident(rows)?;
        let n = r.n;
        let width = projection.validate(n)?;
        let mut matrices = Vec::with_capacity(projection.terms.len());
        for term in projection.terms {
            matrices.push(self.upload(term.matrix)?);
        }
        let fisher = projection
            .terms
            .iter()
            .any(|t| t.transform != Transform::Correlation);
        let widest = projection
            .terms
            .iter()
            .map(|t| t.columns)
            .max()
            .unwrap_or(1);
        let per_row = n * 4 * (1 + usize::from(fisher)) + width * 8;
        let rows_per_block = self.rows_per_block(n, per_row, PARTIAL_BYTES)?;
        let part_len = (PARTIAL_BYTES / 4).max(rows_per_block * widest);
        let mut sums = Accumulator {
            part: self.zeros::<f32>(part_len)?,
            acc: self.zeros::<f64>(rows_per_block * width)?,
            width,
        };
        let mut block = self.zeros::<f32>(n * rows_per_block)?;
        let mut z = self.zeros::<f32>(if fisher { n * rows_per_block } else { 0 })?;
        let mut out = vec![0f64; n * width];
        for first in (0..n).step_by(rows_per_block) {
            let count = rows_per_block.min(n - first);
            let start = self.event()?;
            self.correlations(&r, first, count, &mut block)?;
            let middle = self.event()?;
            self.stream.memset_zeros(&mut sums.acc).map_err(gpu_error)?;
            if fisher {
                self.fisher(&r, first, count, &block, &mut z, projection)?;
            }
            // Fisher squared terms square z in place after every other term.
            for squared in [false, true] {
                let mut col0 = 0;
                for (term, matrix) in projection.terms.iter().zip(&matrices) {
                    let source = match term.transform {
                        Transform::Correlation if !squared => &block,
                        Transform::Fisher if !squared => &z,
                        Transform::FisherSquared if squared => &z,
                        _ => {
                            col0 += term.columns;
                            continue;
                        }
                    };
                    self.product([n, count], source, (matrix, term.columns), &mut sums, col0)?;
                    col0 += term.columns;
                }
                if !squared
                    && projection
                        .terms
                        .iter()
                        .any(|t| t.transform == Transform::FisherSquared)
                {
                    let total = (n * count) as u64;
                    let mut builder = self.stream.launch_builder(&self.functions.square);
                    builder.arg(&mut z).arg(&total);
                    // SAFETY: z holds at least n by count values.
                    unsafe { builder.launch(launch(grid(n * count)?, 1)) }.map_err(gpu_error)?;
                }
            }
            let end = self.event()?;
            self.timed(Timing { start, middle, end })?;
            self.download(&sums.acc, &mut out[first * width..(first + count) * width])?;
        }
        Ok(out)
    }

    fn row_statistics(
        &mut self,
        rows: &CorrelationRows<'_>,
        statistics: &RowStatistics<'_>,
    ) -> Result<RowSummary> {
        let r = self.resident(rows)?;
        let n = r.n;
        statistics.validate(n)?;
        let g = statistics.group_count;
        let groups = self.upload(if g == 0 {
            &[0u32][..]
        } else {
            statistics.groups
        })?;
        let listed = statistics.exclude.map_or(0, |e| e.members.len());
        let per_row = n * 4 + 32 + g * 12 + 8 * listed.div_ceil(n) * 2;
        let rows_per_block = self.rows_per_block(n, per_row, 0)?;
        let mut block = self.zeros::<f32>(n * rows_per_block)?;
        let mut cut = self.zeros::<f32>(rows_per_block)?;
        let mut count_d = self.zeros::<u32>(rows_per_block)?;
        let mut sum = self.zeros::<f64>(rows_per_block)?;
        let mut gcount = self.zeros::<u32>(rows_per_block * g)?;
        let mut gsum = self.zeros::<f64>(rows_per_block * g)?;
        let mut summary = RowSummary {
            cut: vec![0.0; n],
            count: vec![0; n],
            sum: vec![0.0; n],
            group_count: g,
            group_counts: vec![0; n * g],
            group_sums: vec![0.0; n * g],
        };
        let (rank, fixed) = match statistics.cut {
            RowCut::Smallest(k) => (u32::try_from(k).map_err(gpu_error)?, 0.0f32),
            RowCut::AtLeast(v) => (0, v),
        };
        for first in (0..n).step_by(rows_per_block) {
            let count = rows_per_block.min(n - first);
            let (offsets, members) = match &statistics.exclude {
                Some(lists) => {
                    let o = &lists.offsets[first..=first + count];
                    let relative: Vec<u64> = o.iter().map(|&v| (v - o[0]) as u64).collect();
                    (
                        self.upload(&relative)?,
                        self.upload(&lists.members[o[0]..o[count]])?,
                    )
                }
                None => (self.zeros::<u64>(1)?, self.zeros::<u32>(1)?),
            };
            let start = self.event()?;
            self.correlations(&r, first, count, &mut block)?;
            let middle = self.event()?;
            let (m, gc, has) = (n as u64, g as u32, i32::from(statistics.exclude.is_some()));
            let mut builder = self.stream.launch_builder(&self.functions.statistics);
            builder
                .arg(&block)
                .arg(&m)
                .arg(&rank)
                .arg(&fixed)
                .arg(&groups)
                .arg(&gc)
                .arg(&offsets)
                .arg(&members)
                .arg(&has)
                .arg(&mut cut)
                .arg(&mut count_d)
                .arg(&mut sum)
                .arg(&mut gcount)
                .arg(&mut gsum);
            // SAFETY: One thread block per block row. Groups hold n masks when used. The
            // block lists index rows of the block and columns below n. Outputs hold count rows.
            unsafe { builder.launch(launch(count as u32, 1)) }.map_err(gpu_error)?;
            let end = self.event()?;
            self.timed(Timing { start, middle, end })?;
            self.download(&cut, &mut summary.cut[first..first + count])?;
            self.download(&count_d, &mut summary.count[first..first + count])?;
            self.download(&sum, &mut summary.sum[first..first + count])?;
            if g > 0 {
                self.download(
                    &gcount,
                    &mut summary.group_counts[first * g..(first + count) * g],
                )?;
                self.download(
                    &gsum,
                    &mut summary.group_sums[first * g..(first + count) * g],
                )?;
            }
            self.release(offsets);
            self.release(members);
        }
        Ok(summary)
    }

    fn masked_edges(
        &mut self,
        rows: &CorrelationRows<'_>,
        rule: EdgeRule,
        mask: Option<super::EdgeMask<'_>>,
    ) -> Result<SparseRows> {
        let r = self.resident(rows)?;
        let n = r.n;
        rule.validate(n)?;
        let exclusions = if let Some(mask) = mask {
            mask.check(n, rule)?;
            let offsets: Vec<_> = mask.excluded.offsets.iter().map(|&i| i as u64).collect();
            Some((
                self.upload(&offsets)?,
                if mask.excluded.members.is_empty() {
                    self.zeros::<u32>(1)?
                } else {
                    self.upload(mask.excluded.members)?
                },
                self.upload(mask.marked)?,
            ))
        } else {
            None
        };
        let per_row = n * 4
            + match rule {
                EdgeRule::Largest(k) => k * 8,
                EdgeRule::AtLeast(_) => 16,
            };
        let rows_per_block = self.rows_per_block(n, per_row, 0)?;
        let mut block = self.zeros::<f32>(n * rows_per_block)?;
        let mut sparse = SparseRows {
            offsets: vec![0],
            ..SparseRows::default()
        };
        let m = n as u64;
        match rule {
            EdgeRule::Largest(k) => {
                let mut columns = self.zeros::<u32>(rows_per_block * k)?;
                let mut values = self.zeros::<f32>(rows_per_block * k)?;
                sparse.columns = vec![0; n * k];
                sparse.values = vec![0.0; n * k];
                let kk = u32::try_from(k).map_err(gpu_error)?;
                for first in (0..n).step_by(rows_per_block) {
                    let count = rows_per_block.min(n - first);
                    let start = self.event()?;
                    self.correlations(&r, first, count, &mut block)?;
                    let middle = self.event()?;
                    let f = first as u64;
                    if let Some((offsets, members, marked)) = &exclusions {
                        let mut builder = self.stream.launch_builder(&self.functions.mask);
                        builder
                            .arg(&mut block)
                            .arg(&m)
                            .arg(&f)
                            .arg(offsets)
                            .arg(members)
                            .arg(marked);
                        // SAFETY: One writer block per row. Lists and flags index resident rows.
                        unsafe { builder.launch(launch(count as u32, 1)) }.map_err(gpu_error)?;
                    }
                    let mut builder = self.stream.launch_builder(&self.functions.largest);
                    builder
                        .arg(&block)
                        .arg(&m)
                        .arg(&f)
                        .arg(&kk)
                        .arg(&mut columns)
                        .arg(&mut values);
                    // SAFETY: One thread block per block row. Outputs hold count rows of k entries.
                    unsafe { builder.launch(launch(count as u32, 1)) }.map_err(gpu_error)?;
                    let end = self.event()?;
                    self.timed(Timing { start, middle, end })?;
                    self.download(
                        &columns,
                        &mut sparse.columns[first * k..(first + count) * k],
                    )?;
                    self.download(&values, &mut sparse.values[first * k..(first + count) * k])?;
                }
                sparse.offsets = (0..=n).map(|a| a * k).collect();
            }
            EdgeRule::AtLeast(limit) => {
                let mut counts = self.zeros::<u32>(rows_per_block)?;
                let mut host = vec![0u32; rows_per_block];
                let mut columns = self.zeros::<u32>(1)?;
                let mut values = self.zeros::<f32>(1)?;
                for first in (0..n).step_by(rows_per_block) {
                    let count = rows_per_block.min(n - first);
                    let start = self.event()?;
                    self.correlations(&r, first, count, &mut block)?;
                    let middle = self.event()?;
                    let f = first as u64;
                    if let Some((offsets, members, marked)) = &exclusions {
                        let mut builder = self.stream.launch_builder(&self.functions.mask);
                        builder
                            .arg(&mut block)
                            .arg(&m)
                            .arg(&f)
                            .arg(offsets)
                            .arg(members)
                            .arg(marked);
                        // SAFETY: One writer block per row. Lists and flags index resident rows.
                        unsafe { builder.launch(launch(count as u32, 1)) }.map_err(gpu_error)?;
                    }
                    let mut builder = self.stream.launch_builder(&self.functions.count);
                    builder
                        .arg(&block)
                        .arg(&m)
                        .arg(&f)
                        .arg(&limit)
                        .arg(&mut counts);
                    // SAFETY: One thread block per block row. Counts hold count values.
                    unsafe { builder.launch(launch(count as u32, 1)) }.map_err(gpu_error)?;
                    self.download(&counts, &mut host[..count])?;
                    let mut offsets = Vec::with_capacity(count + 1);
                    let mut total = 0u64;
                    for &c in &host[..count] {
                        offsets.push(total);
                        total += u64::from(c);
                    }
                    let total = total as usize;
                    let offsets_d = self.upload(&offsets)?;
                    if columns.len() < total {
                        let old = std::mem::replace(&mut columns, self.zeros::<u32>(total)?);
                        self.release(old);
                        let old = std::mem::replace(&mut values, self.zeros::<f32>(total)?);
                        self.release(old);
                    }
                    let mut builder = self.stream.launch_builder(&self.functions.at_least);
                    builder
                        .arg(&block)
                        .arg(&m)
                        .arg(&f)
                        .arg(&limit)
                        .arg(&offsets_d)
                        .arg(&mut columns)
                        .arg(&mut values);
                    // SAFETY: Offsets hold the start of each block row. Outputs hold total entries.
                    unsafe { builder.launch(launch(count as u32, 1)) }.map_err(gpu_error)?;
                    let end = self.event()?;
                    self.timed(Timing { start, middle, end })?;
                    let at = sparse.columns.len();
                    sparse.columns.resize(at + total, 0);
                    sparse.values.resize(at + total, 0.0);
                    if total > 0 {
                        self.download(&columns, &mut sparse.columns[at..])?;
                        self.download(&values, &mut sparse.values[at..])?;
                    }
                    self.release(offsets_d);
                    sparse
                        .offsets
                        .extend(host[..count].iter().scan(at, |s, &c| {
                            *s += c as usize;
                            Some(*s)
                        }));
                }
            }
        }
        sparse.check_edges()
    }
}

/// Two row-major matrices of centered unit rows with a common frame count.
pub struct SourceTargetRows<'a> {
    /// Source rows in the order that the output will report them.
    pub sources: &'a [f32],
    /// Rows to correlate against each source.
    pub targets: &'a [f32],
    /// Number of samples per row in both matrices. Must be positive.
    pub frames: usize,
}

impl CudaCorrelation {
    /// Sums the Fisher-transformed correlations of source and target rows over several pairs.
    ///
    /// Each Fisher value is clipped to `[-limit, limit]` before the sum. Use a finite,
    /// positive `limit`. The frame count can differ between pairs.
    ///
    /// # Output
    ///
    /// `consume` receives consecutive source rows with one value per target. Each call gets
    /// at most `block_rows` rows. Use a positive `block_rows`. A later block can fail.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] for inconsistent shapes, invalid settings or a
    /// nonfinite input. Returns [`DspError::Kernel`] when a device call fails.
    pub fn fisher_cross(
        &mut self,
        pairs: &[SourceTargetRows<'_>],
        limit: f32,
        block_rows: usize,
        mut consume: impl FnMut(&[f32]),
    ) -> Result<()> {
        let first = pairs
            .first()
            .ok_or_else(|| invalid("expected at least one pair of matrices"))?;
        if first.frames == 0 || !(limit > 0. && limit.is_finite()) || block_rows == 0 {
            return Err(invalid("invalid frame count or Fisher settings"));
        }
        let n = first.targets.len() / first.frames;
        let m = first.sources.len() / first.frames;
        if n == 0 || m == 0 || int(n).is_err() || int(m).is_err() {
            return Err(invalid("invalid cross-correlation dimensions"));
        }
        let block = block_rows.min(m).min(MAX_GRID_ROWS);
        let size = n
            .checked_mul(block)
            .ok_or_else(|| invalid("cross-correlation block size overflow"))?;
        let mut device = Vec::new();
        for s in pairs {
            if s.frames == 0
                || s.frames.checked_mul(m) != Some(s.sources.len())
                || s.frames.checked_mul(n) != Some(s.targets.len())
                || !s.sources.iter().chain(s.targets).all(|v| v.is_finite())
            {
                return Err(invalid("inconsistent or nonfinite cross-correlation input"));
            }
            device.push((
                int(s.frames)?,
                self.upload(s.targets)?,
                self.upload(s.sources)?,
            ));
        }
        let mut part = self.zeros::<f32>(size)?;
        let mut total = self.zeros::<f32>(size)?;
        let mut host = vec![0.; size];
        for start in (0..m).step_by(block) {
            let count = block.min(m - start);
            for (index, (ld, x, y)) in device.iter().enumerate() {
                let cfg = GemmConfig {
                    transa: cublasOperation_t::CUBLAS_OP_T,
                    transb: cublasOperation_t::CUBLAS_OP_N,
                    m: int(n)?,
                    n: int(count)?,
                    k: *ld,
                    alpha: 1f32,
                    lda: *ld,
                    ldb: *ld,
                    beta: 0f32,
                    ldc: int(n)?,
                };
                let a = start * (*ld as usize);
                let right = y.slice(a..a + count * (*ld as usize));
                // SAFETY: Columns span the checked matrices. The whole block fits in the output.
                unsafe { self.blas.gemm(cfg, x, &right, &mut part) }.map_err(gpu_error)?;
                let length = (count * n) as u64;
                let reset = i32::from(index == 0);
                let mut builder = self.stream.launch_builder(&self.functions.fisher_sum);
                builder
                    .arg(&part)
                    .arg(&length)
                    .arg(&limit)
                    .arg(&reset)
                    .arg(&mut total);
                // SAFETY: The kernel checks the element index against the active block length.
                unsafe { builder.launch(launch(grid(count * n)?, 1)) }.map_err(gpu_error)?;
            }
            self.download(&total, &mut host[..count * n])?;
            consume(&host[..count * n]);
        }
        for (_, x, y) in device {
            self.release(x);
            self.release(y);
        }
        self.release(part);
        self.release(total);
        Ok(())
    }
}

/// Row blocks of a fixed single-precision design matrix resident on a CUDA device.
pub struct CudaDesignMatrix {
    stream: Arc<CudaStream>,
    blas: CudaBlas,
    blocks: Vec<(usize, CudaSlice<f32>)>,
    cols: usize,
    rows: usize,
}

impl CudaDesignMatrix {
    /// Uploads nonempty row-major blocks with the same positive number of columns.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] for a zero column count, an incomplete or
    /// nonfinite row, or no rows. Returns [`DspError::Kernel`] when a device call fails.
    pub fn new<'a>(
        device: usize,
        cols: usize,
        blocks: impl IntoIterator<Item = &'a [f32]>,
    ) -> Result<Self> {
        if cols == 0 {
            return Err(invalid("expected positive design width"));
        }
        int(cols)?;
        let context = CudaContext::new(device).map_err(gpu_error)?;
        let stream = context.default_stream();
        let blas = CudaBlas::new(stream.clone()).map_err(gpu_error)?;
        let mut rows = 0usize;
        let mut resident = Vec::new();
        for x in blocks {
            if x.is_empty() || !x.len().is_multiple_of(cols) || x.iter().any(|v| !v.is_finite()) {
                return Err(invalid("expected complete finite design rows"));
            }
            let n = x.len() / cols;
            int(n)?;
            rows = rows
                .checked_add(n)
                .ok_or_else(|| invalid("too many design rows"))?;
            resident.push((n, stream.clone_htod(x).map_err(gpu_error)?));
        }
        if rows == 0 {
            return Err(invalid("empty design matrix"));
        }
        Ok(Self {
            stream,
            blas,
            blocks: resident,
            cols,
            rows,
        })
    }

    /// Multiplies the design matrix or its transpose by a row-major matrix of `k`
    /// columns. Returns a row-major product. `k` must be positive.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] for inconsistent dimensions or a nonfinite
    /// value. Returns [`DspError::Kernel`] when a device call fails.
    pub fn multiply(&self, transpose: bool, right: &[f32], k: usize) -> Result<Vec<f32>> {
        let (inputs, outputs) = if transpose {
            (self.rows, self.cols)
        } else {
            (self.cols, self.rows)
        };
        if k == 0
            || inputs.checked_mul(k) != Some(right.len())
            || right.iter().any(|v| !v.is_finite())
        {
            return Err(invalid("invalid right matrix for design product"));
        }
        let size = outputs
            .checked_mul(k)
            .ok_or_else(|| invalid("design product overflow"))?;
        let width = int(k)?;
        let x = self.stream.clone_htod(right).map_err(gpu_error)?;
        let mut product = self.stream.alloc_zeros::<f32>(size).map_err(gpu_error)?;
        let mut start = 0;
        for &(rows, ref block) in &self.blocks {
            let (shared, n) = if transpose {
                (rows, self.cols)
            } else {
                (self.cols, rows)
            };
            let cfg = GemmConfig {
                transa: cublasOperation_t::CUBLAS_OP_N,
                transb: if transpose {
                    cublasOperation_t::CUBLAS_OP_T
                } else {
                    cublasOperation_t::CUBLAS_OP_N
                },
                m: width,
                n: int(n)?,
                k: int(shared)?,
                alpha: 1f32,
                lda: width,
                ldb: int(self.cols)?,
                beta: if transpose && start > 0 { 1f32 } else { 0f32 },
                ldc: width,
            };
            let offset = if transpose { start * k } else { 0 };
            let a = x.slice(offset..offset + shared * k);
            let dest = if transpose { 0 } else { start * k };
            let mut out = product.slice_mut(dest..dest + n * k);
            // SAFETY: cuBLAS sees transposed row-major products. Each view spans one checked block.
            unsafe { self.blas.gemm(cfg, &a, block, &mut out) }.map_err(gpu_error)?;
            start += rows;
        }
        self.stream.clone_dtoh(&product).map_err(gpu_error)
    }
}
