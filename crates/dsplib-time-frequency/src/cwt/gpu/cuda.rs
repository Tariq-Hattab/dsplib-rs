// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The continuous wavelet transform (CWT) with CUDA and cuFFT, in double precision (FP64).
//! The wavelet responses and the cone of influence are computed on the host.
//! The memory limits do not cover the driver's own allocations.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use cudarc::cufft::{result as fft, sys as fft_sys};
use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut,
    LaunchConfig, PushKernelArg,
};
use num_complex::Complex;
use serde::Serialize;

use crate::coefficients::validate_block;
use crate::cwt::gpu;
use crate::cwt::gpu::geometry::GpuCwtPipelineOptions;
use crate::cwt::gpu::statistics::GpuCwtStatistics;
use crate::cwt::gpu::{GpuBatch, GpuDriver, GpuGeometry, GpuHostScratch, GpuInput, GpuOverlap};
use crate::{CwtPlan, DspError, Planar, Result, TimeFrequencySink};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;

/// Device selection and limits of a CUDA CWT executor.
#[derive(Debug, Clone, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CudaCwtOptions {
    /// Select the device by its CUDA number. OpenCL numbers devices separately.
    pub device_ordinal: usize,
    /// With `Some`, the selected device must have this unique identifier (UUID).
    pub expected_device_uuid: Option<[u8; 16]>,
    /// Set a positive number of scales per FFT batch. The frequency count caps this value.
    pub batch_scales: usize,
    /// Threads per block of the product and crop kernels. Positive and within
    /// the device limit.
    pub threads_per_block: u32,
    /// Largest device memory in bytes for the numeric arrays and the FFT
    /// workspace.
    pub max_device_bytes: u64,
    /// Largest pinned host memory and host scratch in bytes. Also caps the
    /// compiled kernel image.
    pub max_host_bytes: u64,
    /// Batch sizes and queue depth.
    pub pipeline: GpuCwtPipelineOptions,
}

/// The device and the resolved sizes of a CUDA CWT executor.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct CudaCwtInfo {
    /// Device name.
    pub name: String,
    /// Device UUID.
    pub uuid: [u8; 16],
    /// Scales per FFT batch, after the cap.
    pub batch_scales: usize,
    /// Device bytes of the numeric arrays and the FFT workspace.
    pub numeric_device_bytes: u64,
    /// Bytes of pinned host memory and host scratch.
    pub numeric_host_bytes: u64,
    /// Bytes of the cuFFT workspace.
    pub fft_workspace_bytes: usize,
    /// The cuFFT library version.
    pub cufft_version: i32,
    /// The pipeline options, after the caps to the plan.
    pub pipeline: GpuCwtPipelineOptions,
}

fn gpu_error(error: impl std::fmt::Display) -> DspError {
    DspError::Kernel(format!("CUDA CWT: {error}"))
}

struct FftPlan {
    handle: fft_sys::cufftHandle,
    stream: Arc<CudaStream>,
}
impl FftPlan {
    fn new(n: usize, batch: usize, stream: Arc<CudaStream>) -> Result<(Self, usize)> {
        let n = i32::try_from(n).map_err(gpu_error)?;
        let batch = i32::try_from(batch).map_err(gpu_error)?;
        stream.context().bind_to_thread().map_err(gpu_error)?;
        let handle = fft::create().map_err(gpu_error)?;
        let plan = Self { handle, stream };
        // SAFETY: This live plan, held uniquely, is initialized in its stream's
        // current context. Workspace auto-allocation is disabled before planning.
        let work = unsafe {
            fft::set_auto_allocation(handle, false).map_err(gpu_error)?;
            fft::set_stream(handle, plan.stream.cu_stream() as _).map_err(gpu_error)?;
            fft::make_plan_1d(handle, n, fft_sys::cufftType::CUFFT_Z2Z, batch).map_err(gpu_error)?
        };
        Ok((plan, work))
    }

    fn set_workspace(&self, workspace: &mut CudaSlice<u8>) -> Result<()> {
        let (pointer, _record) = workspace.device_ptr_mut(&self.stream);
        // SAFETY: Workspace allocation was sized from both plans' reported work
        // requirements. Both plans use the same ordered stream, never concurrently.
        unsafe { fft::set_work_area(self.handle, pointer as _).map_err(gpu_error) }
    }

    fn execute(&self, buffer: &mut CudaSlice<fft_sys::double2>, inverse: bool) -> Result<()> {
        self.stream.context().bind_to_thread().map_err(gpu_error)?;
        let (pointer, _record) = buffer.device_ptr_mut(&self.stream);
        // SAFETY: Caller supplies this plan's exact n*batch elements. Z2Z
        // permits in-place execution. Allocation and plan outlive stream work.
        unsafe {
            fft::exec_z2z(
                self.handle,
                pointer as _,
                pointer as _,
                if inverse { 1 } else { -1 },
            )
            .map_err(gpu_error)
        }
    }

    fn close(&mut self) -> Result<()> {
        if self.handle != 0 {
            self.stream.synchronize().map_err(gpu_error)?;
            self.stream.context().bind_to_thread().map_err(gpu_error)?;
            // SAFETY: This is the only live handle. The stream has finished. No work remains.
            unsafe {
                fft::destroy(self.handle).map_err(gpu_error)?;
            }
            self.handle = 0;
        }
        Ok(())
    }
}
impl Drop for FftPlan {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            eprintln!("CUDA CWT plan cleanup failed: {error}");
        }
    }
}

const PRODUCT: &str = r#"
extern "C" __global__ void wavelet_product(const double2 *spectrum,
    const double2 *responses, double2 *product, unsigned long long n,
    unsigned long long scales, unsigned long long offset,
    unsigned long long count, unsigned long long channels, unsigned long long total) {
    unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i<total) {
        unsigned long long row=i/n, f=row%scales, c=row/scales;
        if (f<count && c<channels) {
            double2 a=spectrum[c*n+i%n], b=responses[(offset+f)*n+i%n];
            product[i].x=a.x*b.x-a.y*b.y;
            product[i].y=a.x*b.y+a.y*b.x;
        } else { product[i].x=0.0; product[i].y=0.0; }
    }
}
extern "C" __global__ void compact_coefficients(const double2 *product,
    double2 *output, unsigned long long n, unsigned long long samples,
    unsigned long long pad, unsigned long long total, double reciprocal) {
    unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i<total) {
        double2 a=product[(i/samples)*n+pad+i%samples];
        output[i].x=a.x*reciprocal; output[i].y=a.y*reciprocal;
    }
}
"#;

struct EventPair {
    start: CudaEvent,
    end: CudaEvent,
}
impl EventPair {
    fn milliseconds(&self) -> Result<f64> {
        self.end.synchronize().map_err(gpu_error)?;
        Ok(self.start.elapsed_ms(&self.end).map_err(gpu_error)? as f64)
    }
}
fn timing(stream: &CudaStream) -> Result<CudaEvent> {
    stream
        .record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(gpu_error)
}

/// Pinned host memory that the CPU can cache. The `alloc_pinned` of cudarc allocates
/// write-combined memory, which does not suit CPU reads of downloaded coefficients.
/// This type calls the allocation and copy functions of the driver.
struct PinnedBuffer {
    pointer: std::ptr::NonNull<Complex<f64>>,
    length: usize,
    context: Arc<CudaContext>,
    fence: Option<CudaEvent>,
}
impl PinnedBuffer {
    fn new(context: Arc<CudaContext>, length: usize) -> Result<Self> {
        let bytes = length
            .checked_mul(16)
            .filter(|v| *v < isize::MAX as usize)
            .ok_or_else(|| invalid("CUDA pinned allocation overflows"))?;
        context.bind_to_thread().map_err(gpu_error)?;
        // SAFETY: The size is positive and within the memory limit. Flags of zero let
        // the CPU cache the allocated memory.
        let pointer =
            unsafe { cudarc::driver::result::malloc_host(bytes, 0) }.map_err(gpu_error)?;
        let pointer = std::ptr::NonNull::new(pointer.cast::<Complex<f64>>())
            .ok_or_else(|| invalid("CUDA pinned allocation returned null"))?;
        // SAFETY: Exclusive fresh allocation. Initialize all FP64 bits before
        // constructing slices. Complex<f64> is repr(C), zero is valid.
        unsafe {
            std::ptr::write_bytes(pointer.as_ptr(), 0, length);
        }
        Ok(Self {
            pointer,
            length,
            context,
            fence: None,
        })
    }
    fn wait(&self) -> Result<()> {
        if let Some(event) = &self.fence {
            event.synchronize().map_err(gpu_error)?;
        }
        Ok(())
    }
    fn values(&self) -> Result<&[Complex<f64>]> {
        self.wait()?;
        // SAFETY: Initialized pages this buffer holds. `wait` has completed all device access.
        Ok(unsafe { std::slice::from_raw_parts(self.pointer.as_ptr(), self.length) })
    }
    fn values_mut(&mut self) -> Result<&mut [Complex<f64>]> {
        self.wait()?;
        // SAFETY: Exclusive pages. Previous asynchronous copies have completed.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.pointer.as_ptr(), self.length) })
    }
    fn upload(
        &mut self,
        stream: &CudaStream,
        target: &mut CudaSlice<fft_sys::double2>,
    ) -> Result<()> {
        self.wait()?;
        let (pointer, _record) = target.device_ptr_mut(stream);
        // SAFETY: Matching 16-byte complex layouts and exact allocation lengths.
        // Pinned pages stay alive and cannot be modified until the recorded event completes.
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                pointer,
                std::slice::from_raw_parts(self.pointer.as_ptr(), self.length),
                stream.cu_stream(),
            )
        }
        .map_err(gpu_error)?;
        self.fence = Some(stream.record_event(None).map_err(gpu_error)?);
        Ok(())
    }
    fn download(
        &mut self,
        stream: &CudaStream,
        source: &CudaSlice<fft_sys::double2>,
    ) -> Result<EventPair> {
        self.wait()?;
        let (pointer, _record) = source.device_ptr(stream);
        let start = timing(stream)?;
        // SAFETY: Exact compact output length. The unique pinned destination stays held until
        // the recorded event completes. The `device_ptr` guard orders the copy after the
        // work that writes `source`.
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                std::slice::from_raw_parts_mut(self.pointer.as_ptr(), self.length),
                pointer,
                stream.cu_stream(),
            )
        }
        .map_err(gpu_error)?;
        let end = timing(stream)?;
        self.fence = Some(stream.record_event(None).map_err(gpu_error)?);
        Ok(EventPair { start, end })
    }
}
impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        // Wait for the whole context. A copy may be queued without an event when
        // recording the event failed.
        if let Err(error) = self.context.synchronize() {
            eprintln!("CUDA wait failed, so pinned host memory was not released: {error}");
            return;
        }
        // SAFETY: Original allocation, no device use remains, held uniquely.
        if let Err(error) =
            unsafe { cudarc::driver::result::free_host(self.pointer.as_ptr().cast()) }
        {
            eprintln!("CUDA pinned page release failed: {error}");
        }
    }
}

struct OutputSlot {
    product: CudaSlice<fft_sys::double2>,
    compact: CudaSlice<fft_sys::double2>,
    host: PinnedBuffer,
    compute_timing: Option<EventPair>,
    download_timing: Option<EventPair>,
}

/// Transforms batches of channels and scales on a CUDA device.
///
/// [`CwtPlan::cuda_executor`] builds the executor. Responses and spectra stay
/// on the device. A fixed ring of buffers holds the output.
pub struct CudaCwtExecutor<'a> {
    plan: &'a CwtPlan,
    geometry: GpuGeometry,
    forward: FftPlan,
    inverse: FftPlan,
    workspace: CudaSlice<u8>,
    compute: Arc<CudaStream>,
    upload: Arc<CudaStream>,
    download: Arc<CudaStream>,
    product_kernel: CudaFunction,
    compact_kernel: CudaFunction,
    spectrum: CudaSlice<fft_sys::double2>,
    responses: CudaSlice<fft_sys::double2>,
    input_host: PinnedBuffer,
    response_host: PinnedBuffer,
    slots: Vec<OutputSlot>,
    scratch: GpuHostScratch,
    resident_window: Option<usize>,
    prepared: bool,
    threads: u32,
    info: CudaCwtInfo,
    statistics: GpuCwtStatistics,
    origin: Option<CudaEvent>,
    overlap: GpuOverlap,
}
impl<'a> CudaCwtExecutor<'a> {
    pub(crate) fn new(plan: &'a CwtPlan, options: &CudaCwtOptions) -> Result<Self> {
        let geometry = GpuGeometry::new(plan, options.batch_scales, options.pipeline)?;
        if options.threads_per_block == 0 {
            return Err(invalid("`threads_per_block` must be positive"));
        }
        let host_bytes = geometry.host_bytes()?;
        if host_bytes > options.max_host_bytes {
            return Err(invalid(
                "the CUDA pinned buffers and scratch exceed `max_host_bytes`",
            ));
        }
        // SAFETY: Library presence probes do not call driver symbols.
        let present = unsafe {
            cudarc::driver::sys::is_culib_present()
                && fft_sys::is_culib_present()
                && cudarc::nvrtc::sys::is_culib_present()
        };
        if !present {
            return Err(gpu_error("CUDA driver, cuFFT or NVRTC is unavailable"));
        }
        let context = CudaContext::new(options.device_ordinal).map_err(gpu_error)?;
        let uuid = context.uuid().map_err(gpu_error)?.bytes.map(|b| b as u8);
        if options
            .expected_device_uuid
            .is_some_and(|expected| expected != uuid)
        {
            return Err(gpu_error("CUDA device UUID differs from selection"));
        }
        let maximum = context
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            )
            .map_err(gpu_error)?;
        if options.threads_per_block > maximum as u32 {
            return Err(invalid("`threads_per_block` exceeds the device limit"));
        }
        let compute = context.new_stream().map_err(gpu_error)?;
        let upload = context.new_stream().map_err(gpu_error)?;
        let download = context.new_stream().map_err(gpu_error)?;
        let rows = geometry
            .channels
            .checked_mul(geometry.scales)
            .ok_or_else(|| invalid("CUDA FFT batch overflows"))?;
        let numeric_values = geometry.device_values()?;
        check_array_bytes(numeric_values, 16, options.max_device_bytes, "CUDA arrays")?;
        let (forward, forward_work) = FftPlan::new(geometry.n, geometry.channels, compute.clone())?;
        let (inverse, inverse_work) = FftPlan::new(geometry.n, rows, compute.clone())?;
        let work = forward_work.max(inverse_work).max(1);
        let device_bytes = (numeric_values as u64)
            .checked_mul(16)
            .and_then(|v| v.checked_add(work as u64))
            .ok_or_else(|| invalid("CUDA device budget overflows"))?;
        if device_bytes > options.max_device_bytes {
            return Err(invalid(
                "the CUDA arrays and FFT workspace exceed `max_device_bytes`",
            ));
        }
        let mut workspace = compute.alloc_zeros::<u8>(work).map_err(gpu_error)?;
        forward.set_workspace(&mut workspace)?;
        inverse.set_workspace(&mut workspace)?;
        let module = context
            .load_module(dsplib_core::cuda::compiled_kernel(
                &context,
                PRODUCT,
                options.max_host_bytes,
            )?)
            .map_err(gpu_error)?;
        let product_kernel = module.load_function("wavelet_product").map_err(gpu_error)?;
        let compact_kernel = module
            .load_function("compact_coefficients")
            .map_err(gpu_error)?;
        let mut slots = Vec::with_capacity(geometry.slots);
        for _ in 0..geometry.slots {
            slots.push(OutputSlot {
                product: compute
                    .alloc_zeros(geometry.product_values)
                    .map_err(gpu_error)?,
                compact: compute
                    .alloc_zeros(geometry.output_values)
                    .map_err(gpu_error)?,
                host: PinnedBuffer::new(context.clone(), geometry.output_values)?,
                compute_timing: None,
                download_timing: None,
            });
        }
        let info = CudaCwtInfo {
            name: context.name().map_err(gpu_error)?,
            uuid,
            batch_scales: geometry.scales,
            numeric_device_bytes: device_bytes,
            numeric_host_bytes: host_bytes,
            fft_workspace_bytes: work,
            cufft_version: fft::get_version().map_err(gpu_error)?,
            pipeline: GpuCwtPipelineOptions {
                channel_batch: geometry.channels,
                in_flight_batches: geometry.slots,
                resident_response_scales: geometry.resident,
            },
        };
        let mut executor = Self {
            plan,
            geometry,
            forward,
            inverse,
            workspace,
            compute: compute.clone(),
            upload,
            download,
            product_kernel,
            compact_kernel,
            spectrum: compute
                .alloc_zeros(geometry.spectrum_values)
                .map_err(gpu_error)?,
            responses: compute
                .alloc_zeros(geometry.response_values)
                .map_err(gpu_error)?,
            input_host: PinnedBuffer::new(context.clone(), geometry.spectrum_values)?,
            response_host: PinnedBuffer::new(context, geometry.response_values)?,
            slots,
            scratch: GpuHostScratch::new(plan, geometry),
            resident_window: None,
            prepared: false,
            threads: options.threads_per_block,
            info,
            statistics: GpuCwtStatistics::default(),
            origin: None,
            overlap: GpuOverlap::new(geometry.slots),
        };
        if geometry.resident == plan.options.frequencies_hz.len() {
            executor.responses(0, geometry.resident)?;
            executor.upload.synchronize().map_err(gpu_error)?;
        }
        Ok(executor)
    }
    /// The device and the resolved sizes.
    pub fn info(&self) -> &CudaCwtInfo {
        &self.info
    }
    /// Counters and timings of the last transform.
    pub fn statistics(&self) -> &GpuCwtStatistics {
        &self.statistics
    }
    /// Returns the cache key of `input` under the plan, the device and the batch
    /// settings.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`CwtPlan::cache_key`]. Returns
    /// [`DspError::Kernel`] when the description cannot be serialized.
    #[cfg(feature = "arrow")]
    pub fn cache_key(&self, input: Planar<'_>) -> Result<String> {
        let description = serde_json::to_vec(&(
            "cwt-cufft-fp64-resident-pipeline-v2",
            self.plan.cache_key(input)?,
            self.info.cufft_version,
            self.info.uuid,
            self.info.batch_scales,
            self.info.pipeline,
        ))
        .map_err(gpu_error)?;
        Ok(crate::time_frequency_cache_key(&[], &description))
    }
    /// Uploads `input` and replaces the input held on the device. Repeated prepared
    /// transforms do not upload the samples again. The device keeps its own copy.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set. Returns
    /// [`DspError::Invalid`] when `input` does not have the plan's shape
    /// or when the plan has more channels than one channel batch. Returns
    /// [`DspError::NonFinite`] when `input` holds a NaN or infinite value.
    /// Returns [`DspError::Kernel`] when the upload or the forward FFT
    /// fails.
    pub fn prepare_input(&mut self, input: Planar<'_>, cancel: &AtomicBool) -> Result<()> {
        self.prepared = false;
        cancelled(cancel)?;
        let input = validate_block(input, self.plan.channels, self.plan.samples)?;
        if self.plan.channels > self.geometry.channels {
            return Err(invalid("a prepared input must fit in one channel batch"));
        }
        self.channels(input)?;
        self.prepared = true;
        Ok(())
    }
    /// Writes the CWT of the input from [`CudaCwtExecutor::prepare_input`] to
    /// `sink`, then finishes the sink.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when no input is prepared. Otherwise
    /// returns the errors of [`CudaCwtExecutor::transform_to`].
    pub fn transform_prepared_to(
        &mut self,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()> {
        if !self.prepared {
            return Err(invalid("CUDA input has not been prepared"));
        }
        gpu::run(
            self,
            self.plan,
            self.geometry,
            GpuInput::Prepared,
            sink,
            cancel,
        )
    }
    /// Writes the CWT of planar `input` to `sink`, then finishes the
    /// sink. Clears the prepared input.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Cancelled`] when `cancel` is set. Returns
    /// [`DspError::Invalid`] when `input` does not have the
    /// plan's shape. Returns [`DspError::NonFinite`] when `input` or a coefficient
    /// is not finite. Returns [`DspError::Kernel`] when a CUDA call fails.
    /// Returns the errors of `sink` and of the wavelet response.
    pub fn transform_to(
        &mut self,
        input: Planar<'_>,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()> {
        self.prepared = false;
        gpu::run(
            self,
            self.plan,
            self.geometry,
            GpuInput::Samples(input),
            sink,
            cancel,
        )
    }
    /// Like [`CudaCwtExecutor::transform_to`], reading each channel batch
    /// from `source`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the channel or sample count of
    /// `source` differs from the plan. Returns the error of `source` when a
    /// read from it fails. Otherwise returns the errors of
    /// [`CudaCwtExecutor::transform_to`].
    pub fn transform_source_to(
        &mut self,
        source: &mut dyn dsplib_core::stream::SampleSource,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()> {
        self.prepared = false;
        gpu::run(
            self,
            self.plan,
            self.geometry,
            GpuInput::Source(source),
            sink,
            cancel,
        )
    }
    /// Waits for the queued device work and releases the FFT plans.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Kernel`] when the wait or a plan release fails.
    pub fn close(mut self) -> Result<()> {
        self.drain()?;
        self.forward.close()?;
        self.inverse.close()?;
        // Workspace stays held until both cuFFT plans have closed.
        let _ = &self.workspace;
        Ok(())
    }
}
impl GpuDriver for CudaCwtExecutor<'_> {
    fn begin(&mut self) -> Result<()> {
        self.statistics = GpuCwtStatistics::default();
        self.overlap.clear();
        self.origin = Some(timing(&self.compute)?);
        Ok(())
    }
    fn channels(&mut self, input: &[f64]) -> Result<()> {
        self.scratch.channels(
            self.plan,
            input,
            self.geometry,
            self.input_host.values_mut()?,
        )?;
        self.input_host.upload(&self.upload, &mut self.spectrum)?;
        self.compute.join(&self.upload).map_err(gpu_error)?;
        self.forward.execute(&mut self.spectrum, false)?;
        self.statistics.input_upload_bytes += self.geometry.spectrum_values as u64 * 16;
        Ok(())
    }
    fn responses(&mut self, first: usize, count: usize) -> Result<()> {
        if self.resident_window == Some(first) {
            return Ok(());
        }
        self.scratch.responses(
            self.plan,
            first,
            count,
            self.geometry,
            self.response_host.values_mut()?,
        )?;
        self.response_host
            .upload(&self.upload, &mut self.responses)?;
        self.compute.join(&self.upload).map_err(gpu_error)?;
        self.resident_window = Some(first);
        self.statistics.response_upload_bytes += self.geometry.response_values as u64 * 16;
        Ok(())
    }
    fn enqueue(&mut self, index: usize, batch: GpuBatch, window: usize) -> Result<()> {
        let slot = &mut self.slots[index];
        let n = self.geometry.n as u64;
        let scales = self.geometry.scales as u64;
        let offset = (batch.frequency - window) as u64;
        let count = batch.frequencies as u64;
        let channels = batch.channels as u64;
        let total = self.geometry.product_values as u64;
        let start = timing(&self.compute)?;
        let mut launch = self.compute.launch_builder(&self.product_kernel);
        launch
            .arg(&self.spectrum)
            .arg(&self.responses)
            .arg(&mut slot.product)
            .arg(&n)
            .arg(&scales)
            .arg(&offset)
            .arg(&count)
            .arg(&channels)
            .arg(&total);
        let grid = u32::try_from(total.div_ceil(self.threads as u64)).map_err(gpu_error)?;
        // SAFETY: Geometry and valid channel/scale counts bound every device index.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (self.threads, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(gpu_error)?;
        self.inverse.execute(&mut slot.product, true)?;
        let samples = self.geometry.samples as u64;
        let pad = self.geometry.pad as u64;
        let output = self.geometry.output_values as u64;
        let reciprocal = 1.0 / n as f64;
        let mut launch = self.compute.launch_builder(&self.compact_kernel);
        launch
            .arg(&slot.product)
            .arg(&mut slot.compact)
            .arg(&n)
            .arg(&samples)
            .arg(&pad)
            .arg(&output)
            .arg(&reciprocal);
        let grid = u32::try_from(output.div_ceil(self.threads as u64)).map_err(gpu_error)?;
        // SAFETY: Crop fits each FFT row. Output has exactly channels*scales*samples.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (self.threads, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(gpu_error)?;
        slot.compute_timing = Some(EventPair {
            start,
            end: timing(&self.compute)?,
        });
        slot.download_timing = Some(slot.host.download(&self.download, &slot.compact)?);
        self.statistics.coefficient_download_bytes += self.geometry.output_values as u64 * 16;
        Ok(())
    }
    fn consume(
        &mut self,
        index: usize,
        batch: GpuBatch,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()> {
        let slot = &mut self.slots[index];
        let values = slot.host.values()?;
        let compute = slot
            .compute_timing
            .take()
            .ok_or_else(|| invalid("missing CUDA compute events"))?;
        let copy = slot
            .download_timing
            .take()
            .ok_or_else(|| invalid("missing CUDA copy events"))?;
        self.statistics.compute_ms += compute.milliseconds()?;
        self.statistics.download_ms += copy.milliseconds()?;
        let origin = self
            .origin
            .as_ref()
            .ok_or_else(|| invalid("missing CUDA timeline origin"))?;
        let events = [&compute.start, &compute.end, &copy.start, &copy.end];
        let mut intervals = [0.0; 4];
        for (time, event) in intervals.iter_mut().zip(events) {
            *time = origin.elapsed_ms(event).map_err(gpu_error)? as f64;
        }
        self.statistics.compute_download_overlap_ms += self.overlap.record(intervals)?;
        gpu::emit_batch(self.plan, self.geometry, batch, values, sink, cancel)
    }
    fn drain(&self) -> Result<()> {
        self.compute.context().synchronize().map_err(gpu_error)
    }
    fn statistics(&mut self) -> &mut GpuCwtStatistics {
        &mut self.statistics
    }
}
impl Drop for CudaCwtExecutor<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.drain() {
            eprintln!("CUDA wait failed: {error}");
        }
    }
}
