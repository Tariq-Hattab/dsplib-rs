// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The continuous wavelet transform (CWT) with OpenCL and VkFFT, in double precision (FP64).
//! The memory limits do not cover the driver's own allocations.

use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::AtomicBool;

use num_complex::Complex;
use serde::Serialize;

use crate::coefficients::validate_block;
use crate::cwt::gpu;
use crate::cwt::gpu::geometry::GpuCwtPipelineOptions;
use crate::cwt::gpu::statistics::GpuCwtStatistics;
use crate::cwt::gpu::{GpuBatch, GpuDriver, GpuGeometry, GpuHostScratch, GpuInput, GpuOverlap};
use crate::{CwtPlan, DspError, Planar, Result, TimeFrequencySink};
use dsplib_core::execution::cancelled;
use dsplib_core::invalid;

#[repr(C)]
struct RawDeviceInfo {
    global_bytes: u64,
    max_allocation_bytes: u64,
    allocation_total_bytes: u64,
    uuid: [u8; 16],
    name: [c_char; 256],
}
impl RawDeviceInfo {
    fn zero() -> Self {
        Self {
            global_bytes: 0,
            max_allocation_bytes: 0,
            allocation_total_bytes: 0,
            uuid: [0; 16],
            name: [0; 256],
        }
    }
    fn name(&self) -> Result<String> {
        // SAFETY: OpenCL info calls succeeded with a full 256-byte name buffer.
        // It starts zeroed, and the query fails for a longer device name.
        unsafe { CStr::from_ptr(self.name.as_ptr()) }
            .to_str()
            .map(str::to_owned)
            .map_err(|e| invalid(e.to_string()))
    }
}

unsafe extern "C" {
    fn dsplib_opencl_platform_count(count: *mut u32) -> i32;
    fn dsplib_opencl_device_count(platform: u32, count: *mut u32) -> i32;
    fn dsplib_opencl_info(platform: u32, device: u32, info: *mut RawDeviceInfo) -> i32;
    fn dsplib_opencl_create(
        platform: u32,
        device: u32,
        uuid: *const u8,
        n: u64,
        samples: u64,
        pad: u64,
        channels: u64,
        scales: u64,
        resident: u64,
        slots: u32,
        threads: u32,
        max_bytes: u64,
        max_pinned_bytes: u64,
        max_buffers: u32,
        info: *mut RawDeviceInfo,
        error: *mut i32,
    ) -> *mut c_void;
    fn dsplib_opencl_host_input(plan: *mut c_void, output: *mut *mut f64) -> i32;
    fn dsplib_opencl_host_responses(plan: *mut c_void, output: *mut *mut f64) -> i32;
    fn dsplib_opencl_forward(plan: *mut c_void) -> i32;
    fn dsplib_opencl_upload_responses(plan: *mut c_void) -> i32;
    fn dsplib_opencl_enqueue(
        plan: *mut c_void,
        slot: u32,
        offset: u64,
        count: u64,
        channels: u64,
    ) -> i32;
    fn dsplib_opencl_output(
        plan: *mut c_void,
        slot: u32,
        output: *mut *mut f64,
        compute_ms: *mut f64,
        download_ms: *mut f64,
        intervals: *mut f64,
    ) -> i32;
    fn dsplib_opencl_finish(plan: *mut c_void) -> i32;
    fn dsplib_opencl_destroy(plan: *mut c_void) -> i32;
}

fn check(code: i32, operation: &str) -> Result<()> {
    if code != 0 {
        Err(DspError::Kernel(format!(
            "VkFFT/OpenCL {operation}: status {code}"
        )))
    } else {
        Ok(())
    }
}

/// One OpenCL device, as [`opencl_devices`] lists it.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct OpenClDeviceInfo {
    /// Index of the platform.
    pub platform_index: u32,
    /// Index of the device on its platform.
    pub device_index: u32,
    /// Device name.
    pub name: String,
    /// Device UUID.
    pub uuid: [u8; 16],
    /// Global memory of the device in bytes.
    pub global_bytes: u64,
    /// Largest single device allocation in bytes.
    pub max_allocation_bytes: u64,
}

/// Lists the OpenCL devices of every platform.
///
/// An OpenCL device index is not a CUDA ordinal. Every device must support double
/// precision (FP64) and the OpenCL device UUID extension.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when a bound is zero, when there are more
/// platforms than `max_platforms` or more devices on a platform than
/// `max_devices_per_platform`, or when a device name is not UTF-8. Returns
/// [`DspError::Kernel`] when an OpenCL query fails or a device lacks double precision.
pub fn opencl_devices(
    max_platforms: u32,
    max_devices_per_platform: u32,
) -> Result<Vec<OpenClDeviceInfo>> {
    if max_platforms == 0 || max_devices_per_platform == 0 {
        return Err(invalid(
            "`max_platforms` and `max_devices_per_platform` must be positive",
        ));
    }
    let mut platforms = 0;
    // SAFETY: The count pointer is writable. No platform or context handle changes hands.
    check(
        unsafe { dsplib_opencl_platform_count(&mut platforms) },
        "platform count",
    )?;
    if platforms > max_platforms {
        return Err(invalid(
            "there are more OpenCL platforms than `max_platforms`",
        ));
    }
    let mut result = Vec::new();
    for platform in 0..platforms {
        let mut devices = 0;
        // SAFETY: The platform came from enumeration and the count pointer is writable.
        check(
            unsafe { dsplib_opencl_device_count(platform, &mut devices) },
            "device count",
        )?;
        if devices > max_devices_per_platform {
            return Err(invalid(
                "a platform has more OpenCL devices than `max_devices_per_platform`",
            ));
        }
        for device in 0..devices {
            let mut info = RawDeviceInfo::zero();
            // SAFETY: Indices are in the enumerated bounds, with a full repr(C) buffer.
            check(
                unsafe { dsplib_opencl_info(platform, device, &mut info) },
                "device information",
            )?;
            result.push(OpenClDeviceInfo {
                platform_index: platform,
                device_index: device,
                name: info.name()?,
                uuid: info.uuid,
                global_bytes: info.global_bytes,
                max_allocation_bytes: info.max_allocation_bytes,
            });
        }
    }
    Ok(result)
}

/// Device selection and limits of an OpenCL CWT executor.
#[derive(Debug, Clone, serde::Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OpenClCwtOptions {
    /// Index of the platform, as [`opencl_devices`] lists it.
    pub platform_index: u32,
    /// Index of the device on its platform.
    pub device_index: u32,
    /// The UUID the selected device must have.
    pub expected_device_uuid: [u8; 16],
    /// Set a positive number of scales per FFT batch. The frequency count caps this value.
    pub batch_scales: usize,
    /// Work-group size of the product and crop kernels. Positive and within
    /// the kernel limit of the device.
    pub threads_per_group: u32,
    /// Largest total of device buffer bytes allocated during construction,
    /// VkFFT buffers included.
    pub max_device_bytes: u64,
    /// Largest number of buffers allocated during construction. Mapped host
    /// buffers and VkFFT buffers count too. Positive.
    pub max_device_buffers: u32,
    /// Largest mapped host memory and host scratch in bytes.
    pub max_host_bytes: u64,
    /// Batch sizes and queue depth.
    pub pipeline: GpuCwtPipelineOptions,
}

/// The device and the resolved sizes of an OpenCL CWT executor.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct OpenClCwtInfo {
    /// Device name.
    pub name: String,
    /// Device UUID.
    pub uuid: [u8; 16],
    /// Scales per FFT batch, after the cap.
    pub batch_scales: usize,
    /// Total bytes of the device buffers allocated during construction, with the tables
    /// and temporary buffers of VkFFT. Buffers released during construction also count.
    pub device_allocation_total_bytes: u64,
    /// Bytes of mapped host memory and host scratch.
    pub numeric_host_bytes: u64,
    /// The pipeline options, after the caps to the plan.
    pub pipeline: GpuCwtPipelineOptions,
}

/// An executor that transforms batches of channels and scales on an OpenCL device. A
/// fixed ring of buffers holds the output. [`CwtPlan::opencl_executor`] builds it.
pub struct OpenClCwtExecutor<'a> {
    plan: &'a CwtPlan,
    geometry: GpuGeometry,
    capsule: *mut c_void,
    scratch: GpuHostScratch,
    resident_window: Option<usize>,
    prepared: bool,
    info: OpenClCwtInfo,
    statistics: GpuCwtStatistics,
    overlap: GpuOverlap,
}
impl<'a> OpenClCwtExecutor<'a> {
    pub(crate) fn new(plan: &'a CwtPlan, options: &OpenClCwtOptions) -> Result<Self> {
        let geometry = GpuGeometry::new(plan, options.batch_scales, options.pipeline)?;
        if options.threads_per_group == 0 || options.max_device_buffers == 0 {
            return Err(invalid(
                "`threads_per_group` and `max_device_buffers` must be positive",
            ));
        }
        let host_bytes = geometry.host_bytes()?;
        if host_bytes > options.max_host_bytes {
            return Err(invalid(
                "the OpenCL pinned buffers and scratch exceed `max_host_bytes`",
            ));
        }
        let pinned_bytes = host_bytes - geometry.scratch_bytes;
        let slots = u32::try_from(geometry.slots).map_err(|e| invalid(e.to_string()))?;
        let mut raw_info = RawDeviceInfo::zero();
        let mut code = 0;
        // SAFETY: Checked geometry and fixed repr(C) output buffers. Constructor
        // holds all resources until it returns one live handle.
        let capsule = unsafe {
            dsplib_opencl_create(
                options.platform_index,
                options.device_index,
                options.expected_device_uuid.as_ptr(),
                geometry.n as u64,
                geometry.samples as u64,
                geometry.pad as u64,
                geometry.channels as u64,
                geometry.scales as u64,
                geometry.resident as u64,
                slots,
                options.threads_per_group,
                options.max_device_bytes,
                pinned_bytes,
                options.max_device_buffers,
                &mut raw_info,
                &mut code,
            )
        };
        check(code, "pipeline construction")?;
        if capsule.is_null() {
            return Err(invalid("OpenCL constructor returned no plan"));
        }
        let mut executor = Self {
            plan,
            geometry,
            capsule,
            scratch: GpuHostScratch::new(plan, geometry),
            resident_window: None,
            prepared: false,
            info: OpenClCwtInfo {
                name: String::new(),
                uuid: raw_info.uuid,
                batch_scales: geometry.scales,
                device_allocation_total_bytes: raw_info.allocation_total_bytes,
                numeric_host_bytes: host_bytes,
                pipeline: GpuCwtPipelineOptions {
                    channel_batch: geometry.channels,
                    in_flight_batches: geometry.slots,
                    resident_response_scales: geometry.resident,
                },
            },
            statistics: GpuCwtStatistics::default(),
            overlap: GpuOverlap::new(geometry.slots),
        };
        executor.info.name = raw_info.name()?;
        if geometry.resident == plan.options.frequencies_hz.len() {
            executor.responses(0, geometry.resident)?;
            executor.drain()?;
        }
        Ok(executor)
    }
    /// The device and the resolved sizes.
    pub fn info(&self) -> &OpenClCwtInfo {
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
    /// [`DspError::Invalid`] when the description cannot be serialized.
    #[cfg(feature = "arrow")]
    pub fn cache_key(&self, input: Planar<'_>) -> Result<String> {
        let description = serde_json::to_vec(&(
            "cwt-vkfft-1.3.4-opencl-fp64-resident-pipeline-v2",
            self.plan.cache_key(input)?,
            self.info.uuid,
            self.info.batch_scales,
            self.info.pipeline,
        ))
        .map_err(|e| invalid(e.to_string()))?;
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
    /// Writes the CWT of the input from [`OpenClCwtExecutor::prepare_input`]
    /// to `sink`, then finishes the sink.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when no input is prepared. Otherwise
    /// returns the errors of [`OpenClCwtExecutor::transform_to`].
    pub fn transform_prepared_to(
        &mut self,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()> {
        if !self.prepared {
            return Err(invalid("OpenCL input has not been prepared"));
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
    /// is not finite. Returns [`DspError::Kernel`] when an OpenCL or
    /// VkFFT call fails. Returns the errors of `sink` and of the wavelet
    /// response.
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
    /// Like [`OpenClCwtExecutor::transform_to`], reading each channel batch
    /// from `source`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the channel or sample count of
    /// `source` differs from the plan. Returns the error of `source` when a
    /// read from it fails. Otherwise returns the errors of
    /// [`OpenClCwtExecutor::transform_to`].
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
    fn release(&mut self) -> Result<()> {
        if !self.capsule.is_null() {
            let capsule = std::mem::replace(&mut self.capsule, std::ptr::null_mut());
            // SAFETY: Passes the only handle. The C++ side waits for every queue before
            // it releases mapped pages, FFT plans and device objects.
            check(
                unsafe { dsplib_opencl_destroy(capsule) },
                "pipeline destruction",
            )?;
        }
        Ok(())
    }
    /// Waits for every device queue and releases the device resources.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Kernel`] when the release fails.
    pub fn close(mut self) -> Result<()> {
        self.release()
    }
}
impl GpuDriver for OpenClCwtExecutor<'_> {
    fn begin(&mut self) -> Result<()> {
        self.statistics = GpuCwtStatistics::default();
        self.overlap.clear();
        Ok(())
    }
    fn channels(&mut self, input: &[f64]) -> Result<()> {
        let mut pointer = std::ptr::null_mut();
        // SAFETY: The call on the live handle waits for the previous upload. This
        // borrow then has exclusive access to the pinned input pages.
        check(
            unsafe { dsplib_opencl_host_input(self.capsule, &mut pointer) },
            "input staging fence",
        )?;
        if pointer.is_null() {
            return Err(invalid("OpenCL staging pointer is null"));
        }
        // SAFETY: Exactly channel_batch*n initialized Complex<f64> slots.
        // repr(C) is two f64 values and no copy accesses these pages yet.
        let target = unsafe {
            std::slice::from_raw_parts_mut(
                pointer.cast::<Complex<f64>>(),
                self.geometry.spectrum_values,
            )
        };
        self.scratch
            .channels(self.plan, input, self.geometry, target)?;
        // SAFETY: The C++ side holds the pages until the nonblocking transfer completes.
        check(
            unsafe { dsplib_opencl_forward(self.capsule) },
            "input upload and batched forward FFT",
        )?;
        self.statistics.input_upload_bytes += self.geometry.spectrum_values as u64 * 16;
        Ok(())
    }
    fn responses(&mut self, first: usize, count: usize) -> Result<()> {
        if self.resident_window == Some(first) {
            return Ok(());
        }
        let mut pointer = std::ptr::null_mut();
        // SAFETY: The call on the live handle waits for the previous use of its staging pages.
        check(
            unsafe { dsplib_opencl_host_responses(self.capsule, &mut pointer) },
            "response staging fence",
        )?;
        if pointer.is_null() {
            return Err(invalid("OpenCL response pointer is null"));
        }
        // SAFETY: Full initialized mapped response window, exclusive host access.
        let target = unsafe {
            std::slice::from_raw_parts_mut(
                pointer.cast::<Complex<f64>>(),
                self.geometry.response_values,
            )
        };
        self.scratch
            .responses(self.plan, first, count, self.geometry, target)?;
        // SAFETY: Window is complete. The asynchronous copy waits on prior GPU reads.
        check(
            unsafe { dsplib_opencl_upload_responses(self.capsule) },
            "resident response upload",
        )?;
        self.resident_window = Some(first);
        self.statistics.response_upload_bytes += self.geometry.response_values as u64 * 16;
        Ok(())
    }
    fn enqueue(&mut self, slot: usize, batch: GpuBatch, window: usize) -> Result<()> {
        // SAFETY: The shared scheduler holds each bounded slot exclusively until
        // consumption. All channel/scale offsets fit the resident window.
        check(
            unsafe {
                dsplib_opencl_enqueue(
                    self.capsule,
                    slot as u32,
                    (batch.frequency - window) as u64,
                    batch.frequencies as u64,
                    batch.channels as u64,
                )
            },
            "asynchronous FFT/compact/download batch",
        )?;
        self.statistics.coefficient_download_bytes += self.geometry.output_values as u64 * 16;
        Ok(())
    }
    fn consume(
        &mut self,
        slot: usize,
        batch: GpuBatch,
        sink: &mut dyn TimeFrequencySink,
        cancel: &AtomicBool,
    ) -> Result<()> {
        let mut pointer = std::ptr::null_mut();
        let mut compute_ms = 0.0;
        let mut download_ms = 0.0;
        let mut intervals = [0.0; 4];
        // SAFETY: Wait only for this slot's download. Subsequent batches may
        // continue on other device buffers while the CPU consumes these pages.
        check(
            unsafe {
                dsplib_opencl_output(
                    self.capsule,
                    slot as u32,
                    &mut pointer,
                    &mut compute_ms,
                    &mut download_ms,
                    intervals.as_mut_ptr(),
                )
            },
            "output batch fence",
        )?;
        if pointer.is_null() {
            return Err(invalid("OpenCL output pointer is null"));
        }
        // SAFETY: Completed exact compact output allocation, initialized FP64
        // values, kept mapped and unused by anything else until the return.
        let values = unsafe {
            std::slice::from_raw_parts(pointer.cast::<Complex<f64>>(), self.geometry.output_values)
        };
        self.statistics.compute_ms += compute_ms;
        self.statistics.download_ms += download_ms;
        self.statistics.compute_download_overlap_ms += self.overlap.record(intervals)?;
        gpu::emit_batch(self.plan, self.geometry, batch, values, sink, cancel)
    }
    fn drain(&self) -> Result<()> {
        // SAFETY: Waits for every queue of the handle, which this executor alone holds.
        check(
            unsafe { dsplib_opencl_finish(self.capsule) },
            "pipeline drain",
        )
    }
    fn statistics(&mut self) -> &mut GpuCwtStatistics {
        &mut self.statistics
    }
}
impl Drop for OpenClCwtExecutor<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.release() {
            eprintln!("OpenCL pipeline release failed: {error}");
        }
    }
}
