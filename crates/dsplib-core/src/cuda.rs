// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Run-time kernel compilation shared by the CUDA backends.

use cudarc::driver::CudaContext;
use cudarc::nvrtc::{Ptx, result as compiler, sys as compiler_sys};

use crate::{DspError, Result, invalid};

fn compiler_error(error: impl std::fmt::Display) -> DspError {
    DspError::Kernel(format!("CUDA kernel compiler: {error}"))
}

struct KernelProgram {
    handle: compiler_sys::nvrtcProgram,
    _source: std::ffi::CString,
}
impl KernelProgram {
    fn close(&mut self) -> Result<()> {
        if !self.handle.is_null() {
            // SAFETY: This is the only handle to the live program. The source stays valid
            // until the program has been destroyed.
            unsafe { compiler::destroy_program(self.handle) }.map_err(compiler_error)?;
            self.handle = std::ptr::null_mut();
        }
        Ok(())
    }
}
impl Drop for KernelProgram {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            eprintln!("CUDA kernel compiler cleanup failed: {error}");
        }
    }
}

/// Compiles `source` to a CUDA binary (CUBIN) for the device of `context`.
/// The binary must contain at least one byte and fit within `max_bytes`.
/// Fused multiply-add and flush to zero stay off. Division and square root round correctly.
#[doc(hidden)]
pub fn compiled_kernel(context: &CudaContext, source: &str, max_bytes: u64) -> Result<Ptx> {
    use cudarc::driver::sys::CUdevice_attribute::{
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    };
    let major = context
        .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(compiler_error)?;
    let minor = context
        .attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(compiler_error)?;
    let source = std::ffi::CString::new(source).map_err(compiler_error)?;
    let handle = compiler::create_program(&source, None).map_err(compiler_error)?;
    let mut program = KernelProgram {
        handle,
        _source: source,
    };
    let options = [
        format!("--gpu-architecture=sm_{major}{minor}"),
        "--fmad=false".into(),
        "--ftz=false".into(),
        "--prec-div=true".into(),
        "--prec-sqrt=true".into(),
    ];
    // SAFETY: Only this call holds the live program. Compiler options contain no NUL bytes.
    if let Err(error) = unsafe { compiler::compile_program(program.handle, &options) } {
        // SAFETY: Failed compilation retains its live diagnostic program.
        let log = unsafe { compiler::get_program_log(program.handle) }.map_err(compiler_error)?;
        let log: Vec<u8> = log.into_iter().map(|b| b as u8).collect();
        return Err(compiler_error(format!(
            "{error}: {}",
            String::from_utf8_lossy(&log)
        )));
    }
    let mut size = 0;
    // SAFETY: Compilation for a concrete sm architecture produces CUBIN. The size
    // output is initialized by NVRTC before allocating bounded image storage.
    unsafe { compiler_sys::nvrtcGetCUBINSize(program.handle, &mut size).result() }
        .map_err(compiler_error)?;
    if size == 0 || size as u64 > max_bytes {
        return Err(invalid(
            "the CUDA kernel image is empty or exceeds the host memory limit",
        ));
    }
    let mut binary = vec![0u8; size];
    // SAFETY: Live compiled program and a buffer of exactly nvrtcGetCUBINSize bytes.
    unsafe { compiler_sys::nvrtcGetCUBIN(program.handle, binary.as_mut_ptr().cast()).result() }
        .map_err(compiler_error)?;
    program.close()?;
    Ok(Ptx::from_binary(binary))
}
