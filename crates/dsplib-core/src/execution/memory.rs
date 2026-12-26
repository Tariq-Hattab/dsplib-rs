// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The page faults and the peak resident size of this process, for measurements.

/// The memory counters the system keeps for this process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessMemory {
    /// Page faults since the process started. The first write to a new page counts one.
    pub page_faults: u64,
    /// The largest amount of physical memory this process held at once, in bytes.
    pub peak_resident_bytes: u64,
}

/// Returns this process's memory counters, or `None` if the system cannot supply them.
#[must_use]
pub fn process_memory() -> Option<ProcessMemory> {
    system::process_memory()
}

#[cfg(windows)]
mod system {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    pub(super) fn process_memory() -> Option<super::ProcessMemory> {
        let size = u32::try_from(size_of::<PROCESS_MEMORY_COUNTERS>()).ok()?;
        // SAFETY: the structure holds plain integers, for which zero is valid.
        let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        counters.cb = size;
        // SAFETY: the pointer refers to a live local of the size the call is given.
        let known =
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &raw mut counters, size) } != 0;
        known.then(|| super::ProcessMemory {
            page_faults: u64::from(counters.PageFaultCount),
            peak_resident_bytes: u64::try_from(counters.PeakWorkingSetSize).unwrap_or(u64::MAX),
        })
    }
}

#[cfg(target_os = "linux")]
mod system {
    pub(super) fn process_memory() -> Option<super::ProcessMemory> {
        // SAFETY: the structure holds plain integers, for which zero is valid.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: the pointer refers to a live local of the type the call writes.
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) } != 0 {
            return None;
        }
        let faults = u64::try_from(usage.ru_minflt).ok()? + u64::try_from(usage.ru_majflt).ok()?;
        // The kernel gives the peak in KiB.
        let peak = u64::try_from(usage.ru_maxrss).ok()?.saturating_mul(1024);
        Some(super::ProcessMemory {
            page_faults: faults,
            peak_resident_bytes: peak,
        })
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod system {
    pub(super) fn process_memory() -> Option<super::ProcessMemory> {
        None
    }
}

#[cfg(all(test, any(windows, target_os = "linux")))]
mod tests {
    use super::*;

    /// A first write to new pages counts faults. Linux may map 2 MiB pages, one fault each.
    #[test]
    fn writes_to_new_pages_count_faults() {
        let before = process_memory().expect("counters").page_faults;
        let mut fresh = vec![0_u8; 64 << 20];
        for page in fresh.chunks_mut(4096) {
            page[0] = 1;
        }
        std::hint::black_box(&fresh);
        let after = process_memory().expect("counters");
        assert!(after.page_faults - before >= 32, "{after:?}");
        assert!(after.peak_resident_bytes >= 64 << 20, "{after:?}");
    }
}
