// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The processors that the workers of a job run on.
//!
//! A job stays on one processor socket: the one with the most processors this process may use, then
//! the one with the most free memory. When that fails, the operating system places the threads.

use std::sync::OnceLock;

/// The resources this process can use on one socket.
#[cfg(any(test, windows, target_os = "linux"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SocketChoice {
    /// Number of logical processors available to this process on the socket.
    processors: usize,
    /// Free memory in bytes across the socket's nodes.
    free_bytes: u64,
}

/// Returns the socket that a job stays on.
///
/// Among the sockets with the most usable processors, this is the one with the most
/// free memory, and the first on a tie.
#[cfg(any(test, windows, target_os = "linux"))]
fn chosen_socket(sockets: &[SocketChoice]) -> Option<usize> {
    let most = sockets.iter().map(|socket| socket.processors).max()?;
    let mut best: Option<usize> = None;
    for (index, socket) in sockets.iter().enumerate() {
        if socket.processors == most
            && best.is_none_or(|chosen| socket.free_bytes > sockets[chosen].free_bytes)
        {
            best = Some(index);
        }
    }
    best
}

/// The processors a job's workers run on.
#[derive(Debug)]
pub struct Placement {
    sets: Vec<system::ProcessorSet>,
    processors: usize,
}

impl Placement {
    /// Chooses processors on the first call and returns the same placement on later calls.
    #[must_use]
    pub fn current() -> &'static Self {
        static PLACEMENT: OnceLock<Placement> = OnceLock::new();
        PLACEMENT.get_or_init(system::discover)
    }

    /// Returns the number of logical processors in the placement, at least one.
    #[must_use]
    pub fn processors(&self) -> usize {
        self.processors.max(1)
    }

    /// Returns the size of the second-level cache of one core in bytes, or `None`
    /// when the system does not report it.
    #[must_use]
    pub fn second_level_cache_bytes() -> Option<usize> {
        static BYTES: OnceLock<Option<usize>> = OnceLock::new();
        *BYTES.get_or_init(system::second_level_cache_bytes)
    }

    /// Keeps the calling thread on the placement, as worker number `worker`.
    ///
    /// On Windows a socket can span several processor groups. The workers spread over
    /// the groups by their sizes. A failed call leaves the thread where it is.
    pub fn pin_current_thread(&self, worker: usize) {
        let mut position = worker % self.processors();
        for set in &self.sets {
            let size = set.len();
            if position < size {
                system::pin(set);
                return;
            }
            position -= size;
        }
    }
}

#[cfg(windows)]
mod system {
    use windows_sys::Win32::System::SystemInformation::{
        GROUP_AFFINITY, GetLogicalProcessorInformationEx, RelationCache, RelationProcessorPackage,
        SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    use windows_sys::Win32::System::Threading::{
        GetActiveProcessorCount, GetActiveProcessorGroupCount, GetCurrentProcess, GetCurrentThread,
        GetNumaAvailableMemoryNodeEx, GetNumaHighestNodeNumber, GetNumaNodeProcessorMaskEx,
        GetProcessAffinityMask, GetThreadGroupAffinity, SetThreadGroupAffinity,
    };

    use super::{Placement, SocketChoice, chosen_socket};

    /// Processors of one processor group.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) struct ProcessorSet {
        group: u16,
        mask: usize,
    }

    impl ProcessorSet {
        pub(super) fn len(self) -> usize {
            self.mask.count_ones() as usize
        }
    }

    /// Returns the processors that this process may use, per group.
    fn allowed_sets() -> Vec<ProcessorSet> {
        let (mut process, mut system) = (0_usize, 0_usize);
        // SAFETY: both pointers refer to live locals of the type the call writes.
        let known = unsafe {
            GetProcessAffinityMask(GetCurrentProcess(), &raw mut process, &raw mut system)
        } != 0;
        let mut current = GROUP_AFFINITY {
            Mask: 0,
            Group: 0,
            Reserved: [0; 3],
        };
        // SAFETY: the handle is the calling thread's, and `current` is a live local.
        let placed = unsafe { GetThreadGroupAffinity(GetCurrentThread(), &raw mut current) } != 0;
        if known && placed && process != 0 {
            // SAFETY: the call reads only its group number.
            let active = unsafe { GetActiveProcessorCount(current.Group) };
            if process.count_ones() < active {
                return vec![ProcessorSet {
                    group: current.Group,
                    mask: process,
                }];
            }
        }
        // SAFETY: the call reads only system state.
        let groups = unsafe { GetActiveProcessorGroupCount() };
        (0..groups)
            .map(|group| {
                // SAFETY: the call reads only its group number.
                let active = unsafe { GetActiveProcessorCount(group) } as usize;
                let mask = if active >= usize::BITS as usize {
                    usize::MAX
                } else {
                    (1_usize << active) - 1
                };
                ProcessorSet { group, mask }
            })
            .collect()
    }

    /// Returns the processors of each socket, per group.
    fn socket_sets() -> Vec<Vec<ProcessorSet>> {
        let mut bytes = 0_u32;
        // SAFETY: with a null buffer the call writes the size to `bytes`.
        unsafe {
            GetLogicalProcessorInformationEx(
                RelationProcessorPackage,
                std::ptr::null_mut(),
                &raw mut bytes,
            );
        }
        if bytes == 0 {
            return Vec::new();
        }
        // Eight-byte items keep the records' alignment.
        let mut buffer = vec![0_u64; (bytes as usize).div_ceil(8)];
        let first = buffer
            .as_mut_ptr()
            .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        // SAFETY: the buffer holds the `bytes` the call reported.
        let filled = unsafe {
            GetLogicalProcessorInformationEx(RelationProcessorPackage, first, &raw mut bytes)
        };
        if filled == 0 {
            return Vec::new();
        }
        let mut sockets = Vec::new();
        let mut offset = 0;
        while offset < bytes as usize {
            // SAFETY: each record starts within the filled bytes, at the offset the
            // size of the record before gives.
            let record = unsafe {
                &*buffer
                    .as_ptr()
                    .cast::<u8>()
                    .add(offset)
                    .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()
            };
            // SAFETY: a package query fills the `Processor` member of every record,
            // and its group masks follow it inside the record.
            let sets = unsafe {
                let relation = &record.Anonymous.Processor;
                std::slice::from_raw_parts(
                    relation.GroupMask.as_ptr(),
                    usize::from(relation.GroupCount),
                )
                .iter()
                .map(|set| ProcessorSet {
                    group: set.Group,
                    mask: set.Mask,
                })
                .collect()
            };
            sockets.push(sets);
            offset += record.Size as usize;
        }
        sockets
    }

    pub(super) fn second_level_cache_bytes() -> Option<usize> {
        let mut bytes = 0_u32;
        // SAFETY: with a null buffer the call writes the size to `bytes`.
        unsafe {
            GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &raw mut bytes);
        }
        if bytes == 0 {
            return None;
        }
        // Eight-byte items keep the records' alignment.
        let mut buffer = vec![0_u64; (bytes as usize).div_ceil(8)];
        let first = buffer
            .as_mut_ptr()
            .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        // SAFETY: the buffer holds the `bytes` the call reported.
        if unsafe { GetLogicalProcessorInformationEx(RelationCache, first, &raw mut bytes) } == 0 {
            return None;
        }
        let mut offset = 0;
        while offset < bytes as usize {
            // SAFETY: each record starts within the filled bytes, at the offset the
            // size of the record before gives.
            let record = unsafe {
                &*buffer
                    .as_ptr()
                    .cast::<u8>()
                    .add(offset)
                    .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()
            };
            // SAFETY: a cache query fills the `Cache` member of every record.
            let cache = unsafe { &record.Anonymous.Cache };
            if cache.Level == 2 {
                return Some(cache.CacheSize as usize);
            }
            offset += record.Size as usize;
        }
        None
    }

    /// Returns the free memory on the nodes with processors in `sets`.
    fn free_bytes(sets: &[ProcessorSet]) -> u64 {
        let mut highest = 0_u32;
        // SAFETY: `highest` is a live local.
        if unsafe { GetNumaHighestNodeNumber(&raw mut highest) } == 0 {
            return 0;
        }
        (0..=highest as u16)
            .filter(|&node| {
                let mut mask = GROUP_AFFINITY {
                    Mask: 0,
                    Group: 0,
                    Reserved: [0; 3],
                };
                // SAFETY: `mask` is a live local of the type the call writes.
                let known = unsafe { GetNumaNodeProcessorMaskEx(node, &raw mut mask) } != 0;
                known
                    && sets
                        .iter()
                        .any(|set| set.group == mask.Group && set.mask & mask.Mask != 0)
            })
            .map(|node| {
                let mut free = 0_u64;
                // SAFETY: `free` is a live local.
                if unsafe { GetNumaAvailableMemoryNodeEx(node, &raw mut free) } == 0 {
                    0
                } else {
                    free
                }
            })
            .sum()
    }

    pub(super) fn discover() -> Placement {
        let allowed = allowed_sets();
        let usable: Vec<Vec<ProcessorSet>> = socket_sets()
            .into_iter()
            .map(|socket| {
                socket
                    .into_iter()
                    .filter_map(|set| {
                        let within = allowed.iter().find(|limit| limit.group == set.group)?;
                        let mask = set.mask & within.mask;
                        (mask != 0).then_some(ProcessorSet {
                            group: set.group,
                            mask,
                        })
                    })
                    .collect()
            })
            .collect();
        let choices: Vec<SocketChoice> = usable
            .iter()
            .map(|sets| SocketChoice {
                processors: sets.iter().map(|set| set.len()).sum(),
                free_bytes: free_bytes(sets),
            })
            .collect();
        let sets = match chosen_socket(&choices) {
            Some(socket) if choices[socket].processors > 0 => usable[socket].clone(),
            _ => allowed,
        };
        Placement {
            processors: sets.iter().map(|set| set.len()).sum(),
            sets,
        }
    }

    pub(super) fn pin(set: &ProcessorSet) {
        let affinity = GROUP_AFFINITY {
            Mask: set.mask,
            Group: set.group,
            Reserved: [0; 3],
        };
        // SAFETY: the handle is the calling thread's, the affinity is a live local,
        // and the call accepts a null previous affinity.
        unsafe {
            SetThreadGroupAffinity(
                GetCurrentThread(),
                &raw const affinity,
                std::ptr::null_mut(),
            );
        }
    }
    #[test]
    fn a_worker_can_use_every_group_in_the_placement() {
        let placement = Placement::current();
        let mut worker = 0;
        for &set in &placement.sets {
            // GetProcessAffinityMask reports one group per call.
            // Check each group on its own worker.
            std::thread::spawn(move || {
                placement.pin_current_thread(worker);
                let mut actual = GROUP_AFFINITY {
                    Mask: 0,
                    Group: 0,
                    Reserved: [0; 3],
                };
                let (mut process, mut system) = (0usize, 0usize);
                // SAFETY: the thread handle is valid and the output buffer is writable.
                let placed = unsafe { GetThreadGroupAffinity(GetCurrentThread(), &raw mut actual) };
                assert_ne!(placed, 0);
                assert_eq!((actual.Group, actual.Mask), (set.group, set.mask));
                // SAFETY: both masks are live locals with the required type.
                let known = unsafe {
                    GetProcessAffinityMask(GetCurrentProcess(), &raw mut process, &raw mut system)
                };
                assert_ne!(known, 0);
                // Older Windows versions return two zero masks for a process
                // with threads in multiple groups.
                if system != 0 {
                    assert_eq!(actual.Mask & !process, 0);
                }
            })
            .join()
            .unwrap();
            worker += set.len();
        }
        assert_eq!(worker, placement.processors());
    }
}

#[cfg(target_os = "linux")]
mod system {
    use std::collections::BTreeMap;

    use super::{Placement, SocketChoice, chosen_socket};

    /// Processors of one socket.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct ProcessorSet {
        cpus: Vec<usize>,
    }

    impl ProcessorSet {
        pub(super) fn len(&self) -> usize {
            self.cpus.len()
        }
    }

    /// Returns the bytes in a cache size such as `512K`, the format of `/sys`.
    pub(super) fn parse_cache_size(text: &str) -> Option<usize> {
        let text = text.trim();
        let (digits, unit) = match text.strip_suffix('K') {
            Some(digits) => (digits, 1 << 10),
            None => match text.strip_suffix('M') {
                Some(digits) => (digits, 1 << 20),
                None => (text, 1),
            },
        };
        digits.parse::<usize>().ok().map(|size| size * unit)
    }

    pub(super) fn second_level_cache_bytes() -> Option<usize> {
        (0..8).find_map(|index| {
            let folder = format!("/sys/devices/system/cpu/cpu0/cache/index{index}");
            let level = std::fs::read_to_string(format!("{folder}/level")).ok()?;
            if level.trim() != "2" {
                return None;
            }
            parse_cache_size(&std::fs::read_to_string(format!("{folder}/size")).ok()?)
        })
    }

    /// Returns the processors in a kernel CPU list such as `0-3,8`.
    pub(super) fn parse_cpu_list(text: &str) -> Vec<usize> {
        let mut cpus = Vec::new();
        for part in text.trim().split(',').filter(|part| !part.is_empty()) {
            let (first, last) = part.split_once('-').unwrap_or((part, part));
            if let (Ok(first), Ok(last)) = (first.parse::<usize>(), last.parse::<usize>()) {
                cpus.extend(first..=last);
            }
        }
        cpus
    }

    /// Returns the free bytes in a node's `meminfo` text.
    pub(super) fn parse_free_bytes(text: &str) -> u64 {
        text.lines()
            .find(|line| line.contains("MemFree:"))
            .and_then(|line| line.split_whitespace().rev().nth(1))
            .and_then(|kibibytes| kibibytes.parse::<u64>().ok())
            .map_or(0, |kibibytes| kibibytes * 1024)
    }

    /// Returns the processors that this process may use.
    fn allowed() -> Vec<usize> {
        // SAFETY: the set is a zeroed plain structure, and the call writes at most
        // its size.
        let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `mask` is a live local of the size passed.
        let known = unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw mut mask)
        } == 0;
        if !known {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize)
            // SAFETY: `cpu` is below the set's size.
            .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &mask) })
            .collect()
    }

    /// Returns the free memory on the nodes that hold any of `cpus`.
    fn free_bytes(cpus: &[usize]) -> u64 {
        let Ok(nodes) = std::fs::read_dir("/sys/devices/system/node") else {
            return 0;
        };
        nodes
            .flatten()
            .filter(|node| node.file_name().to_string_lossy().starts_with("node"))
            .filter(|node| {
                std::fs::read_to_string(node.path().join("cpulist"))
                    .is_ok_and(|text| parse_cpu_list(&text).iter().any(|cpu| cpus.contains(cpu)))
            })
            .filter_map(|node| std::fs::read_to_string(node.path().join("meminfo")).ok())
            .map(|text| parse_free_bytes(&text))
            .sum()
    }

    pub(super) fn discover() -> Placement {
        let allowed = allowed();
        let mut sockets: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for &cpu in &allowed {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id");
            let socket = std::fs::read_to_string(path).unwrap_or_default();
            sockets
                .entry(socket.trim().to_string())
                .or_default()
                .push(cpu);
        }
        let sockets: Vec<Vec<usize>> = sockets.into_values().collect();
        let choices: Vec<SocketChoice> = sockets
            .iter()
            .map(|cpus| SocketChoice {
                processors: cpus.len(),
                free_bytes: free_bytes(cpus),
            })
            .collect();
        let Some(socket) = chosen_socket(&choices) else {
            return Placement {
                processors: std::thread::available_parallelism().map_or(1, |count| count.get()),
                sets: Vec::new(),
            };
        };
        let cpus = sockets[socket].clone();
        Placement {
            processors: cpus.len(),
            sets: vec![ProcessorSet { cpus }],
        }
    }

    pub(super) fn pin(set: &ProcessorSet) {
        // SAFETY: the set is a zeroed plain structure.
        let mut mask: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for &cpu in &set.cpus {
            // SAFETY: `cpu` came from the kernel's set, so it is below the set's size.
            unsafe { libc::CPU_SET(cpu, &mut mask) };
        }
        // SAFETY: `mask` is a live local of the size passed.
        unsafe {
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const mask);
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod system {
    use super::Placement;

    /// An empty set. On these systems the module does not read the sockets, and the
    /// system places the threads.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) struct ProcessorSet;

    impl ProcessorSet {
        pub(super) fn len(self) -> usize {
            0
        }
    }

    pub(super) fn discover() -> Placement {
        Placement {
            processors: std::thread::available_parallelism().map_or(1, |count| count.get()),
            sets: Vec::new(),
        }
    }

    pub(super) fn pin(_set: &ProcessorSet) {}

    pub(super) fn second_level_cache_bytes() -> Option<usize> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn socket(processors: usize, free_bytes: u64) -> SocketChoice {
        SocketChoice {
            processors,
            free_bytes,
        }
    }

    #[test]
    fn a_job_takes_the_socket_with_the_most_processors_then_free_memory() {
        assert_eq!(chosen_socket(&[]), None);
        assert_eq!(chosen_socket(&[socket(64, 0), socket(64, 9)]), Some(1));
        assert_eq!(chosen_socket(&[socket(64, 9), socket(10, 90)]), Some(0));
        assert_eq!(chosen_socket(&[socket(4, 5), socket(4, 5)]), Some(0));
    }

    /// A failed or repeated pin leaves the thread able to run.
    #[test]
    fn a_pinned_thread_keeps_running() {
        let placement = Placement::current();
        std::thread::spawn(move || {
            placement.pin_current_thread(0);
            placement.pin_current_thread(placement.processors() + 3);
        })
        .join()
        .unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn the_kernel_lists_parse() {
        assert_eq!(system::parse_cpu_list("0-2,8\n"), vec![0, 1, 2, 8]);
        assert_eq!(
            system::parse_free_bytes("Node 0 MemTotal: 10 kB\nNode 0 MemFree:  2 kB\n"),
            2048
        );
    }
}
