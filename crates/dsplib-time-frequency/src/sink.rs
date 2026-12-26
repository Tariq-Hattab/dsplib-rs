// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Sinks that receive time-frequency coefficients, in memory or on disk.
//! A streamed transform uses the same FFT length as a dense one.

#[cfg(feature = "arrow")]
pub(crate) mod arrow_file;
pub(crate) mod async_write;
pub(crate) mod coefficient_sink;
pub(crate) mod memory;
pub(crate) mod metadata;

pub use coefficient_sink::TimeFrequencySink;
pub use memory::MemoryTimeFrequencySink;
pub use metadata::{TimeFrequencyAxis, TimeFrequencyMetadata};
