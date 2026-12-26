// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Infinite impulse response (IIR) filters, run as cascades of second-order sections.
//!
//! A pass starts from rest, the steady state or Gustafsson's states. [`IirStream`] filters a
//! long segment in blocks.

pub(crate) mod batch;
pub(crate) mod filter;
pub(crate) mod gustafsson;
pub(crate) mod kernel;
pub(crate) mod plan;
pub(crate) mod storage;
pub(crate) mod stream;

pub use batch::{BatchOptions, BatchPlan, FilteredBatch, filter_segments, iir_segment};
pub use filter::{FilteredSegment, filter_segment};
#[doc(hidden)]
pub use plan::checked_block_values;
pub use plan::{
    ContinuousSegment, Direction, ExecutionOptions, FilterPlan, FilterSpec, InitialConditions,
    Padding, StoragePolicy, sosfiltfilt_pad_samples, validate_sections,
};
pub use stream::{IirBlocks, IirInput, IirStream};
