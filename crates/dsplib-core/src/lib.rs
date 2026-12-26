// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Channel layouts, windowed reads and limits on parallel work for the `dsplib` crates.
//!
//! Use [`Planar`] to borrow rows, [`PlanarBuf`] to store them or [`Interleaved`] for frames.
//! See [`stream`] for windowed reads and [`execution`] for worker limits.
#![cfg_attr(doctest, doc = include_str!("../docs/getting-started.md"))]

#[cfg(feature = "cuda")]
#[doc(hidden)]
pub mod cuda;
mod error;
pub mod execution;
mod mem_layout;
pub mod stream;

pub use error::DspError;
pub(crate) use error::Result;
#[doc(hidden)]
pub use error::invalid;
pub use execution::placement::Placement;
pub use execution::workers::{
    EnteredPool, StageLimit, WorkerPool, all_finite, each_item, each_row, for_each_mut,
    in_worker_pool, job_bytes, job_frames, machine_workers, map_parallel, resolved_workers,
    set_job_bytes, set_worker_ceiling, split_reduce, with_stage_limit,
};
#[doc(hidden)]
pub use execution::workers::{StageLimited, carry_limit, limited_join};
pub use mem_layout::{Interleaved, Planar, PlanarBuf};
pub use stream::{
    SampleBlock, SampleSource, SampleWindow, each_span, read_window_aligned,
    read_window_aligned_into,
};
