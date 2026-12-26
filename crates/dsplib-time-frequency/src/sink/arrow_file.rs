// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Coefficient results in indexed Arrow scratch files on local storage. The sink
//! creates each file new and keeps it, also after a cancellation or a failure.

pub(crate) mod scratch;
pub(crate) mod sink;
pub(crate) mod store;

pub use scratch::{ScratchCompression, ScratchOptions, ScratchReceipt, time_frequency_cache_key};
pub use sink::ArrowTimeFrequencySink;
pub use store::{ArrowTimeFrequencyStore, CoefficientCacheOptions};
