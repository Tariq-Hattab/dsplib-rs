// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The discrete prolate spheroidal sequences (DPSS), also called Slepian sequences or tapers.

mod concentration;
mod eigensolver;
mod interp;
mod norm;
mod sequences;
mod tapers;

pub use interp::{InterpolatedTapers, dpss_interpolated, dpss_interpolated_with};
pub(crate) use norm::slepian;
pub use norm::{DpssNorm, dpss_windows};
pub use sequences::{DpssIterations, dpss, dpss_sampled, dpss_sampled_with};
pub use tapers::Dpss;
use tapers::checked_samples;
