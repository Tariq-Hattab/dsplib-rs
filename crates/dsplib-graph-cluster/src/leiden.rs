// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Leiden optimization of weighted modularity (Traag, Waltman and van Eck 2019).

#[cfg(feature = "libleidenalg")]
mod libleidenalg;
mod partition;
#[cfg(any(test, not(feature = "libleidenalg")))]
mod rust;

#[cfg(feature = "libleidenalg")]
pub use libleidenalg::leiden;
pub use partition::LeidenPartition;
#[cfg(not(feature = "libleidenalg"))]
pub use rust::leiden;
