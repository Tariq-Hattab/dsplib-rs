// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Estimates that shrink the sample covariance to a simpler matrix.

mod identity_target;
pub(super) mod ledoit_wolf;
pub(super) mod oas;
pub(super) mod schaefer_strimmer;
