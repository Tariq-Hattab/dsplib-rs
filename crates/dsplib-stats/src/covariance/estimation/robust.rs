// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Covariance estimators that limit the influence of outliers.

pub(super) mod huber;
mod m_estimator;
pub(super) mod mcd;
pub(super) mod student_t;
pub(super) mod tyler;
