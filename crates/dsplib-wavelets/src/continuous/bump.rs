// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The bump wavelet with a compact response. It follows MATLAB.

/// The response peaks at 1 at `omega0`. It vanishes when `|omega - omega0| >= bandwidth`.
pub(crate) fn response(omega: f64, omega0: f64, bandwidth: f64) -> f64 {
    let u = (omega - omega0) / bandwidth;
    if u.abs() < 1.0 {
        (1.0 - 1.0 / (1.0 - u * u)).exp()
    } else {
        0.0
    }
}
