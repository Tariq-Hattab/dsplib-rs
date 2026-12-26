// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Zeros, poles and gain.

use num_complex::Complex64;

/// The zeros, poles and gain of a transfer function.
#[derive(Debug, Clone, PartialEq)]
pub struct Zpk {
    /// The finite zeros.
    pub zeros: Vec<Complex64>,
    /// The poles.
    pub poles: Vec<Complex64>,
    /// The gain.
    pub gain: f64,
}
