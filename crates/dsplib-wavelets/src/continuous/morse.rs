// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Generalized Morse wavelets, after Lilly and Olhede (2012).

/// Evaluates `w^beta exp(-w^gamma)`, divided by its peak, as a function of `w / w_peak`.
/// Paul and both Gaussian derivative variants use this logarithmic form.
pub(crate) fn morse_shape(ratio: f64, beta: f64, gamma: f64) -> f64 {
    if ratio <= 0.0 {
        return 0.0;
    }
    let log_ratio = ratio.ln();
    let exponent = beta * (log_ratio - (gamma * log_ratio).exp_m1() / gamma);
    exponent.exp()
}

/// The peak angular frequency.
pub(crate) fn peak(beta: f64, gamma: f64) -> f64 {
    ((beta.ln() - gamma.ln()) / gamma).exp()
}
