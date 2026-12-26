// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Paul wavelets, after Torrence and Compo (1998): Morse wavelets with `gamma = 1`.

use super::morse::morse_shape;

/// The response at `ratio` times the peak frequency.
pub(crate) fn response(ratio: f64, order: usize) -> f64 {
    morse_shape(ratio, order as f64, 1.0)
}
