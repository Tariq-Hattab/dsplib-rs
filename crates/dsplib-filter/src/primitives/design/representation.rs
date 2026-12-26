// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The three forms of a filter and their conversions: polynomials `b` and `a`, zeros and poles
//! with a gain, and second-order sections.

pub(crate) mod polynomial;
pub(crate) mod sos;
mod zpk;

pub use polynomial::{sos2tf, sos2zpk, tf2zpk, zpk2tf};
pub use sos::{Pairing, tf2sos, zpk2sos};
pub use zpk::Zpk;
