// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Filter designs, their conversions and responses.
//!
//! [`IirDesign`](iir::IirDesign) takes hertz and returns second-order sections
//! `[b0, b1, b2, 1, a1, a2]`. The functions with SciPy's names match `scipy.signal`.

pub(crate) mod arithmetic;
pub mod fir;
pub mod iir;
pub mod order;
pub mod representation;
pub mod response;
