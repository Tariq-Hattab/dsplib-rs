// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Infinite impulse response (IIR) filters, run as cascades of second-order sections.
//!
//! [`design`] builds the sections. A pass starts from rest, the steady state or
//! Gustafsson's states. [`crate::IirStream`] filters a long segment in blocks.

pub mod design;
