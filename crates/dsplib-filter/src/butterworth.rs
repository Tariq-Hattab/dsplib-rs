// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Butterworth filters: flat in the passband and falling steadily in the stopband.
//!
//! The functions match SciPy's `butter` and `buttap`.

use num_complex::Complex64;

use crate::Result;
use crate::primitives::design::iir::iir_design::Family;
use crate::primitives::design::iir::iirfilter::{
    BandType, Domain, IirCoefficients, IirOutput, iirfilter,
};
use crate::primitives::design::iir::prototype::{check_order, odd_indices};
use crate::primitives::design::representation::Zpk;

/// Designs a Butterworth [`iirfilter`].
///
/// # Errors
///
/// Returns the errors of [`iirfilter`].
pub fn butter(
    order: usize,
    wn: &[f64],
    band: BandType,
    domain: Domain,
    output: IirOutput,
) -> Result<IirCoefficients> {
    iirfilter(order, wn, Family::Butterworth, band, domain, output)
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-SnippetCopyrightText: 2003 SciPy Developers
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
/// Returns the Butterworth prototype, with its poles evenly spaced on the left
/// half of the unit circle. Matches SciPy's `buttap`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `order` is zero.
pub fn butterworth_prototype(order: usize) -> Result<Zpk> {
    check_order(order)?;
    let poles = odd_indices(order)
        .into_iter()
        .map(|m| -Complex64::new(0.0, std::f64::consts::PI * m / (2.0 * order as f64)).exp())
        .collect();
    Ok(Zpk {
        zeros: Vec::new(),
        poles,
        gain: 1.0,
    })
}
// SPDX-SnippetEnd
