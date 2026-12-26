// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The closest sample, or the one before or after the point.

use crate::Interp1dKind;

/// The sample that `kind` takes at `x`: the closest, the next or the previous one.
pub(crate) fn nearest(y: &[f64], x: f64, kind: Interp1dKind) -> f64 {
    match kind {
        Interp1dKind::Nearest | Interp1dKind::NearestUp => {
            // Adding 0.5 can round the point just below the midpoint up to the next index.
            let low = x.floor() as usize;
            let fraction = x - low as f64;
            let later = fraction > 0.5 || (fraction == 0.5 && kind == Interp1dKind::NearestUp);
            y[low + usize::from(later)]
        }
        Interp1dKind::Next => y[x.ceil() as usize],
        _ => y[x.floor() as usize],
    }
}
