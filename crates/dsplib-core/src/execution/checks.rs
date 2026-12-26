// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The checks of the cancellation flag and of array sizes.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::{DspError, Result, invalid};

/// Checks the cancellation flag.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`] when `cancel` is set.
pub fn cancelled(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(DspError::Cancelled)
    } else {
        Ok(())
    }
}

/// Returns the bytes in `count` values of `width` bytes each.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the size overflows.
pub fn bytes(count: usize, width: usize) -> Result<u64> {
    count
        .checked_mul(width)
        .filter(|value| *value <= isize::MAX as usize)
        .and_then(|value| u64::try_from(value).ok())
        .ok_or_else(|| invalid("the array size overflows"))
}

/// Checks that an array of `count` values of `width` bytes each fits in
/// `ceiling` bytes. `name` labels the array in the error.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the size overflows or exceeds `ceiling`.
pub fn check_array_bytes(count: usize, width: usize, ceiling: u64, name: &str) -> Result<()> {
    let length = bytes(count, width)?;
    if length > ceiling {
        return Err(invalid(format!(
            "{name} needs {length} bytes, limit is {ceiling}"
        )));
    }
    Ok(())
}
