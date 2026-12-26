// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! How long a cascade rings. The estimate follows MNE-Python (BSD-3-Clause).

use crate::primitives::apply::iir::kernel::{Cascade, Start};
use crate::{DspError, Result};

/// The samples in one search chunk.
const CHUNK: usize = 1000;
/// The default search limit in samples. A search that reaches it returns it.
const MAX_TRY: usize = 100_000;

/// Estimates how many samples a cascade rings: the position of the last sample of its
/// impulse response above a thousandth of the peak. Matches MNE's
/// `estimate_ringing_samples`.
///
/// # Search limits
///
/// The search ends at the first block of 1000 samples with no value above the
/// threshold. A search that reaches 100,000 samples returns 100,000. Use the result
/// as a padding length, up to the signal length less one.
///
/// # Examples
///
/// ```
/// use dsplib_filter::estimate_ringing_samples;
/// use dsplib_filter::primitives::design::iir::{Band, Family, IirDesign};
///
/// let sections = IirDesign {
///     family: Family::Butterworth,
///     band: Band::Highpass { cutoff_hz: 1.0 },
///     order: 4,
/// }
/// .sections(500.0)?;
/// let ringing = estimate_ringing_samples(&sections)?;
/// assert!(ringing > 400 && ringing < 600);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `sections` is empty, or when a row is
/// not finite or its `a0` is not one. It returns the same error for a section
/// with no steady state, which a pole at one causes.
/// Returns [`DspError::NonFinite`] when a response value is NaN or infinite,
/// which an unstable cascade causes.
pub fn estimate_ringing_samples(sections: &[[f64; 6]]) -> Result<usize> {
    estimate_ringing_samples_with_limit(sections, MAX_TRY)
}

/// Runs [`estimate_ringing_samples`] with a search limit of `max_try` samples.
///
/// The limit is rounded up to whole chunks of 1000 samples. A search that
/// reaches it returns the rounded limit.
///
/// # Errors
///
/// Returns the errors of [`estimate_ringing_samples`].
pub fn estimate_ringing_samples_with_limit(sections: &[[f64; 6]], max_try: usize) -> Result<usize> {
    if sections.is_empty()
        || sections
            .iter()
            .any(|row| row[3] != 1.0 || !row.iter().all(|value| value.is_finite()))
    {
        return Err(DspError::Invalid(
            "a cascade needs finite sections with a0 = 1".into(),
        ));
    }
    let mut cascade = Cascade::new(sections, 1)?;
    cascade.begin(Start::Rest)?;
    let mut chunk = vec![0.0; CHUNK];
    let mut last_good = CHUNK;
    let mut threshold = 0.0_f64;
    let chunks = max_try.div_ceil(CHUNK);
    for index in 0..chunks {
        chunk.fill(0.0);
        if index == 0 {
            chunk[0] = 1.0;
        }
        cascade.process(&mut chunk, false)?;
        let peak = chunk
            .iter()
            .fold(0.0_f64, |most, value| most.max(value.abs()));
        threshold = threshold.max(0.001 * peak);
        match chunk.iter().rposition(|value| value.abs() > threshold) {
            Some(position) => last_good = position,
            // `last_good` counts from the start of the chunk before. The result is zero
            // when the first chunk is all zeros.
            None => return Ok((index * CHUNK + last_good).saturating_sub(CHUNK)),
        }
    }
    Ok(CHUNK * chunks)
}
