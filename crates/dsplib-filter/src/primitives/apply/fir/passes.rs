// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2010 Stefan Klanke
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: GPL-3.0-or-later

//! Finite impulse response (FIR) filtering in each pass order: forward, reverse, both,
//! or the average of both orders.

use std::sync::atomic::AtomicBool;

use crate::detrend::{self, Detrend, fit_single};
use crate::primitives::apply::fir::phase::PhaseMode;
use crate::primitives::apply::fir::stream::{FirPadding, fir_segment};
use crate::{Direction, Planar, PlanarBuf, Result};
use dsplib_core::invalid;

/// Filters every channel with `taps` in the order of `direction`, after `detrend`.
///
/// One pass matches MATLAB's `filter` in steady state at the first value. Two match `filtfilt`.
/// FieldTrip uses [`Detrend::Constant`] for high-pass and band-pass, else [`Detrend::None`].
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when a two-pass order
/// gets at most `3 * (taps.len() - 1)` samples or a linear detrend gets fewer than two.
/// Returns [`DspError::NonFinite`](crate::DspError::NonFinite) for a trend that is not
/// finite, or the errors of [`fir_segment`].
pub fn fir_passes(
    input: Planar<'_>,
    taps: &[f64],
    direction: Direction,
    detrend: Detrend,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    let channels = input.channels();
    let frames = input.frames();
    let causal = |samples: &[f64]| -> Result<Vec<f64>> {
        Ok(fir_segment(
            Planar::new(samples, channels)?,
            taps,
            PhaseMode::Forward,
            FirPadding::EdgeUnlimited,
            cancel,
        )?
        .into_samples())
    };
    let both = |samples: &[f64]| -> Result<Vec<f64>> {
        let edge = 3 * taps.len().saturating_sub(1);
        if frames <= edge {
            return Err(invalid(format!(
                "a two-pass FIR filter of {} taps needs more than {edge} samples, got {frames}",
                taps.len()
            )));
        }
        let padded: Vec<f64> = samples
            .chunks(frames)
            .flat_map(|row| {
                let (first, last) = (row[0], row[frames - 1]);
                let before = (1..=edge).rev().map(move |k| 2.0 * first - row[k]);
                let after = (1..=edge).map(move |k| 2.0 * last - row[frames - 1 - k]);
                before.chain(row.iter().copied()).chain(after)
            })
            .collect();
        let twice = reversed(&causal(&reversed(&causal(&padded)?, channels))?, channels);
        Ok(twice
            .chunks(frames + 2 * edge)
            .flat_map(|row| row[edge..edge + frames].iter().copied())
            .collect())
    };
    let mut detrended = Vec::new();
    let samples = if detrend == Detrend::None {
        input.samples()
    } else {
        detrended.extend_from_slice(input.samples());
        for row in detrended.chunks_mut(frames) {
            let trend = fit_single(detrend, row)?;
            detrend::remove(row, 1, &[trend], 0);
        }
        &detrended
    };
    let output = match direction {
        Direction::Forward => causal(samples)?,
        Direction::Reverse => reversed(&causal(&reversed(samples, channels))?, channels),
        Direction::ForwardBackward => both(samples)?,
        Direction::BackwardForward => reversed(&both(&reversed(samples, channels))?, channels),
        Direction::AverageOfBothOrders => {
            let backward = reversed(&both(&reversed(samples, channels))?, channels);
            both(samples)?
                .iter()
                .zip(backward)
                .map(|(a, b)| 0.5 * (a + b))
                .collect()
        }
    };
    PlanarBuf::new(output, channels)
}

/// Each channel of a planar block in reverse time order.
fn reversed(samples: &[f64], channels: usize) -> Vec<f64> {
    samples
        .chunks(samples.len() / channels)
        .flat_map(|row| row.iter().rev().copied())
        .collect()
}
