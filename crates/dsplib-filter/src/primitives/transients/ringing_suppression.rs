// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2019 nbara
// SPDX-FileCopyrightText: Alain de Cheveigné
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! Removes the ringing that a filter leaves after an event. The ringing is modeled as the impulse
//! response of a rational filter, fitted by [`steiglitz_mcbride`], and subtracted.
//!
//! Ported from `reduce_ringing` of meegkit 0.2.0 (BSD-3-Clause).

use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::primitives::apply::lfilter::lfilter;
use crate::primitives::design::iir::rational_fit::{
    SteiglitzMcBrideOptions, SteiglitzMcBrideStart, steiglitz_mcbride,
};
use crate::{Planar, PlanarBuf, Result};
use dsplib_core::execution::cancelled;
use dsplib_core::invalid;
use dsplib_utils::transform::SignalBlockLimits;

/// Configures [`ringing_suppression`]. The defaults match meegkit's `reduce_ringing`.
///
/// `fit_samples` is meegkit's `n_samples` and `lead_samples` is its `extra`. The orders and the
/// pass count are fixed in meegkit. Its `order` and `threshold` have no counterpart here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct RingingSuppression {
    /// Samples from each event over which the response is fitted and
    /// subtracted. Defaults to 100.
    pub fit_samples: usize,
    /// An event at or before this sample is skipped. Defaults to 50.
    pub lead_samples: usize,
    /// The numerator order of the fitted filter. Defaults to 8.
    pub numerator_order: usize,
    /// The denominator order of the fitted filter. Defaults to 8.
    pub denominator_order: usize,
    /// The Steiglitz-McBride passes and start. Defaults to 20 passes from
    /// [`SteiglitzMcBrideStart::Unit`]. meegkit starts from a constant, which cancels in
    /// the fit.
    pub fit: SteiglitzMcBrideOptions,
}

impl Default for RingingSuppression {
    fn default() -> Self {
        Self {
            fit_samples: 100,
            lead_samples: 50,
            numerator_order: 8,
            denominator_order: 8,
            fit: SteiglitzMcBrideOptions {
                iterations: 20,
                start: SteiglitzMcBrideStart::Unit,
            },
        }
    }
}

/// Subtracts from each channel the ringing after each event, as meegkit's `reduce_ringing` does.
///
/// Fits `fit_samples` samples from each event and skips events too close to either end.
/// If intervals overlap, the last event in the input list determines the shared samples.
///
/// # Errors
///
/// Returns [`DspError::Cancelled`](crate::DspError::Cancelled) when `cancel`
/// is set, [`DspError::Invalid`](crate::DspError::Invalid) when the block
/// exceeds `limits` or `fit_samples` is zero, and the errors of [`steiglitz_mcbride`].
pub fn ringing_suppression(
    input: Planar<'_>,
    events: &[usize],
    options: &RingingSuppression,
    limits: &SignalBlockLimits,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(input, cancel)?;
    let span = options.fit_samples;
    if span == 0 {
        return Err(invalid("the ringing fit needs at least one sample"));
    }
    let frames = input.frames();
    let mut output = input.to_buf();
    let mut pulse = vec![0.0; span];
    pulse[0] = 1.0;
    // As in meegkit, the fit covers the response followed by as many zeros. This
    // keeps the fitted filter's response short.
    let mut response = vec![0.0; 2 * span];
    for &event in events {
        if event <= options.lead_samples || event.saturating_add(span) >= frames {
            continue;
        }
        cancelled(cancel)?;
        for channel in 0..input.channels() {
            let samples = &input.channel(channel)[event..event + span];
            response[..span].copy_from_slice(samples);
            let fit = steiglitz_mcbride(
                &response,
                None,
                options.numerator_order,
                options.denominator_order,
                &options.fit,
            )?;
            let model = lfilter(&fit.numerator, &fit.denominator, &pulse, None)?.output;
            for ((cleaned, sample), ringing) in output.channel_mut(channel)[event..event + span]
                .iter_mut()
                .zip(samples)
                .zip(&model)
            {
                *cleaned = sample - ringing;
            }
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: SignalBlockLimits = SignalBlockLimits {
        max_channels: 4,
        max_frames: 4096,
        max_block_bytes: 1 << 20,
    };

    /// Two channels with the response of a resonant filter to a pulse at
    /// 300, plus a fixed ripple of amplitude `ripple`.
    fn ringing(ripple: f64) -> PlanarBuf {
        let (b, a) = ([0.1, 0.2, 0.1], [1.0, -1.2, 0.5]);
        let rows: Vec<Vec<f64>> = [1.0, -0.5]
            .iter()
            .map(|gain| {
                let mut pulse = vec![0.0; 600];
                pulse[300] = *gain;
                let mut row = lfilter(&b, &a, &pulse, None).unwrap().output;
                for (index, value) in row.iter_mut().enumerate() {
                    *value += ripple * (index as f64 * 1.3).sin();
                }
                row
            })
            .collect();
        PlanarBuf::from_rows(rows).unwrap()
    }

    #[test]
    fn the_response_to_an_event_is_removed_and_the_rest_is_untouched() {
        let block = ringing(0.0);
        let cancel = AtomicBool::new(false);
        let options = RingingSuppression {
            numerator_order: 2,
            denominator_order: 2,
            ..RingingSuppression::default()
        };
        // The event at 20 is inside `lead_samples`, and the event at 550 is within
        // `fit_samples` of the end. Both are skipped.
        let cleaned =
            ringing_suppression(block.view(), &[20, 300, 550], &options, &LIMITS, &cancel).unwrap();
        for channel in 0..2 {
            let (got, was) = (cleaned.channel(channel), block.channel(channel));
            assert_eq!(got[..300], was[..300]);
            assert_eq!(got[400..], was[400..]);
            let left = got[300..400].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            assert!(left < 1e-9, "{left}");
        }
    }

    #[test]
    fn every_setting_changes_the_fit() {
        let block = ringing(0.01);
        let cancel = AtomicBool::new(false);
        let run = |options: &RingingSuppression| {
            ringing_suppression(block.view(), &[300], options, &LIMITS, &cancel).unwrap()
        };
        let default = RingingSuppression::default();
        assert_eq!(
            (
                default.fit_samples,
                default.lead_samples,
                default.fit.iterations
            ),
            (100, 50, 20)
        );
        assert_eq!((default.numerator_order, default.denominator_order), (8, 8));
        let base = run(&default);
        let changes: [fn(&mut RingingSuppression); 5] = [
            |o| o.fit_samples = 60,
            |o| o.numerator_order = 1,
            |o| o.denominator_order = 1,
            |o| o.fit.iterations = 1,
            |o| o.fit.start = SteiglitzMcBrideStart::Prony,
        ];
        for change in changes {
            let mut options = default.clone();
            change(&mut options);
            assert_ne!(run(&options), base, "{options:?}");
        }
        let mut late = default.clone();
        late.lead_samples = 300;
        assert_eq!(run(&late), block);
        let mut none = default;
        none.fit_samples = 0;
        assert!(ringing_suppression(block.view(), &[300], &none, &LIMITS, &cancel).is_err());
    }
}
