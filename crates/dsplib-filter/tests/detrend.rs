// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of `detrend` that use only the public API.

use dsplib_filter::Detrend;
use dsplib_filter::detrend::{Fit, Trend, remove};

fn fit_one(mode: Detrend, values: &[f64]) -> Trend {
    let mut fit = Fit::new(mode, 1, values.len()).unwrap();
    for (index, chunk) in values.chunks(7).enumerate() {
        fit.observe(chunk, index * 7);
    }
    fit.finish(values.len()).unwrap()[0]
}

#[test]
fn the_none_mode_changes_nothing() {
    let values: Vec<f64> = (0..100).map(|i| i as f64).collect();
    let trend = fit_one(Detrend::None, &values);
    assert_eq!(trend, Trend::IDENTITY);
    let mut copy = values.clone();
    remove(&mut copy, 1, &[trend], 0);
    assert_eq!(copy, values);
}

#[test]
fn a_linear_fit_over_a_single_sample_is_rejected() {
    assert!(Fit::new(Detrend::Linear, 1, 1).is_err());
    assert!(Fit::new(Detrend::Constant, 1, 1).is_ok());
    assert!(Fit::new(Detrend::Linear, 0, 100).is_err());
}

#[test]
fn a_fit_that_did_not_see_the_whole_segment_is_rejected() {
    let mut fit = Fit::new(Detrend::Linear, 1, 100).unwrap();
    fit.observe(&[1.0, 2.0, 3.0], 0);
    assert!(fit.finish(100).is_err());
}
