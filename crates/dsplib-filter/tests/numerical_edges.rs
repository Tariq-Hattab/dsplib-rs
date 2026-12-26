// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Numerical edge cases of the filter length.

use dsplib_filter::{FilterLength, LengthTarget, PhaseMode, fir_filter_length};

#[test]
fn odd_tap_rounding_at_the_usize_limit() {
    let target = LengthTarget::WindowedSinc(PhaseMode::Zero);
    for count in [usize::MAX - 1, usize::MAX] {
        let taps = fir_filter_length(FilterLength::Taps(count), 1000.0, target).unwrap();
        assert_eq!(taps, usize::MAX);
    }
}
