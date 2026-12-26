// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of `time_frequency::frame` that use only the public API.

use realfft::RealFftPlanner;

use dsplib_time_frequency::Detrend;
use dsplib_time_frequency::stft::frame::transform_frame;

#[test]
fn a_frame_with_a_short_taper_or_buffer_is_rejected() {
    let forward = RealFftPlanner::<f64>::new().plan_fft_forward(8);
    let mut spectrum = forward.make_output_vec();
    let mut scratch = forward.make_scratch_vec();
    let samples = [1.0; 8];
    let mut buffer = forward.make_input_vec();
    let mut run = |taper: &[f64], buffer: &mut [f64]| {
        transform_frame(
            &samples,
            taper,
            Detrend::None,
            forward.as_ref(),
            buffer,
            &mut spectrum,
            &mut scratch,
        )
    };
    assert!(run(&[1.0; 7], &mut buffer).is_err());
    assert!(run(&[1.0; 8], &mut [0.0; 6]).is_err());
    assert!(run(&[1.0; 8], &mut buffer).is_ok());
}
