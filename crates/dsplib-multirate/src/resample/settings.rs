// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The method, edge padding and stream settings of the resampling of one segment.

use serde::{Deserialize, Serialize};

/// How [`resample_segment`](crate::resample_segment) removes the band above the new
/// Nyquist frequency.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", tag = "method", deny_unknown_fields)]
#[non_exhaustive]
pub enum SegmentResampleMethod {
    /// Cuts the spectrum of the whole padded segment at the lower Nyquist frequency.
    Fft {
        /// The edge padding before the transform.
        padding: FftPadding,
        /// The frequency-domain window, rectangular by default. It is the periodic
        /// window of the padded length, centered on zero frequency and folded.
        /// For an array or function, use [`crate::resample_segment_fft`].
        #[serde(default = "rectangular")]
        window: crate::Window,
        /// The values in the pads. The default is
        /// [`PadMode::ReflectLimited`](crate::PadMode::ReflectLimited).
        #[serde(default)]
        pad: crate::PadMode,
    },
    /// Applies a polyphase anti-alias filter, with the edges reflected.
    Polyphase {
        /// The taper of the anti-alias filter. MNE's default is a Kaiser window
        /// with `beta` 5.
        window: crate::Window,
        /// The largest tap count the anti-alias filter builds.
        /// [`DEFAULT_FIR_TAP_LIMIT`](dsplib_filter::DEFAULT_FIR_TAP_LIMIT) when left out.
        #[serde(default = "dsplib_filter::primitives::design::fir::default_fir_tap_limit")]
        max_taps: usize,
    },
}

/// The default frequency-domain window of the FFT method.
fn rectangular() -> crate::Window {
    crate::Window::Rectangular
}

/// The edge padding of the FFT method.
///
/// The left pad and the padded length are whole multiples of the down factor, so
/// the rate ratio maps them to whole output samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FftPadding {
    /// At least `min(frames / 8, 100)` samples at each end. The number of
    /// down-factor periods grows until it has no prime factor above 7, for a fast
    /// transform.
    Auto,
    /// At least this many samples at each end.
    AtLeast(usize),
}

/// The rates, filter and window of one [`resample_stream`](crate::resample_stream) run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StreamResample {
    /// The source's sampling rate in hertz.
    pub input_rate_hz: f64,
    /// The new sampling rate in hertz.
    pub output_rate_hz: f64,
    /// The taper of the anti-alias filter, as in
    /// [`SegmentResampleMethod::Polyphase`].
    pub window: crate::Window,
    /// The largest tap count the anti-alias filter builds.
    /// [`DEFAULT_FIR_TAP_LIMIT`](dsplib_filter::DEFAULT_FIR_TAP_LIMIT) when left out.
    #[serde(default = "dsplib_filter::primitives::design::fir::default_fir_tap_limit")]
    pub max_taps: usize,
    /// Output frames per window. A window reads about
    /// `window_frames * input_rate_hz / output_rate_hz` frames per channel,
    /// plus the filter length.
    pub window_frames: usize,
    /// Windows a reader thread reads ahead of the workers, at least one.
    /// Peak memory grows by one input window per step.
    pub read_ahead: usize,
}
