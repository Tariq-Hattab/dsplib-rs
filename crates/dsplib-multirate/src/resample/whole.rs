// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Resampling of a whole segment in memory, by either method.

use std::sync::atomic::AtomicBool;

use super::rates::{rate_factors, scaled_frames};
use super::settings::SegmentResampleMethod;
use crate::resample::fft::segment::{FftOptions, fft_resample};
use crate::resample::polyphase::plan::PolyphasePlan;
use crate::{FftWindow, Planar, PlanarBuf, Result};
use dsplib_core::execution::{cancelled, check_array_bytes};
use dsplib_core::invalid;
use dsplib_filter::primitives::apply::run_rows;
use dsplib_utils::transform::{SignalBlockLimits, finite};

/// Output frames per window of the whole-segment polyphase method.
const SEGMENT_WINDOW_FRAMES: usize = 1 << 16;

/// Windows read ahead by the whole-segment polyphase method.
const SEGMENT_READ_AHEAD: usize = 2;

/// Resamples every channel of a segment from `input_rate_hz` to `output_rate_hz`.
///
/// The output has [`resampled_frames`](crate::resampled_frames) frames per channel.
/// Equal rates return a copy. For a custom window use [`resample_segment_fft`].
///
/// # Errors
///
/// Returns [`crate::DspError::Cancelled`] when `cancel` is set.
/// Returns [`crate::DspError::Invalid`] when the block exceeds `limits`, when
/// a channel has fewer than two frames, when [`rate_factors`] rejects the
/// rates, when a padded or resampled work array exceeds
/// `limits.max_block_bytes`, or when the polyphase filter would need more than
/// its `max_taps` or has an invalid Kaiser parameter.
/// Returns [`crate::DspError::NonFinite`] when an input or output sample is
/// NaN or infinite.
pub fn resample_segment(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    input_rate_hz: f64,
    output_rate_hz: f64,
    method: &SegmentResampleMethod,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    let method = match *method {
        SegmentResampleMethod::Fft {
            padding,
            window,
            pad,
        } => Method::Fft(FftOptions {
            padding,
            window: FftWindow::Shape(window),
            pad,
        }),
        SegmentResampleMethod::Polyphase { window, max_taps } => {
            Method::Polyphase { window, max_taps }
        }
    };
    resample(input, limits, input_rate_hz, output_rate_hz, method, cancel)
}

/// Resamples a padded segment with an FFT window given by a shape, array or function.
///
/// Equal rates return a copy without evaluating the window. Otherwise the window
/// applies to the full padded spectrum before the output is trimmed.
///
/// # Errors
///
/// Returns the FFT errors of [`resample_segment`], [`crate::DspError::Invalid`]
/// for a window of the wrong length and [`crate::DspError::NonFinite`] for
/// a NaN or infinite weight.
///
/// # Examples
///
/// ```
/// use dsplib_multirate::{FftOptions, FftPadding, FftWindow, PadMode, Planar,
///     SignalBlockLimits, resample_segment_fft};
/// use std::sync::atomic::AtomicBool;
///
/// let input = Planar::new(&[1.0, 2.0, -1.0, 3.0], 1)?;
/// let limits = SignalBlockLimits { max_channels: 1, max_frames: 8, max_block_bytes: 1024 };
/// let options = FftOptions {
///     padding: FftPadding::AtLeast(2),
///     pad: PadMode::ReflectLimited,
///     window: FftWindow::Function(&|f| 1.0 - f.abs()),
/// };
/// let output = resample_segment_fft(input, &limits, 100.0, 50.0, options, &AtomicBool::new(false))?;
/// assert_eq!(output.samples().len(), 2);
/// # Ok::<(), dsplib_multirate::DspError>(())
/// ```
pub fn resample_segment_fft(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    input_rate_hz: f64,
    output_rate_hz: f64,
    options: FftOptions<'_>,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    resample(
        input,
        limits,
        input_rate_hz,
        output_rate_hz,
        Method::Fft(options),
        cancel,
    )
}

enum Method<'a> {
    Fft(FftOptions<'a>),
    Polyphase {
        window: crate::Window,
        max_taps: usize,
    },
}

fn resample(
    input: Planar<'_>,
    limits: &SignalBlockLimits,
    input_rate_hz: f64,
    output_rate_hz: f64,
    method: Method<'_>,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    limits.validate(input, cancel)?;
    let frames = input.frames();
    if frames < 2 {
        return Err(invalid("resampling needs at least two frames per channel"));
    }
    let (up, down) = rate_factors(input_rate_hz, output_rate_hz)?;
    let output_frames = scaled_frames(frames, up, down)?;
    check_array_bytes(
        input.channels().saturating_mul(output_frames),
        8,
        limits.max_block_bytes,
        "resampled block",
    )?;
    if up == down {
        return PlanarBuf::new(input.samples().to_vec(), input.channels());
    }
    let output = match method {
        Method::Fft(options) => {
            fft_resample(input, limits, (up, down), output_frames, options, cancel)?
        }
        Method::Polyphase { window, max_taps } => {
            let plan = PolyphasePlan::new(frames, up, down, output_frames, window, max_taps)?;
            let channels: Vec<usize> = (0..input.channels()).collect();
            let mut output = vec![0.0; input.channels() * output_frames];
            let mut source = input;
            run_rows(
                &mut source,
                &channels,
                &plan,
                (SEGMENT_WINDOW_FRAMES, SEGMENT_READ_AHEAD),
                cancel,
                &mut |start, block: Planar<'_>| {
                    for (channel, values) in block.rows().enumerate() {
                        output[channel * output_frames + start..][..values.len()]
                            .copy_from_slice(values);
                    }
                    Ok(())
                },
            )?;
            output
        }
    };
    finite(&output)?;
    cancelled(cancel)?;
    PlanarBuf::new(output, input.channels())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::resample::FftPadding;

    pub(crate) fn tone(frequency_hz: f64, rate_hz: f64, frames: usize) -> Vec<f64> {
        (0..frames)
            .map(|index| (2.0 * std::f64::consts::PI * frequency_hz * index as f64 / rate_hz).sin())
            .collect()
    }

    pub(crate) fn limits(frames: usize) -> SignalBlockLimits {
        SignalBlockLimits {
            max_channels: 3,
            max_frames: frames,
            max_block_bytes: 1 << 26,
        }
    }

    fn resampled_tone(frequency_hz: f64, method: SegmentResampleMethod) -> Vec<f64> {
        let input = tone(frequency_hz, 500.0, 5000);
        resample_segment(
            Planar::new(&input, 1).unwrap(),
            &limits(5000),
            500.0,
            200.0,
            &method,
            &AtomicBool::new(false),
        )
        .unwrap()
        .samples()
        .to_vec()
    }

    fn peak(values: &[f64]) -> f64 {
        values
            .iter()
            .fold(0.0_f64, |most, value| most.max(value.abs()))
    }

    fn largest_error(left: &[f64], right: &[f64]) -> f64 {
        left.iter()
            .zip(right)
            .fold(0.0_f64, |most, (a, b)| most.max((a - b).abs()))
    }

    /// A 150 Hz tone would fold onto 50 Hz at 200 Hz. Away from the edges the
    /// anti-alias step removes it and keeps a 30 Hz tone. The FFT case is
    /// unpadded: the 5000-sample tones are periodic and leak nothing.
    #[test]
    fn a_tone_above_the_new_nyquist_does_not_alias() {
        for (method, rejection) in [
            (
                SegmentResampleMethod::Fft {
                    padding: FftPadding::AtLeast(0),
                    window: crate::Window::Rectangular,
                    pad: crate::PadMode::ReflectLimited,
                },
                1e-9,
            ),
            (
                SegmentResampleMethod::Polyphase {
                    window: crate::Window::Kaiser { beta: 5.0 },
                    max_taps: dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
                },
                1e-2,
            ),
        ] {
            let aliased = resampled_tone(150.0, method);
            assert_eq!(aliased.len(), 2000);
            assert!(peak(&aliased[100..1900]) < rejection, "{method:?}");
            let kept = resampled_tone(30.0, method);
            let error = largest_error(&kept[100..1900], &tone(30.0, 200.0, 2000)[100..1900]);
            assert!(error < 1e-2, "{method:?}: {error}");
        }
    }

    /// MNE 1.11.0 with `npad=125` gives the same 5250 input and 2100 output samples
    /// before trimming. The sharp spectral cutoff causes ringing near the ends.
    #[test]
    fn automatic_padding_keeps_the_time_axis() {
        let kept = resampled_tone(
            30.0,
            SegmentResampleMethod::Fft {
                padding: FftPadding::Auto,
                window: crate::Window::Rectangular,
                pad: crate::PadMode::ReflectLimited,
            },
        );
        let expected = tone(30.0, 200.0, 2000);
        assert_eq!(kept.len(), expected.len());
        for (trim, reference) in [
            (0, 0.0026946082138775695),
            (100, 0.0010368112809168162),
            (900, 0.00019104167658645643),
        ] {
            let range = trim..expected.len() - trim;
            let error = largest_error(&kept[range.clone()], &expected[range]);
            assert!((error - reference).abs() < 1e-12, "{trim}: {error}");
        }
    }

    #[test]
    fn excessive_padding_cannot_wrap_the_resampled_fft_length() {
        let method = SegmentResampleMethod::Fft {
            padding: FftPadding::AtLeast(usize::MAX / 4),
            window: crate::Window::Rectangular,
            pad: crate::PadMode::ReflectLimited,
        };
        let result = resample_segment(
            Planar::new(&[0.0, 1.0], 1).unwrap(),
            &limits(2),
            1.0,
            2.0,
            &method,
            &AtomicBool::new(false),
        );
        assert!(matches!(result, Err(crate::DspError::Invalid(_))));
    }
}
