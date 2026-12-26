// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Polyphase resampling one window at a time, from a source or from samples fed in
//! pieces. The windows equal the whole-segment result bit for bit.

use std::sync::atomic::AtomicBool;

use super::rates::{rate_factors, scaled_frames};
use super::settings::StreamResample;
use crate::resample::polyphase::plan::PolyphasePlan;
use crate::{Planar, Result};
use dsplib_core::execution::cancelled;
use dsplib_core::invalid;
use dsplib_core::stream::{SampleSource, SampleWindow, read_window_aligned};
use dsplib_filter::IncrementalWindows;
use dsplib_filter::primitives::apply::run_rows;
use dsplib_utils::transform::finite;

/// Resamples `channels` of `source` by the polyphase method, one window at a time.
///
/// `sink` gets each window in order, with its first output frame and borrowed rows in `channels`
/// order. Copy rows to keep them after the call. A later window can fail.
///
/// # Returns
///
/// The output frame count, [`resampled_frames`](crate::resampled_frames). Together the
/// windows equal [`resample_segment`](crate::resample_segment) with
/// [`SegmentResampleMethod::Polyphase`](crate::SegmentResampleMethod::Polyphase) over the
/// whole channels, bit for bit, so only the two ends of the recording see the reflected edge.
///
/// # Errors
///
/// Returns [`crate::DspError::Cancelled`] when `cancel` is set.
/// Returns [`crate::DspError::Invalid`] when `channels` is empty, when
/// `window_frames` or `read_ahead` is zero, when the channels differ in length
/// or have fewer than two frames, when [`rate_factors`] rejects the rates, or
/// when the filter would need more than `request.max_taps` taps or has an
/// invalid Kaiser parameter. The same error covers overflow in reflected or upsampled lengths.
/// Returns [`crate::DspError::NonFinite`] when an output sample is NaN or
/// infinite. A non-finite input sample causes this.
/// Returns the errors of `source` and of `sink`.
pub fn resample_stream<S, F>(
    source: &mut S,
    channels: &[usize],
    request: &StreamResample,
    cancel: &AtomicBool,
    mut sink: F,
) -> Result<usize>
where
    S: SampleSource + Send + ?Sized,
    F: FnMut(usize, Planar<'_>) -> Result<()>,
{
    let Some(&lead) = channels.first() else {
        return Err(invalid("resampling needs at least one channel"));
    };
    if request.window_frames == 0 {
        return Err(invalid("a resampling window needs at least one frame"));
    }
    if request.read_ahead == 0 {
        return Err(invalid(
            "resampling needs a read-ahead of at least one window",
        ));
    }
    let frames = source.channel_sample_count(lead)?;
    for &channel in channels {
        if source.channel_sample_count(channel)? != frames {
            return Err(invalid("the resampled channels differ in length"));
        }
    }
    if frames < 2 {
        return Err(invalid("resampling needs at least two frames per channel"));
    }
    let (up, down) = rate_factors(request.input_rate_hz, request.output_rate_hz)?;
    let output_frames = scaled_frames(frames, up, down)?;
    if up == down {
        let mut start = 0;
        while start < frames {
            cancelled(cancel)?;
            let take = request.window_frames.min(frames - start);
            let block = read_window_aligned(
                source,
                &SampleWindow {
                    channels: channels.to_vec(),
                    start_sample: start,
                    sample_count: take,
                },
            )?;
            finite(&block.samples)?;
            sink(start, Planar::new(&block.samples, channels.len())?)?;
            start += take;
        }
        return Ok(frames);
    }
    let plan = PolyphasePlan::new(
        frames,
        up,
        down,
        output_frames,
        request.window,
        request.max_taps,
    )?;
    run_rows(
        source,
        channels,
        &plan,
        (request.window_frames, request.read_ahead),
        cancel,
        &mut sink,
    )?;
    Ok(output_frames)
}

/// Prepares [`resample_stream`] for one segment fed in pieces.
///
/// Each of the `channels` channels holds `frames` samples. Equal rates pass the samples through.
/// The filter has the taper `window` and at most `max_taps` taps.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when `channels` or `window_frames`
/// is zero, when `frames` is below two, and the errors of
/// [`resample_stream`] for the rates and the filter.
pub fn polyphase_windows(
    channels: usize,
    frames: usize,
    (input_rate_hz, output_rate_hz): (f64, f64),
    window: crate::Window,
    window_frames: usize,
    max_taps: usize,
) -> Result<IncrementalWindows> {
    if frames < 2 {
        return Err(invalid("resampling needs at least two frames per channel"));
    }
    let (up, down) = rate_factors(input_rate_hz, output_rate_hz)?;
    if up == down {
        return IncrementalWindows::from_kernel(None, channels, frames, window_frames);
    }
    let output_frames = scaled_frames(frames, up, down)?;
    let plan = PolyphasePlan::new(frames, up, down, output_frames, window, max_taps)?;
    IncrementalWindows::from_kernel(Some(Box::new(plan)), channels, frames, window_frames)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DspError;
    use crate::resample::whole::tests::{limits, tone};
    use crate::resample::{SegmentResampleMethod, resample_segment};

    /// Passes `input` through `push` in pieces of `piece` samples and joins the outputs,
    /// one channel after the other.
    fn fed_in_pieces(
        mut push: impl FnMut(Planar<'_>) -> Result<Option<crate::PlanarBuf>>,
        input: Planar<'_>,
        piece: usize,
    ) -> Vec<f64> {
        let mut rows = vec![Vec::new(); input.channels()];
        let mut start = 0;
        while start < input.frames() {
            let end = (start + piece).min(input.frames());
            let part: Vec<f64> = input
                .rows()
                .flat_map(|row| row[start..end].iter().copied())
                .collect();
            let pushed = push(Planar::new(&part, input.channels()).unwrap()).unwrap();
            if let Some(output) = pushed {
                for (row, values) in rows.iter_mut().zip(output.rows()) {
                    row.extend_from_slice(values);
                }
            }
            start = end;
        }
        rows.concat()
    }

    /// Every window size and read-ahead gives the whole-segment result, bit
    /// for bit, for downsampling, for upsampling, and for lengths the ratio does
    /// not divide.
    #[test]
    fn the_stream_equals_the_whole_segment() {
        let frames = 3001;
        let mut input = tone(37.0, 2048.0, frames);
        input.extend(tone(410.0, 2048.0, frames));
        input.extend((0..frames).map(|index| ((index * 7919) % 101) as f64 - 50.0));
        let block = Planar::new(&input, 3).unwrap();
        let cancel = AtomicBool::new(false);
        for (input_rate, output_rate) in [(2048.0, 500.0), (2048.0, 256.0), (500.0, 2048.0)] {
            let whole = resample_segment(
                block,
                &limits(frames),
                input_rate,
                output_rate,
                &SegmentResampleMethod::Polyphase {
                    window: crate::Window::Kaiser { beta: 5.0 },
                    max_taps: dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
                },
                &cancel,
            )
            .unwrap();
            for (window_frames, read_ahead) in [(1, 1), (7, 3), (333, 2), (100_000, 1)] {
                let request = StreamResample {
                    input_rate_hz: input_rate,
                    output_rate_hz: output_rate,
                    window: crate::Window::Kaiser { beta: 5.0 },
                    window_frames,
                    read_ahead,
                    max_taps: dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
                };
                let in_place = streamed(&mut { block }, &request, &cancel, whole.frames());
                let copied = streamed(&mut Copied(block), &request, &cancel, whole.frames());
                for values in [in_place, copied] {
                    assert!(
                        values
                            .unwrap()
                            .iter()
                            .zip(whole.samples())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{input_rate} to {output_rate} Hz in windows of {window_frames}"
                    );
                }
                for result in [
                    streamed(&mut { block }, &request, &AtomicBool::new(true), 1),
                    streamed(&mut Copied(block), &request, &AtomicBool::new(true), 1),
                ] {
                    assert!(matches!(result, Err(DspError::Cancelled)));
                }
            }
        }
    }

    /// Pieces of every size give the whole-segment result bit for bit, also
    /// for a segment shorter than the filter, whose reads fold several times.
    #[test]
    fn samples_fed_in_pieces_give_the_whole_segment() {
        let cancel = AtomicBool::new(false);
        for frames in [3001, 5] {
            let mut input = tone(37.0, 2048.0, frames);
            input.extend(tone(410.0, 2048.0, frames));
            input.extend((0..frames).map(|index| ((index * 7919) % 101) as f64 - 50.0));
            let block = Planar::new(&input, 3).unwrap();
            for rates in [(2048.0, 500.0), (500.0, 2048.0), (500.0, 500.0)] {
                let whole = resample_segment(
                    block,
                    &limits(frames),
                    rates.0,
                    rates.1,
                    &SegmentResampleMethod::Polyphase {
                        window: crate::Window::Kaiser { beta: 5.0 },
                        max_taps: dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
                    },
                    &cancel,
                )
                .unwrap();
                for (window_frames, piece) in [(1, 1), (7, 3), (333, 1000), (100_000, 100_000)] {
                    let mut stream = polyphase_windows(
                        3,
                        frames,
                        rates,
                        crate::Window::Kaiser { beta: 5.0 },
                        window_frames,
                        dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
                    )
                    .unwrap();
                    assert_eq!(stream.output_frames(), whole.frames());
                    let fed = fed_in_pieces(|piece| stream.push(piece, &cancel), block, piece);
                    assert!(
                        fed.len() == whole.samples().len()
                            && fed
                                .iter()
                                .zip(whole.samples())
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{frames} at {rates:?} in windows of {window_frames}, pieces of {piece}"
                    );
                }
            }
        }
    }

    /// A range's filter phase comes from its output samples, so a range at any
    /// start gives the whole-segment result bit for bit, also where a read
    /// folds at an end.
    #[test]
    fn computed_ranges_land_on_the_whole_segment_grid() {
        let cancel = AtomicBool::new(false);
        let frames = 3001;
        let mut input = tone(37.0, 2048.0, frames);
        input.extend((0..frames).map(|index| ((index * 7919) % 101) as f64 - 50.0));
        let block = Planar::new(&input, 2).unwrap();
        for rates in [(2048.0, 500.0), (500.0, 2048.0), (2048.0, 1000.0)] {
            let whole = resample_segment(
                block,
                &limits(frames),
                rates.0,
                rates.1,
                &SegmentResampleMethod::Polyphase {
                    window: crate::Window::Kaiser { beta: 5.0 },
                    max_taps: dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
                },
                &cancel,
            )
            .unwrap();
            let stream = polyphase_windows(
                2,
                frames,
                rates,
                crate::Window::Kaiser { beta: 5.0 },
                1,
                dsplib_filter::DEFAULT_FIR_TAP_LIMIT,
            )
            .unwrap();
            let outputs = stream.output_frames();
            for wanted in [
                0..1,
                1..2,
                outputs - 1..outputs,
                outputs / 2..outputs / 2 + 1,
                outputs / 3 + 1..2 * outputs / 3 + 3,
            ] {
                let reads = stream.source_samples(wanted.clone());
                let held: Vec<f64> = block
                    .rows()
                    .flat_map(|row| row[reads.clone()].iter().copied())
                    .collect();
                let output = stream
                    .compute_range(
                        wanted.clone(),
                        Planar::new(&held, 2).unwrap(),
                        reads.start,
                        &cancel,
                    )
                    .unwrap();
                for channel in 0..2 {
                    assert!(
                        output
                            .channel(channel)
                            .iter()
                            .zip(&whole.channel(channel)[wanted.clone()])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{rates:?}, range {wanted:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn impossible_polyphase_lengths_fail_before_window_planning() {
        for (frames, rate) in [(usize::MAX, 0.5), (usize::MAX / 8, 8.0)] {
            let result = polyphase_windows(1, frames, (1.0, rate), crate::Window::Hann, 64, 512);
            assert!(matches!(result, Err(crate::DspError::Invalid(_))));
        }
    }

    /// 1000 to 250 Hz designs 81 taps. Every form of the method builds them
    /// with a `max_taps` of 81 and rejects them with 80.
    #[test]
    fn a_small_max_taps_rejects_the_polyphase_filter() {
        let (frames, rates) = (400, (1000.0, 250.0));
        let input = tone(30.0, 1000.0, 3 * frames);
        let block = Planar::new(&input, 3).unwrap();
        let cancel = AtomicBool::new(false);
        let window = crate::Window::Kaiser { beta: 5.0 };
        for (max_taps, builds) in [(81, true), (80, false)] {
            let method = SegmentResampleMethod::Polyphase { window, max_taps };
            let whole =
                resample_segment(block, &limits(frames), rates.0, rates.1, &method, &cancel);
            let request = StreamResample {
                input_rate_hz: rates.0,
                output_rate_hz: rates.1,
                window,
                max_taps,
                window_frames: 64,
                read_ahead: 1,
            };
            let stream = streamed(&mut { block }, &request, &cancel, frames / 4);
            let pieces = polyphase_windows(3, frames, rates, window, 64, max_taps);
            for result in [whole.map(|_| ()), stream.map(|_| ()), pieces.map(|_| ())] {
                match result {
                    Ok(()) => assert!(builds),
                    Err(error) => {
                        assert!(!builds && error.to_string().contains("max_taps"), "{error}");
                    }
                }
            }
        }
    }

    /// A source that copies every window, as a recording reader does.
    struct Copied<'a>(Planar<'a>);

    impl SampleSource for Copied<'_> {
        fn read_window(
            &mut self,
            window: &SampleWindow,
        ) -> Result<dsplib_core::stream::SampleBlock> {
            self.0.read_window(window)
        }

        fn channel_count(&self) -> usize {
            self.0.channels()
        }

        fn sample_count(&self) -> usize {
            self.0.frames()
        }
    }

    /// The planar output of [`resample_stream`] over channels 0 to 2.
    fn streamed<S: SampleSource + Send>(
        source: &mut S,
        request: &StreamResample,
        cancel: &AtomicBool,
        output_frames: usize,
    ) -> Result<Vec<f64>> {
        let mut values = vec![0.0; 3 * output_frames];
        let frames = resample_stream(source, &[0, 1, 2], request, cancel, |start, window| {
            for (channel, row) in window.rows().enumerate() {
                values[channel * output_frames + start..][..row.len()].copy_from_slice(row);
            }
            Ok(())
        })?;
        assert_eq!(frames, output_frames);
        Ok(values)
    }
}
