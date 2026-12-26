// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Decimation by a whole factor, with an anti-alias filter.
//!
//! [`decimate_segment`] checks the rejection of the supplied filter above the new Nyquist
//! frequency. [`decimate`] designs its own. Other resampling supports rational ratios.

use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use crate::resample::polyphase::rational::{PolyphaseFilter, PolyphasePadding, resample_poly};
use crate::upfirdn::{UpfirdnPadding, upfirdn};
use crate::{Detrend, Direction, Padding, Planar, PlanarBuf, Result, Window};
use dsplib_core::invalid;
use dsplib_core::stream::{SampleBlock, SampleSource, SampleWindow};
use dsplib_filter::primitives::apply::iir::checked_block_values;
use dsplib_filter::primitives::design::iir::{Band, Family, IirDesign};
use dsplib_filter::primitives::design::response::magnitude_db;
use dsplib_filter::{
    ContinuousSegment, ExecutionOptions, FilterPlan, FilterSpec, FilteredSegment, FirBand,
    FirDesign, InitialConditions, filter_segment, iir_segment, sosfiltfilt_pad_samples,
};

/// How many steps [`verify_antialias`] takes across the folding band.
const GUARD_POINTS: usize = 4096;

/// The decimation factor and the rejection the filter must reach.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecimationRequest {
    /// Keeps one sample out of every `factor` samples. The factor must be at least two.
    pub factor: usize,
    /// Input sampling rate in hertz. It sets the new Nyquist frequency. The samples carry no
    /// rate.
    pub sample_rate_hz: f64,
    /// The rejection, in decibels, that the caller requires everywhere above the
    /// new Nyquist. Checked against the forward-and-backward response that this
    /// crate applies.
    pub min_attenuation_db: f64,
}

/// A filtered segment with only every `factor`-th sample kept.
///
/// Each kept sample is a filtered value, never averaged or interpolated, at the
/// original sample's time.
#[derive(Debug)]
pub struct DecimatedSegment {
    filtered: FilteredSegment,
    factor: usize,
    count: usize,
    sample_rate_hz: f64,
}

impl DecimatedSegment {
    /// The sampling rate of the retained samples.
    pub fn sample_rate_hz(&self) -> f64 {
        self.sample_rate_hz / self.factor as f64
    }

    /// The number of retained samples.
    pub fn sample_count(&self) -> usize {
        self.count
    }

    /// The decimation factor: one sample in `factor` is kept.
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// The validated geometry and storage of the filtering that produced this result.
    pub fn plan(&self) -> &FilterPlan {
        &self.filtered.plan
    }

    /// The full-rate filtered segment this was taken from.
    pub fn filtered(&self) -> &FilteredSegment {
        &self.filtered
    }

    /// Reads the retained samples as a [`SampleSource`].
    pub fn open_source(&self) -> Box<dyn SampleSource + '_> {
        Box::new(DecimatedReader {
            inner: self.filtered.open_source(),
            factor: self.factor,
            count: self.count,
            max_block_bytes: self.filtered.max_block_bytes,
        })
    }

    /// Writes the retained samples as little-endian `f64` in bounded blocks.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `block_samples` is zero, or when one export block is larger than the
    /// `max_block_bytes` the segment was filtered with, or when reading the
    /// filtered result fails. Returns [`DspError::Io`](crate::DspError::Io)
    /// when writing to `writer` fails.
    pub fn write_f64_le<W: std::io::Write>(
        &self,
        writer: &mut W,
        block_samples: usize,
    ) -> Result<()> {
        if block_samples == 0 {
            return Err(invalid("export block size must be positive"));
        }
        let block_samples = block_samples.min(self.count.max(1));
        checked_block_values(
            block_samples,
            1,
            self.filtered.max_block_bytes,
            "decimated export block",
        )?;
        let mut source = self.open_source();
        let mut bytes = Vec::with_capacity(block_samples * 8);
        let mut start = 0;
        while start < self.count {
            let take = block_samples.min(self.count - start);
            let block = source.read_window(&SampleWindow {
                channels: vec![0],
                start_sample: start,
                sample_count: take,
            })?;
            bytes.clear();
            for value in &block.samples {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            writer.write_all(&bytes)?;
            start += take;
        }
        Ok(())
    }
}

/// Reads the filtered result in contiguous runs and keeps every `factor`-th
/// value, so the peak buffer holds one read window.
struct DecimatedReader<'a> {
    inner: Box<dyn SampleSource + 'a>,
    factor: usize,
    count: usize,
    max_block_bytes: u64,
}

impl SampleSource for DecimatedReader<'_> {
    fn channel_count(&self) -> usize {
        1
    }

    fn sample_count(&self) -> usize {
        self.count
    }

    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock> {
        if window.channels != [0] {
            return Err(invalid("a decimated result exposes exactly channel 0"));
        }
        let end = window
            .start_sample
            .checked_add(window.sample_count)
            .filter(|end| *end <= self.count)
            .ok_or_else(|| {
                invalid(format!(
                    "window {}..+{} exceeds the {} retained samples",
                    window.start_sample, window.sample_count, self.count
                ))
            })?;
        checked_block_values(
            window.sample_count,
            1,
            self.max_block_bytes,
            "decimated read window",
        )?;
        let mut samples = Vec::with_capacity(window.sample_count);
        if window.sample_count > 0 {
            let first = window.start_sample * self.factor;
            let last = (end - 1) * self.factor;
            let span = last - first + 1;
            let source = self.inner.read_window(&SampleWindow {
                channels: vec![0],
                start_sample: first,
                sample_count: span,
            })?;
            samples.extend(source.samples.iter().step_by(self.factor));
        }
        SampleBlock::new(
            window.channels.clone(),
            window.start_sample,
            window.sample_count,
            samples,
        )
    }
}

/// Checks the filter's attenuation at frequencies that fold into the retained band.
///
/// Returns the worst level above the new Nyquist after a forward and a backward pass, in decibels.
/// The check samples a grid and can miss a narrow peak. [`verify_antialias_on`] takes a finer grid.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
/// `factor` is below two, when `sample_rate_hz` or `min_attenuation_db` is not
/// positive and finite, when [`dsplib_filter::primitives::design::response::magnitude_db`]
/// rejects the sections, or when the worst level above the new Nyquist is
/// above `-min_attenuation_db`.
pub fn verify_antialias(sections: &[[f64; 6]], request: &DecimationRequest) -> Result<f64> {
    verify_antialias_on(sections, request, GUARD_POINTS)
}

/// [`verify_antialias`] with a grid of `points` steps across the folding band.
/// [`verify_antialias`] uses 4096 steps.
///
/// # Errors
///
/// Returns the errors of [`verify_antialias`], and
/// [`DspError::Invalid`](crate::DspError::Invalid) when `points` is zero.
pub fn verify_antialias_on(
    sections: &[[f64; 6]],
    request: &DecimationRequest,
    points: usize,
) -> Result<f64> {
    if points == 0 {
        return Err(invalid("the anti-alias check needs at least one step"));
    }
    if request.factor < 2 {
        return Err(invalid("a decimation factor must be two or more"));
    }
    if !(request.sample_rate_hz.is_finite() && request.sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    if !request.min_attenuation_db.is_finite() || request.min_attenuation_db <= 0.0 {
        return Err(invalid(
            "the required anti-alias rejection must be positive decibels",
        ));
    }
    let nyquist = request.sample_rate_hz / 2.0;
    let folding = nyquist / request.factor as f64;
    let grid: Vec<f64> = (0..=points)
        .map(|index| folding + (nyquist - folding) * index as f64 / points as f64)
        .collect();
    let one_pass = magnitude_db(sections, &grid, request.sample_rate_hz)?;
    // The forward and backward passes add the same attenuation in decibels.
    let worst = 2.0 * one_pass.into_iter().fold(f64::NEG_INFINITY, f64::max);
    if worst > -request.min_attenuation_db {
        return Err(invalid(format!(
            "the supplied cascade leaves {:.2} dB above the new Nyquist frequency of {folding:.4} Hz, \
             short of the {:.2} dB this request requires, so decimating with it would alias",
            worst, request.min_attenuation_db
        )));
    }
    Ok(worst)
}

/// Filters one segment and keeps every `factor`-th sample.
///
/// The caller's filter is verified against `request` before any filtering starts.
/// The rest is the ordinary [`filter_segment`] path.
///
/// # Errors
///
/// Returns the errors of [`verify_antialias`], then the errors of
/// [`filter_segment`].
pub fn decimate_segment<S: SampleSource + ?Sized>(
    source: &mut S,
    segment: ContinuousSegment,
    spec: &FilterSpec,
    options: &ExecutionOptions,
    request: &DecimationRequest,
    cancel: &AtomicBool,
) -> Result<DecimatedSegment> {
    verify_antialias(&spec.sections, request)?;
    let filtered = filter_segment(source, segment, spec, options, cancel)?;
    let count = filtered.plan.segment.sample_count.div_ceil(request.factor);
    Ok(DecimatedSegment {
        filtered,
        factor: request.factor,
        count,
        sample_rate_hz: request.sample_rate_hz,
    })
}

/// The anti-alias filter of [`decimate`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DecimationFilter {
    /// A Chebyshev type I low-pass of the order (8 when `None`), 0.05 dB
    /// ripple and cutoff `0.8 / factor` of Nyquist.
    #[default]
    Iir,
    /// A windowed-sinc low-pass with a Hamming window, cut at `1 / factor` of
    /// Nyquist. It has one more tap than the order (`20 factor` when `None`).
    Fir,
}

/// Keeps one sample in `factor` after an anti-alias filter. Matches SciPy's `decimate`.
///
/// `Iir` runs forward and backward with odd padding when `zero_phase`, else once from rest.
/// `Fir` runs [`resample_poly`] when `zero_phase`, else [`upfirdn`].
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `factor` is
/// zero. Returns the errors of the filter design, of [`iir_segment`], which
/// rejects a zero-phase channel no longer than the pad length, and of
/// [`resample_poly`] and [`upfirdn`]. The `Fir` design rejects more taps than
/// `fir_max_taps`.
pub fn decimate(
    input: Planar<'_>,
    factor: usize,
    order: Option<usize>,
    filter: DecimationFilter,
    zero_phase: bool,
    fir_max_taps: usize,
    cancel: &AtomicBool,
) -> Result<PlanarBuf> {
    if factor == 0 {
        return Err(invalid("a decimation factor must be one or more"));
    }
    if filter == DecimationFilter::Fir {
        let length = order
            .unwrap_or(20 * factor)
            .checked_add(1)
            .ok_or_else(|| invalid("the FIR order overflows"))?;
        let taps = FirDesign {
            taps: length,
            band: FirBand::Lowpass {
                cutoff_hz: 1.0 / factor as f64,
            },
            window: Window::Hamming,
            sample_rate_hz: 2.0,
            max_taps: fir_max_taps,
        }
        .coefficients()?;
        if zero_phase {
            return resample_poly(
                input,
                1,
                factor,
                PolyphaseFilter::Taps(&taps),
                PolyphasePadding::default(),
                cancel,
            );
        }
        let filtered = upfirdn(&taps, input, 1, factor, UpfirdnPadding::default(), cancel)?;
        let kept = input.frames().div_ceil(factor);
        let samples = filtered
            .rows()
            .flat_map(|row| row[..kept].iter().copied())
            .collect();
        return PlanarBuf::new(samples, input.channels());
    }
    let sections = IirDesign {
        family: Family::ChebyshevI { ripple_db: 0.05 },
        band: Band::Lowpass {
            cutoff_hz: 0.8 / factor as f64,
        },
        order: order.unwrap_or(8),
    }
    .sections(2.0)?;
    let spec = if zero_phase {
        FilterSpec {
            pad_samples: sosfiltfilt_pad_samples(&sections),
            sections,
            padding: Padding::Odd,
            detrend: Detrend::None,
            initial_conditions: InitialConditions::SteadyState,
            direction: Direction::ForwardBackward,
        }
    } else {
        FilterSpec {
            sections,
            padding: Padding::Odd,
            pad_samples: 0,
            detrend: Detrend::None,
            initial_conditions: InitialConditions::Rest,
            direction: Direction::Forward,
        }
    };
    let filtered = iir_segment(input, &spec, cancel)?;
    let kept = filtered
        .rows()
        .flat_map(|row| row.iter().step_by(factor).copied())
        .collect();
    PlanarBuf::new(kept, input.channels())
}
