// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Measures a finite (FIR) or infinite (IIR) impulse response filter as it is applied:
//! its cutoffs, ripple, attenuation, delay and ringing.

use serde::{Deserialize, Serialize};

use crate::Result;
use crate::primitives::apply::convolve::convolve;
use crate::primitives::apply::fir::phase::{
    PhaseMode, minimum_phase, minimum_phase_half, require_symmetric_odd, symmetric,
};
use crate::primitives::design::response::{fir_magnitude_db, magnitude_db};
use crate::primitives::transients::ringing_length::estimate_ringing_samples;
use dsplib_core::invalid;

/// The filter a report describes, as it is applied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", tag = "kind")]
#[non_exhaustive]
pub enum ReportedFilter {
    /// FIR coefficients as designed, applied with this phase.
    Fir {
        /// The coefficients as designed. For [`PhaseMode::MinimumHalf`], the
        /// linear-phase design of `2n - 1` taps.
        taps: Vec<f64>,
        /// How the filter is applied.
        phase: PhaseMode,
    },
    /// IIR second-order sections, rows `[b0, b1, b2, 1, a1, a2]`.
    Iir {
        /// The cascade.
        sections: Vec<[f64; 6]>,
        /// Whether it runs forward and then backward, which squares the
        /// magnitude and cancels the phase.
        forward_backward: bool,
    },
}

/// Whether a band is meant to pass or to be removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum BandRole {
    /// The response should be flat here: the report gives its ripple.
    Pass,
    /// The response should be low here: the report gives its attenuation.
    Stop,
}

/// A band to measure, in hertz.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ReportBand {
    /// The band's lower edge.
    pub low_hz: f64,
    /// The band's upper edge, at or above `low_hz`.
    pub high_hz: f64,
    /// Pass or stop.
    pub role: BandRole,
}

/// The response over one [`ReportBand`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct BandMeasurement {
    /// The band measured.
    pub band: ReportBand,
    /// The lowest gain in the band, in decibels.
    pub min_db: f64,
    /// The highest gain in the band, in decibels.
    pub max_db: f64,
    /// For a pass band, the peak-to-peak ripple: `max_db - min_db`.
    pub ripple_db: Option<f64>,
    /// For a stop band, the attenuation at its weakest point: `-max_db`.
    pub attenuation_db: Option<f64>,
}

/// How long the filter delays its output.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", tag = "delay")]
pub enum Delay {
    /// Every frequency is delayed by the same amount.
    Constant {
        /// The delay in samples. Zero for a zero-phase application.
        samples: f64,
        /// The delay in seconds.
        seconds: f64,
    },
    /// The delay differs between frequencies: a minimum-phase FIR, an
    /// asymmetric FIR, or a single IIR pass.
    Varies,
}

/// The measured behavior of one filter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct FilterReport {
    /// Sampling rate in hertz.
    pub sample_rate_hz: f64,
    /// Every frequency where the applied response crosses -3 dB, ascending.
    pub minus_3_db_hz: Vec<f64>,
    /// Every frequency where the applied response crosses -6 dB, ascending.
    pub minus_6_db_hz: Vec<f64>,
    /// The response over each band the caller named, in the same order.
    pub bands: Vec<BandMeasurement>,
    /// How long the output is delayed.
    pub delay: Delay,
    /// Reports the last sample above a thousandth of the peak impulse response, or the search
    /// limit. A forward-backward IIR filter reports one pass. This follows MNE's
    /// `estimate_ringing_samples`.
    pub ringing_samples: usize,
    /// Whether each output sample depends only on the input up to it.
    pub causal: bool,
}

/// The rule of [`estimate_ringing_samples`] for a finite impulse response, which
/// is zero after its last value.
fn finite_ringing_samples(response: &[f64]) -> usize {
    const CHUNK: usize = 1000;
    const MAX_CHUNKS: usize = 100;
    let mut last_good = CHUNK;
    let mut threshold = 0.0_f64;
    for index in 0..MAX_CHUNKS {
        let chunk = response.get(index * CHUNK..).unwrap_or(&[]);
        let chunk = &chunk[..chunk.len().min(CHUNK)];
        let peak = chunk
            .iter()
            .fold(0.0_f64, |most, value| most.max(value.abs()));
        threshold = threshold.max(0.001 * peak);
        match chunk.iter().rposition(|value| value.abs() > threshold) {
            Some(position) => last_good = position,
            None => return (index * CHUNK + last_good).saturating_sub(CHUNK),
        }
    }
    CHUNK * MAX_CHUNKS
}

/// Finds the frequencies where `values` crosses `level`, in ascending order. Linear interpolation
/// locates crossings between grid points.
fn crossings(frequencies: &[f64], values: &[f64], level: f64) -> Vec<f64> {
    let mut found = Vec::new();
    for index in 1..values.len() {
        let (before, after) = (values[index - 1] - level, values[index] - level);
        if before == 0.0 {
            found.push(frequencies[index - 1]);
        } else if before * after < 0.0 {
            let fraction = before / (before - after);
            found.push(
                frequencies[index - 1] + fraction * (frequencies[index] - frequencies[index - 1]),
            );
        }
    }
    if values.last().is_some_and(|value| *value == level) {
        found.push(frequencies[frequencies.len() - 1]);
    }
    found
}

/// Measures `filter` at `sample_rate_hz` over `bands`, on a grid of
/// `grid_points` frequencies from zero to Nyquist.
///
/// # Measurements
///
/// The -3 and -6 dB crossings are interpolated between grid points. Ripple and attenuation
/// include the band edges. The applied response is the squared magnitude for a
/// forward-backward filter and the square root of the magnitude for
/// [`PhaseMode::MinimumHalf`].
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when the sampling
/// rate is not positive and finite, when `grid_points` is below two, when a
/// band is not within zero to Nyquist or its edges are reversed, when an FIR
/// has no taps or [`PhaseMode::Zero`] gets an even or asymmetric filter, or
/// when the IIR sections are empty, hold NaN or infinity, or have `a0` other than one.
/// Returns the errors of [`minimum_phase`], [`minimum_phase_half`],
/// [`convolve`] and [`estimate_ringing_samples`].
///
/// # Examples
///
/// ```
/// use dsplib_filter::{Delay, PhaseMode, ReportedFilter, filter_report};
///
/// let filter = ReportedFilter::Fir { taps: vec![0.25, 0.5, 0.25], phase: PhaseMode::Forward };
/// let report = filter_report(&filter, 500.0, &[], 1001)?;
/// // A three-tap smoother is half amplitude at a quarter of the sampling rate.
/// assert!((report.minus_6_db_hz[0] - 125.0).abs() < 0.5);
/// assert_eq!(report.delay, Delay::Constant { samples: 1.0, seconds: 0.002 });
/// assert!(report.causal);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn filter_report(
    filter: &ReportedFilter,
    sample_rate_hz: f64,
    bands: &[ReportBand],
    grid_points: usize,
) -> Result<FilterReport> {
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    if grid_points < 2 {
        return Err(invalid("a report grid needs at least two frequencies"));
    }
    let nyquist = sample_rate_hz / 2.0;
    for band in bands {
        if !(band.low_hz.is_finite()
            && band.high_hz.is_finite()
            && band.low_hz >= 0.0
            && band.high_hz <= nyquist
            && band.low_hz <= band.high_hz)
        {
            return Err(invalid(format!(
                "a report band runs upward within zero to the Nyquist frequency ({nyquist} Hz), not {} to {}",
                band.low_hz, band.high_hz
            )));
        }
    }
    let step = nyquist / (grid_points - 1) as f64;
    let mut frequencies: Vec<f64> = (0..grid_points).map(|index| index as f64 * step).collect();
    frequencies[grid_points - 1] = nyquist;
    let edges: Vec<f64> = bands
        .iter()
        .flat_map(|band| [band.low_hz, band.high_hz])
        .collect();

    // The applied response in decibels, on the grid and at the band edges.
    let (response, at_edges, delay, ringing_samples, causal) = match filter {
        ReportedFilter::Fir { taps, phase } => {
            if taps.is_empty() {
                return Err(invalid("a filter needs at least one coefficient"));
            }
            if *phase == PhaseMode::Zero {
                require_symmetric_odd(taps)?;
            }
            let scale = match phase {
                PhaseMode::ZeroDouble => 2.0,
                PhaseMode::MinimumHalf => 0.5,
                _ => 1.0,
            };
            let applied = |values: Vec<f64>| -> Vec<f64> {
                values.into_iter().map(|value| value * scale).collect()
            };
            let impulse = match phase {
                PhaseMode::Zero | PhaseMode::Forward => taps.clone(),
                PhaseMode::ZeroDouble => {
                    let reversed: Vec<f64> = taps.iter().rev().copied().collect();
                    convolve(taps, &reversed)?
                }
                PhaseMode::Minimum => minimum_phase(taps)?,
                PhaseMode::MinimumHalf => minimum_phase_half(taps)?,
            };
            let delay_samples = match phase {
                PhaseMode::Zero | PhaseMode::ZeroDouble => Some(0.0),
                PhaseMode::Forward if symmetric(taps) => Some((taps.len() as f64 - 1.0) / 2.0),
                _ => None,
            };
            (
                applied(fir_magnitude_db(taps, &frequencies, sample_rate_hz)?),
                applied(fir_magnitude_db(taps, &edges, sample_rate_hz)?),
                delay_samples,
                finite_ringing_samples(&impulse),
                matches!(
                    phase,
                    PhaseMode::Forward | PhaseMode::Minimum | PhaseMode::MinimumHalf
                ),
            )
        }
        ReportedFilter::Iir {
            sections,
            forward_backward,
        } => {
            let scale = if *forward_backward { 2.0 } else { 1.0 };
            let applied = |values: Vec<f64>| -> Vec<f64> {
                values.into_iter().map(|value| value * scale).collect()
            };
            (
                applied(magnitude_db(sections, &frequencies, sample_rate_hz)?),
                applied(magnitude_db(sections, &edges, sample_rate_hz)?),
                forward_backward.then_some(0.0),
                estimate_ringing_samples(sections)?,
                !forward_backward,
            )
        }
    };

    let measurements = bands
        .iter()
        .enumerate()
        .map(|(index, band)| {
            let inside = frequencies
                .iter()
                .zip(&response)
                .filter(|(frequency, _)| **frequency >= band.low_hz && **frequency <= band.high_hz)
                .map(|(_, value)| *value)
                .chain([at_edges[2 * index], at_edges[2 * index + 1]]);
            let (min_db, max_db) = inside
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
                    (low.min(value), high.max(value))
                });
            BandMeasurement {
                band: *band,
                min_db,
                max_db,
                ripple_db: (band.role == BandRole::Pass).then_some(max_db - min_db),
                attenuation_db: (band.role == BandRole::Stop).then_some(-max_db),
            }
        })
        .collect();

    Ok(FilterReport {
        sample_rate_hz,
        minus_3_db_hz: crossings(&frequencies, &response, -3.0),
        minus_6_db_hz: crossings(&frequencies, &response, -6.0),
        bands: measurements,
        delay: match delay {
            Some(samples) => Delay::Constant {
                samples,
                seconds: samples / sample_rate_hz,
            },
            None => Delay::Varies,
        },
        ringing_samples,
        causal,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BandRequest;
    use crate::primitives::design::iir::iir_design::{Band, Family, IirDesign};

    const RATE: f64 = 500.0;

    fn bandpass_taps() -> Vec<f64> {
        BandRequest::bandpass(1.0, 40.0)
            .resolve(RATE)
            .unwrap()
            .coefficients()
            .unwrap()
    }

    #[test]
    fn a_zero_phase_fir_reports_its_cutoffs_bands_and_ringing() {
        let taps = bandpass_taps();
        let bands = [
            ReportBand {
                low_hz: 2.0,
                high_hz: 38.0,
                role: BandRole::Pass,
            },
            ReportBand {
                low_hz: 50.0,
                high_hz: 250.0,
                role: BandRole::Stop,
            },
        ];
        let filter = ReportedFilter::Fir {
            taps: taps.clone(),
            phase: PhaseMode::Zero,
        };
        let report = filter_report(&filter, RATE, &bands, 8193).unwrap();
        // The -6 dB points lie in the middle of each transition: 0.5 and 45 Hz.
        assert_eq!(report.minus_6_db_hz.len(), 2, "{report:?}");
        assert!((report.minus_6_db_hz[0] - 0.5).abs() < 0.05, "{report:?}");
        assert!((report.minus_6_db_hz[1] - 45.0).abs() < 0.05, "{report:?}");
        assert!(report.bands[0].ripple_db.unwrap() < 0.1);
        // A Hamming taper gives about 50 dB at the stopband edge.
        assert!(report.bands[1].attenuation_db.unwrap() > 50.0, "{report:?}");
        assert_eq!(
            report.delay,
            Delay::Constant {
                samples: 0.0,
                seconds: 0.0
            }
        );
        assert!(!report.causal);
        assert!(report.ringing_samples > 0 && report.ringing_samples < taps.len());
        let text = serde_json::to_string(&report).unwrap();
        assert_eq!(serde_json::from_str::<FilterReport>(&text).unwrap(), report);
    }

    #[test]
    fn the_phase_decides_delay_and_causality() {
        let taps = bandpass_taps();
        let forward = filter_report(
            &ReportedFilter::Fir {
                taps: taps.clone(),
                phase: PhaseMode::Forward,
            },
            RATE,
            &[],
            1025,
        )
        .unwrap();
        let half = (taps.len() as f64 - 1.0) / 2.0;
        assert_eq!(
            forward.delay,
            Delay::Constant {
                samples: half,
                seconds: half / RATE
            }
        );
        assert!(forward.causal);
        let minimum = filter_report(
            &ReportedFilter::Fir {
                taps: taps.clone(),
                phase: PhaseMode::Minimum,
            },
            RATE,
            &[],
            1025,
        )
        .unwrap();
        assert_eq!(minimum.delay, Delay::Varies);
        assert!(minimum.causal);
        // A second pass squares the response: the -6 dB points become -12 dB points.
        let doubled = filter_report(
            &ReportedFilter::Fir {
                taps,
                phase: PhaseMode::ZeroDouble,
            },
            RATE,
            &[],
            8193,
        )
        .unwrap();
        assert!((doubled.minus_6_db_hz[1] - 45.0).abs() > 0.1);
    }

    #[test]
    fn an_iir_cascade_reports_its_three_decibel_point() {
        let sections = IirDesign {
            family: Family::Butterworth,
            band: Band::Highpass { cutoff_hz: 5.0 },
            order: 4,
        }
        .sections(RATE)
        .unwrap();
        let once = filter_report(
            &ReportedFilter::Iir {
                sections: sections.clone(),
                forward_backward: false,
            },
            RATE,
            &[],
            8193,
        )
        .unwrap();
        assert_eq!(once.minus_3_db_hz.len(), 1);
        assert!((once.minus_3_db_hz[0] - 5.0).abs() < 0.02, "{once:?}");
        assert_eq!(once.delay, Delay::Varies);
        assert!(once.causal);
        assert_eq!(
            once.ringing_samples,
            estimate_ringing_samples(&sections).unwrap()
        );
        let both = filter_report(
            &ReportedFilter::Iir {
                sections,
                forward_backward: true,
            },
            RATE,
            &[],
            8193,
        )
        .unwrap();
        assert!(!both.causal);
        assert!((both.minus_6_db_hz[0] - 5.0).abs() < 0.02, "{both:?}");
    }

    #[test]
    fn a_band_outside_nyquist_is_rejected() {
        let filter = ReportedFilter::Fir {
            taps: vec![0.25, 0.5, 0.25],
            phase: PhaseMode::Zero,
        };
        let band = ReportBand {
            low_hz: 10.0,
            high_hz: 300.0,
            role: BandRole::Pass,
        };
        assert!(filter_report(&filter, RATE, &[band], 65).is_err());
        assert!(filter_report(&filter, RATE, &[], 1).is_err());
    }
}
