// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2003-2022 Robert Oostenveld, Arjen Stolk
// SPDX-FileCopyrightText: 2003-2022 Andreas Widmann and Jan-Mathijs Schoffelen
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: GPL-3.0-or-later

//! Brickwall filtering without padding, after FieldTrip 20251218: the rejected bins of the
//! discrete Fourier transform (DFT) become zero.

use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use crate::primitives::design::fir::window::FirBand;
use crate::{DspError, Planar, PlanarBuf, Result};
use dsplib_core::execution::workers::each_row;
use dsplib_core::invalid;

/// Filters every channel by setting the Fourier bins that `band` rejects to zero. Matches
/// FieldTrip's `brickwall` filter type.
///
/// # Limits
///
/// Both edges belong to a band, and a single cutoff bin is removed. The channel is not
/// padded. Periodic wraparound, leakage and ringing limit this filter to inspection.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when the input has no samples, when the
/// sampling rate is not positive and finite, when a cutoff is not finite or not
/// strictly between zero and Nyquist, or when the lower cutoff is not below the
/// upper one. Returns [`DspError::NonFinite`] when a sample is NaN or infinite.
/// Returns [`DspError::Kernel`] when a transform fails.
///
/// # Examples
///
/// ```
/// use dsplib_filter::{FirBand, Planar, brickwall_filter};
///
/// // Tones at 10 Hz and 100 Hz. The low-pass keeps only the first.
/// let signal: Vec<f64> = (0..1000)
///     .map(|n| {
///         let t = n as f64 / 500.0;
///         (std::f64::consts::TAU * 10.0 * t).sin() + (std::f64::consts::TAU * 100.0 * t).sin()
///     })
///     .collect();
/// let input = Planar::new(&signal, 1)?;
/// let kept = brickwall_filter(input, 500.0, FirBand::Lowpass { cutoff_hz: 40.0 })?;
/// let expected = (std::f64::consts::TAU * 10.0 * 0.1).sin();
/// assert!((kept.samples()[50] - expected).abs() < 1e-9);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
pub fn brickwall_filter(
    input: Planar<'_>,
    sample_rate_hz: f64,
    band: FirBand,
) -> Result<PlanarBuf> {
    let frames = input.frames();
    if frames == 0 || input.channels() == 0 {
        return Err(invalid("a brickwall filter needs at least one sample"));
    }
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(invalid("sampling rate must be a positive frequency"));
    }
    let nyquist = sample_rate_hz / 2.0;
    let (low, high) = match band {
        FirBand::Lowpass { cutoff_hz } | FirBand::Highpass { cutoff_hz } => (cutoff_hz, cutoff_hz),
        FirBand::Bandpass { low_hz, high_hz } | FirBand::Bandstop { low_hz, high_hz } => {
            if low_hz >= high_hz {
                return Err(invalid(
                    "the lower cutoff frequency must be below the upper one",
                ));
            }
            (low_hz, high_hz)
        }
    };
    for edge in [low, high] {
        if !(edge.is_finite() && edge > 0.0 && edge < nyquist) {
            return Err(invalid(format!(
                "a cutoff frequency must lie strictly between zero and the Nyquist frequency ({nyquist} Hz), not {edge}"
            )));
        }
    }
    if !input.samples().iter().all(|value| value.is_finite()) {
        return Err(DspError::NonFinite("brickwall input"));
    }
    let keep = |frequency: f64| match band {
        FirBand::Lowpass { .. } => frequency < high,
        FirBand::Highpass { .. } => frequency > low,
        FirBand::Bandpass { .. } => frequency >= low && frequency <= high,
        FirBand::Bandstop { .. } => frequency < low || frequency > high,
    };

    let mut planner = RealFftPlanner::<f64>::new();
    let forward = planner.plan_fft_forward(frames);
    let inverse = planner.plan_fft_inverse(frames);
    let mask: Vec<bool> = (0..frames / 2 + 1)
        .map(|bin| keep(bin as f64 * sample_rate_hz / frames as f64))
        .collect();
    let mut output = PlanarBuf::zeros(input.channels(), frames)?;
    let scale = 1.0 / frames as f64;
    let forward = forward.as_ref();
    let inverse = inverse.as_ref();
    each_row(&mut output, |channel, out| -> Result<()> {
        let mut buffer = input.channel(channel).to_vec();
        let mut spectrum = forward.make_output_vec();
        let mut forward_work = forward.make_scratch_vec();
        let mut inverse_work = inverse.make_scratch_vec();
        forward
            .process_with_scratch(&mut buffer, &mut spectrum, &mut forward_work)
            .map_err(|error| DspError::Kernel(format!("forward FFT failed: {error}")))?;
        for (bin, kept) in spectrum.iter_mut().zip(&mask) {
            if !kept {
                *bin = Complex::new(0.0, 0.0);
            }
        }
        // The inverse transform needs zero imaginary parts at DC and Nyquist.
        spectrum[0].im = 0.0;
        if frames.is_multiple_of(2) {
            let last = spectrum.len() - 1;
            spectrum[last].im = 0.0;
        }
        inverse
            .process_with_scratch(&mut spectrum, out, &mut inverse_work)
            .map_err(|error| DspError::Kernel(format!("inverse FFT failed: {error}")))?;
        for value in out.iter_mut() {
            *value *= scale;
        }
        Ok(())
    })?;
    Ok(output)
}
