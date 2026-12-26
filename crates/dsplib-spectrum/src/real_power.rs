// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Bin powers of an even-length signal from a half-size fast Fourier transform (FFT), without
//! storing the spectrum. The arithmetic follows Henrik Enquist's `realfft` 3.5 (MIT), so the
//! powers match the `norm_sqr` of its output bit for bit.

use std::sync::Arc;

use rustfft::num_complex::Complex64 as Complex;
use rustfft::{Fft, FftPlanner};

use crate::Result;
use dsplib_core::invalid;

/// Computes power in each frequency bin of a real-valued signal of fixed, even length.
/// Each power is the squared magnitude of the Fourier coefficient, without scaling.
pub struct RealPowerPlan {
    length: usize,
    fft: Arc<dyn Fft<f64>>,
    twiddles: Vec<Complex>,
}

impl RealPowerPlan {
    /// Plans the transform of real-valued segments of `length` points.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when `length` is zero or odd.
    pub fn new(length: usize) -> Result<Self> {
        if length == 0 || !length.is_multiple_of(2) {
            return Err(invalid(format!(
                "real power transform length {length} must be even and positive"
            )));
        }
        let twiddle_count = if length.is_multiple_of(4) {
            length / 4
        } else {
            length / 4 + 1
        };
        let constant = -2.0 * std::f64::consts::PI / length as f64;
        let twiddles = (1..twiddle_count)
            .map(|index| {
                let angle = constant * index as f64;
                Complex::new(angle.cos(), angle.sin()) * 0.5
            })
            .collect();
        Ok(Self {
            length,
            fft: FftPlanner::new().plan_fft_forward(length / 2),
            twiddles,
        })
    }

    /// Returns the transform length.
    #[must_use]
    pub fn length(&self) -> usize {
        self.length
    }

    /// Returns the number of bins, `length() / 2 + 1`.
    #[must_use]
    pub fn bins(&self) -> usize {
        self.length / 2 + 1
    }

    /// Allocates the working memory of [`Self::transform`]. Each thread needs its own.
    #[must_use]
    pub fn buffers(&self) -> RealPowerBuffers {
        let zero = Complex::new(0.0, 0.0);
        RealPowerBuffers {
            packed: vec![zero; self.length / 2],
            spectrum: vec![zero; self.length / 2],
            scratch: vec![zero; self.fft.get_outofplace_scratch_len()],
        }
    }

    /// Tapers `segment`, pads it with zeros to [`Self::length`] points and transforms it.
    ///
    /// It calls `each(bin, power)` once for every bin, in no fixed order.
    /// `buffers` must come from [`Self::buffers`] of a plan of this length.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when the segment is longer than the
    /// plan, the taper is shorter than the segment, or the buffers are for another
    /// length.
    pub fn transform(
        &self,
        segment: &[f64],
        taper: &[f64],
        buffers: &mut RealPowerBuffers,
        mut each: impl FnMut(usize, f64),
    ) -> Result<()> {
        let half = self.length / 2;
        let RealPowerBuffers {
            packed,
            spectrum,
            scratch,
        } = buffers;
        if segment.len() > self.length
            || taper.len() < segment.len()
            || packed.len() != half
            || spectrum.len() != half
            || scratch.len() != self.fft.get_outofplace_scratch_len()
        {
            return Err(invalid(
                "real power transform buffers have the wrong length",
            ));
        }
        // Pack even samples into the real parts and odd samples into the imaginary parts.
        let mut values = segment
            .iter()
            .zip(taper)
            .map(|(value, weight)| value * weight);
        for slot in packed.iter_mut() {
            *slot = Complex::new(values.next().unwrap_or(0.0), values.next().unwrap_or(0.0));
        }
        self.fft
            .process_outofplace_with_scratch(packed, spectrum, scratch);
        // SPDX-SnippetBegin
        // SPDX-SnippetCopyrightText: 2020 Henrik Enquist and RealFFT contributors
        // SPDX-License-Identifier: AGPL-3.0-or-later AND MIT
        let first = spectrum[0];
        each(0, Complex::new(first.re + first.im, 0.0).norm_sqr());
        each(half, Complex::new(first.re - first.im, 0.0).norm_sqr());
        // The half + 1 outputs split at the middle. Bin k of the left part pairs
        // with bin half - k of the right part.
        let left = half.div_ceil(2);
        let pairs = (left - 1).min(half - left).min(self.twiddles.len());
        for (index, twiddle) in self.twiddles[..pairs].iter().enumerate() {
            let (bin, mirror) = (index + 1, half - index - 1);
            let (out, out_rev) = (spectrum[bin], spectrum[mirror]);
            let sum = out + out_rev;
            let diff = out - out_rev;
            let half_sum_re = 0.5 * sum.re;
            let half_diff_im = 0.5 * diff.im;
            let output_twiddled_real = sum.im * twiddle.re + diff.re * twiddle.im;
            let output_twiddled_im = sum.im * twiddle.im - diff.re * twiddle.re;
            each(
                bin,
                Complex::new(
                    half_sum_re + output_twiddled_real,
                    half_diff_im + output_twiddled_im,
                )
                .norm_sqr(),
            );
            each(
                mirror,
                Complex::new(
                    half_sum_re - output_twiddled_real,
                    output_twiddled_im - half_diff_im,
                )
                .norm_sqr(),
            );
        }
        if (half + 1) % 2 == 1 {
            let center = spectrum[left];
            each(left, Complex::new(center.re, -center.im).norm_sqr());
        }
        // SPDX-SnippetEnd
        Ok(())
    }
}

impl std::fmt::Debug for RealPowerPlan {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RealPowerPlan")
            .field("length", &self.length)
            .finish_non_exhaustive()
    }
}

/// The packed input, complex spectrum and scratch one transform needs.
pub struct RealPowerBuffers {
    packed: Vec<Complex>,
    spectrum: Vec<Complex>,
    scratch: Vec<Complex>,
}

impl std::fmt::Debug for RealPowerBuffers {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RealPowerBuffers")
            .field("values", &self.packed.len())
            .finish_non_exhaustive()
    }
}
