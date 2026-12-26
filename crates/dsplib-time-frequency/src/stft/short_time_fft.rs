// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Short-time Fourier transform (STFT) of real-valued signals and its inverse. The window can
//! be complex. Follows SciPy's `ShortTimeFFT`, and most methods keep its names.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};

use crate::{Detrend, DspError, Result};
use dsplib_core::invalid;
use dsplib_filter::detrend::{Fit, remove};

type C = Complex<f64>;

/// Which frequency bins a transform returns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FftMode {
    /// Every bin, zero frequency first.
    Twosided,
    /// Every bin, zero frequency in the middle.
    Centered,
    /// Non-negative frequencies.
    #[default]
    Onesided,
    /// Non-negative frequencies. The bins between zero and the Nyquist frequency are
    /// multiplied by 2, or by `sqrt(2)` after scaling to [`StftScale::Psd`].
    #[serde(rename = "onesided2X")]
    Onesided2X,
}

/// What the scaled transform measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum StftScale {
    /// A complex tone centered on a bin has magnitude `A` for amplitude `A`. For a real-valued
    /// tone with separated positive and negative peaks, each peak reads `A / 2`. With
    /// [`FftMode::Onesided2X`], the single positive peak reads `A`.
    Magnitude,
    /// The squared magnitude is a power spectral density.
    Psd,
}

/// How the signal is extended past its ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum StftPadding {
    /// Zeros.
    #[default]
    Zeros,
    /// The end sample repeated.
    Edge,
    /// Mirrored about the end sample.
    Even,
    /// Mirrored about the end sample and negated about its value.
    Odd,
}

/// Which slices a transform computes and how the signal is extended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct StftRange {
    /// First slice. `None` starts at `p_min`.
    #[serde(default)]
    pub p0: Option<isize>,
    /// One past the last slice. `None` ends at `p_max`.
    #[serde(default)]
    pub p1: Option<isize>,
    /// Moves every slice by this many samples.
    #[serde(default)]
    pub k_offset: isize,
    /// The extension past the signal's ends.
    #[serde(default)]
    pub padding: StftPadding,
}

/// The slices of a short-time transform: `f_pts` rows of `slices` columns.
#[derive(Debug, Clone, PartialEq)]
pub struct StftMatrix {
    /// Frequency count.
    pub f_pts: usize,
    /// Time slice count.
    pub slices: usize,
    /// Row-major values, frequency after frequency.
    pub values: Vec<C>,
}

/// A short-time Fourier transform with a fixed window and hop.
#[derive(Debug, Clone, PartialEq)]
pub struct ShortTimeFft {
    win: Vec<f64>,
    /// The imaginary part of a complex window.
    win_im: Option<Vec<f64>>,
    hop: usize,
    fs: f64,
    fft_mode: FftMode,
    mfft: usize,
    dual_win: Option<Vec<f64>>,
    /// The imaginary part of a given complex dual window.
    dual_im: Option<Vec<f64>>,
    scaling: Option<StftScale>,
    phase_shift: Option<isize>,
}

fn floor_div(a: isize, b: isize) -> isize {
    a.div_euclid(b)
}

impl ShortTimeFft {
    /// Builds a one-sided transform with `mfft` of the window length, the
    /// canonical dual window, no scaling and a phase shift of 0.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the window is empty or not finite,
    /// when `hop` is zero, or when `fs` is not positive and finite.
    pub fn new(win: &[f64], hop: usize, fs: f64) -> Result<Self> {
        if win.is_empty() || !win.iter().all(|value| value.is_finite()) {
            return Err(invalid("the window must be non-empty and finite"));
        }
        if hop == 0 {
            return Err(invalid("the hop must be at least 1"));
        }
        if !(fs.is_finite() && fs > 0.0) {
            return Err(invalid("the sampling rate must be positive and finite"));
        }
        Ok(Self {
            win: win.to_vec(),
            win_im: None,
            hop,
            fs,
            fft_mode: FftMode::Onesided,
            mfft: win.len(),
            dual_win: None,
            dual_im: None,
            scaling: None,
            phase_shift: Some(0),
        })
    }

    /// Builds a transform with a complex window, whose conjugate multiplies each slice.
    /// The mode starts as [`FftMode::Twosided`]. A transform rejects the one-sided modes
    /// for such a window.
    ///
    /// # Errors
    ///
    /// The errors of [`ShortTimeFft::new`].
    pub fn new_complex(win: &[C], hop: usize, fs: f64) -> Result<Self> {
        let real: Vec<f64> = win.iter().map(|value| value.re).collect();
        let mut transform = Self::new(&real, hop, fs)?;
        if !win.iter().all(|value| value.im.is_finite()) {
            return Err(invalid("the window must be non-empty and finite"));
        }
        transform.win_im = Some(win.iter().map(|value| value.im).collect());
        transform.fft_mode = FftMode::Twosided;
        Ok(transform)
    }

    fn check_mode(&self) -> Result<()> {
        if self.onesided() && self.win_im.is_some() {
            return Err(invalid(
                "a complex window needs a two-sided or centered FFT mode",
            ));
        }
        Ok(())
    }

    /// Whether the window sample at `index` is zero.
    fn zero_at(&self, index: usize) -> bool {
        self.win[index] == 0.0 && self.win_im.as_ref().is_none_or(|im| im[index] == 0.0)
    }

    /// Sets `fft_mode`.
    #[must_use]
    pub fn with_fft_mode(mut self, fft_mode: FftMode) -> Self {
        self.fft_mode = fft_mode;
        self
    }

    /// Sets `mfft`, the transform length.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `mfft` is below the window length.
    pub fn with_mfft(mut self, mfft: usize) -> Result<Self> {
        if mfft < self.win.len() {
            return Err(invalid(format!(
                "the transform length must be at least the window length {}",
                self.win.len()
            )));
        }
        self.mfft = mfft;
        Ok(self)
    }

    /// Sets the dual window used by the inverse.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when its length differs from the
    /// window's or a value is not finite.
    pub fn with_dual_win(mut self, dual_win: &[f64]) -> Result<Self> {
        if dual_win.len() != self.win.len() || !dual_win.iter().all(|value| value.is_finite()) {
            return Err(invalid(
                "the dual window must be finite and as long as the window",
            ));
        }
        self.dual_win = Some(dual_win.to_vec());
        self.dual_im = None;
        Ok(self)
    }

    /// Sets a complex dual window used by the inverse.
    ///
    /// # Errors
    ///
    /// The errors of [`ShortTimeFft::with_dual_win`].
    pub fn with_dual_win_complex(self, dual_win: &[C]) -> Result<Self> {
        let real: Vec<f64> = dual_win.iter().map(|value| value.re).collect();
        let mut transform = self.with_dual_win(&real)?;
        if !dual_win.iter().all(|value| value.im.is_finite()) {
            return Err(invalid(
                "the dual window must be finite and as long as the window",
            ));
        }
        transform.dual_im = Some(dual_win.iter().map(|value| value.im).collect());
        Ok(transform)
    }

    /// Sets `phase_shift`. `None` leaves each slice's phase at its first sample.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the absolute shift is at least `mfft`.
    pub fn with_phase_shift(mut self, phase_shift: Option<isize>) -> Result<Self> {
        if let Some(shift) = phase_shift
            && shift.unsigned_abs() >= self.mfft
        {
            return Err(invalid(
                "the phase shift must be above `-mfft` and below `mfft`",
            ));
        }
        self.phase_shift = phase_shift;
        Ok(self)
    }

    /// Scales the window, and the dual window inversely.
    pub fn scale_to(&mut self, scaling: StftScale) {
        if self.scaling == Some(scaling) {
            return;
        }
        let factor = match scaling {
            StftScale::Psd => self.fac_psd(),
            StftScale::Magnitude => self.fac_magnitude(),
        };
        self.win.iter_mut().for_each(|value| *value *= factor);
        if let Some(im) = &mut self.win_im {
            im.iter_mut().for_each(|value| *value *= factor);
        }
        if let Some(dual) = &mut self.dual_win {
            dual.iter_mut().for_each(|value| *value /= factor);
        }
        if let Some(dual) = &mut self.dual_im {
            dual.iter_mut().for_each(|value| *value /= factor);
        }
        self.scaling = Some(scaling);
    }

    /// The factor that scales the transform to a magnitude spectrum.
    #[must_use]
    pub fn fac_magnitude(&self) -> f64 {
        if self.scaling == Some(StftScale::Magnitude) {
            return 1.0;
        }
        let sum = self.win.iter().fold(0.0, |sum, value| sum + value);
        match &self.win_im {
            None => 1.0 / sum.abs(),
            Some(im) => 1.0 / sum.hypot(im.iter().fold(0.0, |sum, value| sum + value)),
        }
    }

    /// The factor that scales the transform to a power spectral density.
    #[must_use]
    pub fn fac_psd(&self) -> f64 {
        if self.scaling == Some(StftScale::Psd) {
            return 1.0;
        }
        let energy = self.squares().iter().fold(0.0, |sum, value| sum + value);
        1.0 / (energy / self.t_step()).sqrt()
    }

    /// The squared magnitude of each window sample.
    fn squares(&self) -> Vec<f64> {
        match &self.win_im {
            None => self.win.iter().map(|value| value * value).collect(),
            Some(im) => self
                .win
                .iter()
                .zip(im)
                .map(|(re, im)| re * re + im * im)
                .collect(),
        }
    }

    /// The window, after any scaling. The real part of a complex window.
    #[must_use]
    pub fn win(&self) -> &[f64] {
        &self.win
    }

    /// The window with both parts, after any scaling.
    #[must_use]
    pub fn win_complex(&self) -> Vec<C> {
        let im = |index: usize| self.win_im.as_ref().map_or(0.0, |im| im[index]);
        self.win
            .iter()
            .enumerate()
            .map(|(index, re)| Complex::new(*re, im(index)))
            .collect()
    }

    /// Returns the dual window of [`ShortTimeFft::dual_win`] with both parts.
    ///
    /// # Errors
    ///
    /// The errors of [`ShortTimeFft::dual_win`].
    pub fn dual_win_complex(&self) -> Result<Vec<C>> {
        if let Some(dual) = &self.dual_win {
            let im = |index: usize| self.dual_im.as_ref().map_or(0.0, |im| im[index]);
            return Ok(dual
                .iter()
                .enumerate()
                .map(|(index, re)| Complex::new(*re, im(index)))
                .collect());
        }
        let dd = self.overlap_sum()?;
        Ok(self
            .win_complex()
            .iter()
            .zip(&dd)
            .map(|(w, d)| Complex::new(w.re / d, w.im / d))
            .collect())
    }

    /// Returns the caller's dual window or, without one, the canonical dual. That is the
    /// window divided by the sum of its squared magnitude over every hop shift. For a
    /// complex dual window, returns the real part.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the hop is above the window length
    /// or the window and hop leave a sample uncovered.
    pub fn dual_win(&self) -> Result<Vec<f64>> {
        if let Some(dual) = &self.dual_win {
            return Ok(dual.clone());
        }
        let dd = self.overlap_sum()?;
        Ok(self.win.iter().zip(&dd).map(|(w, d)| w / d).collect())
    }

    /// The sum of the squared window over every hop shift, checked positive.
    fn overlap_sum(&self) -> Result<Vec<f64>> {
        let (win, hop) = (&self.win, self.hop);
        if hop > win.len() {
            return Err(invalid(format!(
                "a hop of {hop} above the window length {} has no inverse",
                win.len()
            )));
        }
        let w2 = self.squares();
        let mut dd = w2.clone();
        for k in (hop..win.len()).step_by(hop) {
            for index in k..win.len() {
                dd[index] += w2[index - k];
            }
            for index in 0..win.len() - k {
                dd[index] += w2[index + k];
            }
        }
        let largest = dd.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !dd.iter().all(|value| *value >= 1e-15 * largest) {
            return Err(invalid(
                "the window and hop leave samples uncovered, so there is no inverse",
            ));
        }
        Ok(dd)
    }

    /// Whether the inverse exists.
    #[must_use]
    pub fn invertible(&self) -> bool {
        self.dual_win().is_ok()
    }

    /// Samples between slices.
    #[must_use]
    pub fn hop(&self) -> usize {
        self.hop
    }

    /// The transform length.
    #[must_use]
    pub fn mfft(&self) -> usize {
        self.mfft
    }

    /// The sampling interval `T` in seconds.
    #[must_use]
    pub fn t_step(&self) -> f64 {
        1.0 / self.fs
    }

    /// Time between successive slices in seconds.
    #[must_use]
    pub fn delta_t(&self) -> f64 {
        self.hop as f64 * self.t_step()
    }

    /// Spacing between frequency bins in hertz.
    #[must_use]
    pub fn delta_f(&self) -> f64 {
        1.0 / (self.mfft as f64 * self.t_step())
    }

    /// Window length.
    #[must_use]
    pub fn m_num(&self) -> usize {
        self.win.len()
    }

    /// The window's center sample, `m_num / 2` rounded down.
    #[must_use]
    pub fn m_num_mid(&self) -> usize {
        self.win.len() / 2
    }

    fn onesided(&self) -> bool {
        matches!(self.fft_mode, FftMode::Onesided | FftMode::Onesided2X)
    }

    /// Frequency count.
    #[must_use]
    pub fn f_pts(&self) -> usize {
        if self.onesided() {
            self.mfft / 2 + 1
        } else {
            self.mfft
        }
    }

    /// The frequencies of the bins.
    #[must_use]
    pub fn f(&self) -> Vec<f64> {
        let n = self.mfft;
        let scale = 1.0 / (n as f64 * self.t_step());
        let signed = |index: usize| {
            if index < n.div_ceil(2) {
                index as f64
            } else {
                index as f64 - n as f64
            }
        };
        match self.fft_mode {
            FftMode::Onesided | FftMode::Onesided2X => {
                (0..=n / 2).map(|index| index as f64 * scale).collect()
            }
            FftMode::Twosided => (0..n).map(|index| signed(index) * scale).collect(),
            FftMode::Centered => (0..n)
                .map(|index| signed((index + n.div_ceil(2)) % n) * scale)
                .collect(),
        }
    }

    fn pre_padding(&self) -> (isize, isize) {
        let (m, hop) = (self.m_num() as isize, self.hop as isize);
        let mut n = -(self.m_num_mid() as isize);
        let mut p = 0;
        loop {
            let next = n - hop;
            if next + m <= 0 || ((m + next) as usize..m as usize).all(|i| self.zero_at(i)) {
                return (n, -p);
            }
            n = next;
            p += 1;
        }
    }

    /// The smallest sample index a slice touches.
    #[must_use]
    pub fn k_min(&self) -> isize {
        self.pre_padding().0
    }

    /// The smallest slice index.
    #[must_use]
    pub fn p_min(&self) -> isize {
        self.pre_padding().1
    }

    fn check_length(&self, n: usize) -> Result<()> {
        let least = self.m_num() - self.m_num_mid();
        if n < least {
            return Err(invalid(format!(
                "the signal needs at least {least} samples"
            )));
        }
        Ok(())
    }

    fn post_padding(&self, n: usize) -> Result<(isize, isize)> {
        self.check_length(n)?;
        let (m, hop, n) = (self.m_num() as isize, self.hop as isize, n as isize);
        let mut q = n / hop;
        let mut k = q * hop - self.m_num_mid() as isize;
        loop {
            let next = k + hop;
            if next >= n || (0..((n - next) as usize).min(m as usize)).all(|i| self.zero_at(i)) {
                return Ok((k + m, q + 1));
            }
            k = next;
            q += 1;
        }
    }

    /// One past the largest sample index a slice touches for `n` samples.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `n` is below half the window, rounded up.
    pub fn k_max(&self, n: usize) -> Result<isize> {
        Ok(self.post_padding(n)?.0)
    }

    /// One past the largest slice index for `n` samples.
    ///
    /// # Errors
    ///
    /// The errors of [`ShortTimeFft::k_max`].
    pub fn p_max(&self, n: usize) -> Result<isize> {
        Ok(self.post_padding(n)?.1)
    }

    /// Slice count for `n` samples.
    ///
    /// # Errors
    ///
    /// The errors of [`ShortTimeFft::k_max`].
    pub fn p_num(&self, n: usize) -> Result<usize> {
        Ok((self.p_max(n)? - self.p_min()) as usize)
    }

    /// The first sample and slice not touching the signal's start.
    #[must_use]
    pub fn lower_border_end(&self) -> (isize, isize) {
        let (m, hop) = (self.m_num() as isize, self.hop as isize);
        let Some(first) = (0..self.m_num()).find(|index| !self.zero_at(*index)) else {
            return (0, self.p_min().max(0));
        };
        let mut k = first as isize - self.m_num_mid() as isize;
        let mut q = 0;
        while k < hop + 1 {
            if k + hop >= 0 {
                return (k + m, q + 1);
            }
            k += hop;
            q += 1;
        }
        (0, self.p_min().max(0))
    }

    /// The first sample and slice touching the end of `n` samples.
    ///
    /// # Errors
    ///
    /// The errors of [`ShortTimeFft::k_max`].
    pub fn upper_border_begin(&self, n: usize) -> Result<(isize, isize)> {
        self.check_length(n)?;
        let (m, hop, n) = (self.m_num() as isize, self.hop as isize, n as isize);
        let mid = self.m_num_mid() as isize;
        let q2 = n / hop + 1;
        let q1 = (floor_div(n - m, hop) - 1).max(-1);
        let mut q = q2;
        while q > q1 {
            let k = q * hop + (m - mid);
            // Only the window samples past the end of the signal matter. Clamp the
            // first of them to the window.
            let from = (m + n - k).clamp(0, m) as usize;
            if k <= n || (from..m as usize).all(|i| self.zero_at(i)) {
                return Ok(((q + 1) * hop - mid, q + 1));
            }
            q -= 1;
        }
        Ok((0, 0))
    }

    /// Returns the multiple of the hop nearest to `k`: at or below it when `left` is
    /// true, and at or above it otherwise.
    #[must_use]
    pub fn nearest_k_p(&self, k: isize, left: bool) -> isize {
        let hop = self.hop as isize;
        let (q, remainder) = (floor_div(k, hop), k.rem_euclid(hop));
        if remainder == 0 {
            k
        } else if left {
            q * hop
        } else {
            (q + 1) * hop
        }
    }

    /// The slice range used for `n` samples: the caller's bounds or the full range.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when the bounds leave `p_min..=p_max` or
    /// are not increasing, and the errors of [`ShortTimeFft::k_max`].
    pub fn p_range(
        &self,
        n: usize,
        p0: Option<isize>,
        p1: Option<isize>,
    ) -> Result<(isize, isize)> {
        let p_max = self.p_max(n)?;
        let (p0, p1) = (p0.unwrap_or(self.p_min()), p1.unwrap_or(p_max));
        if !(self.p_min() <= p0 && p0 < p1 && p1 <= p_max) {
            return Err(invalid(format!(
                "the slice range {p0}..{p1} must be non-empty and inside {}..{p_max} for a \
                 signal of {n} samples",
                self.p_min()
            )));
        }
        Ok((p0, p1))
    }

    /// The time of each slice.
    ///
    /// # Errors
    ///
    /// The errors of [`ShortTimeFft::p_range`].
    pub fn t(
        &self,
        n: usize,
        p0: Option<isize>,
        p1: Option<isize>,
        k_offset: isize,
    ) -> Result<Vec<f64>> {
        let (p0, p1) = self.p_range(n, p0, p1)?;
        Ok((p0..p1)
            .map(|p| p as f64 * self.delta_t() + k_offset as f64 * self.t_step())
            .collect())
    }

    /// One slice's FFT. `second` is the imaginary part of the slice under a complex window.
    fn transform(
        &self,
        slice: &[f64],
        second: Option<&[f64]>,
        fft: &dyn rustfft::Fft<f64>,
        out: &mut [C],
    ) {
        let (m, mfft) = (self.m_num(), self.mfft);
        let mut buffer = vec![Complex::new(0.0, 0.0); mfft];
        let p_s = self.phase_shift.map_or(0, |shift| {
            (shift + self.m_num_mid() as isize).rem_euclid(m as isize) as usize
        });
        match self.phase_shift {
            None => {
                for (slot, value) in buffer.iter_mut().zip(slice) {
                    slot.re = *value;
                }
            }
            Some(_) => {
                for (index, value) in slice.iter().enumerate() {
                    buffer[(index + mfft - p_s) % mfft].re = *value;
                }
            }
        }
        if let Some(second) = second {
            for (index, value) in second.iter().enumerate() {
                buffer[(index + mfft - p_s) % mfft].im = *value;
            }
        }
        fft.process(&mut buffer);
        match self.fft_mode {
            FftMode::Twosided => out.copy_from_slice(&buffer),
            FftMode::Centered => {
                let shift = mfft.div_ceil(2);
                for (index, slot) in out.iter_mut().enumerate() {
                    *slot = buffer[(index + shift) % mfft];
                }
            }
            FftMode::Onesided => out.copy_from_slice(&buffer[..=mfft / 2]),
            FftMode::Onesided2X => {
                out.copy_from_slice(&buffer[..=mfft / 2]);
                let factor = self.doubling();
                let end = if mfft.is_multiple_of(2) {
                    out.len() - 1
                } else {
                    out.len()
                };
                out[1..end.max(1)].iter_mut().for_each(|v| *v *= factor);
            }
        }
    }

    fn doubling(&self) -> f64 {
        if self.scaling == Some(StftScale::Psd) {
            2.0_f64.sqrt()
        } else {
            2.0
        }
    }

    /// Removes the trend of each slice of `x`, then computes the transform.
    ///
    /// [`Detrend::None`] gives the plain transform.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `x` is shorter than half the
    /// window, rounded up, when a complex window meets a one-sided mode, or on
    /// the errors of [`ShortTimeFft::p_range`]. Returns [`DspError::NonFinite`]
    /// when `x` holds a NaN or infinite value.
    pub fn stft_detrend(
        &self,
        x: &[f64],
        detrend: Detrend,
        range: &StftRange,
    ) -> Result<StftMatrix> {
        let StftRange {
            p0,
            p1,
            k_offset,
            padding,
        } = *range;
        if x.iter().any(|value| !value.is_finite()) {
            return Err(DspError::NonFinite("short-time transform input"));
        }
        self.check_mode()?;
        let n = x.len();
        self.check_length(n)?;
        let (p0, p1) = self.p_range(n, p0, p1)?;
        let slices = (p1 - p0) as usize;
        let (m, hop) = (self.m_num(), self.hop);
        let n1 = slices * hop;
        let k0 = p0 * hop as isize - self.m_num_mid() as isize + k_offset;
        let k1 = k0 + (n1 + m) as isize;
        let (i0, i1) = (
            k0.clamp(0, n as isize) as usize,
            k1.clamp(0, n as isize) as usize,
        );
        let padded = pad(
            &x[i0.min(i1)..i1],
            (-k0.min(0)) as usize,
            (k1 - n as isize).max(0) as usize,
            padding,
            (k1 - k0) as usize,
        );
        let fft = FftPlanner::<f64>::new().plan_fft_forward(self.mfft);
        let f_pts = self.f_pts();
        let mut values = vec![Complex::new(0.0, 0.0); f_pts * slices];
        let mut column = vec![Complex::new(0.0, 0.0); f_pts];
        let mut segment = vec![0.0; m];
        let mut second = vec![0.0; if self.win_im.is_some() { m } else { 0 }];
        for p in 0..slices {
            segment.copy_from_slice(&padded[p * hop..p * hop + m]);
            if detrend != Detrend::None {
                let mut fit = Fit::new(detrend, 1, m)?;
                fit.observe(&segment, 0);
                let trends = fit.finish(m)?;
                remove(&mut segment, 1, &trends, 0);
            }
            if let Some(im) = &self.win_im {
                // The conjugate of the window multiplies each slice.
                for ((slot, value), weight) in second.iter_mut().zip(&segment).zip(im) {
                    *slot = -(value * weight);
                }
            }
            for (value, weight) in segment.iter_mut().zip(&self.win) {
                *value *= weight;
            }
            let second = self.win_im.is_some().then_some(second.as_slice());
            self.transform(&segment, second, fft.as_ref(), &mut column);
            for (row, value) in column.iter().enumerate() {
                values[row * slices + p] = *value;
            }
        }
        Ok(StftMatrix {
            f_pts,
            slices,
            values,
        })
    }

    /// Computes the transform of `x` with the default slice range, no offset and zero padding.
    ///
    /// # Errors
    ///
    /// The errors of [`ShortTimeFft::stft_detrend`].
    pub fn stft(&self, x: &[f64]) -> Result<StftMatrix> {
        self.stft_detrend(x, Detrend::None, &StftRange::default())
    }

    /// Computes `|S_x|^2`, or `S_x conj(S_y)` with a second signal.
    ///
    /// # Errors
    ///
    /// The errors of [`ShortTimeFft::stft_detrend`], and
    /// [`DspError::Invalid`] when the signals differ in length.
    pub fn spectrogram(
        &self,
        x: &[f64],
        y: Option<&[f64]>,
        detrend: Detrend,
        range: &StftRange,
    ) -> Result<StftMatrix> {
        let mut sx = self.stft_detrend(x, detrend, range)?;
        match y {
            None => {
                for value in &mut sx.values {
                    *value = Complex::new(value.re * value.re + value.im * value.im, 0.0);
                }
            }
            Some(y) => {
                if y.len() != x.len() {
                    return Err(invalid("`x` and `y` must have the same length"));
                }
                let sy = self.stft_detrend(y, detrend, range)?;
                for (a, b) in sx.values.iter_mut().zip(&sy.values) {
                    *a *= b.conj();
                }
            }
        }
        Ok(sx)
    }

    /// Rebuilds the samples `k0..k1` from `s` with the dual window.
    ///
    /// `k1` of `None` runs to the last sample the slices cover. One-sided
    /// modes return values with a zero imaginary part.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `s` has the wrong frequency count or
    /// too few slices, when `k0..k1` is outside the covered samples or too
    /// short, when a complex window meets a one-sided mode, or on the errors of
    /// [`ShortTimeFft::dual_win`].
    pub fn istft(&self, s: &StftMatrix, k0: isize, k1: Option<isize>) -> Result<Vec<C>> {
        if s.f_pts != self.f_pts() || s.values.len() != s.f_pts * s.slices {
            return Err(invalid(format!(
                "the transform must have {} frequencies",
                self.f_pts()
            )));
        }
        let (m, mid, hop) = (
            self.m_num() as isize,
            self.m_num_mid() as isize,
            self.hop as isize,
        );
        let n_min = (m - mid) as usize;
        if s.slices < self.p_num(n_min)? {
            return Err(invalid(format!(
                "the transform needs at least {} slices",
                self.p_num(n_min)?
            )));
        }
        let p_min = self.p_min();
        let q_max = s.slices as isize + p_min;
        let k_max = (q_max - 1) * hop + m - mid;
        let k1 = k1.unwrap_or(k_max);
        if !(self.k_min() <= k0 && k0 < k1 && k1 <= k_max) {
            return Err(invalid(format!(
                "the sample range {k0}..{k1} must be non-empty and inside {}..{k_max}",
                self.k_min()
            )));
        }
        if ((k1 - k0) as usize) < n_min {
            return Err(invalid(format!(
                "a range of {} samples is below the least length of {n_min}",
                k1 - k0
            )));
        }
        let q0 = if k0 >= 0 {
            k0 / hop + p_min
        } else {
            floor_div(k0, hop)
        };
        let q1 = self.p_max(k1 as usize)?.min(q_max);
        let n_pts = self.nearest_k_p(k1, false) - self.nearest_k_p(k0, true) + m - mid;
        self.check_mode()?;
        let dual = self.dual_win()?;
        let dual_second = if self.win_im.is_some() || self.dual_im.is_some() {
            Some(self.dual_win_complex()?)
        } else {
            None
        };
        let mfft = self.mfft;
        let inverse = FftPlanner::<f64>::new().plan_fft_inverse(mfft);
        let mut x = vec![Complex::new(0.0, 0.0); n_pts.max(0) as usize];
        let mut buffer = vec![Complex::new(0.0, 0.0); mfft];
        for q in q0..q1 {
            let column = (q - p_min) as usize;
            let at = |row: usize| s.values[row * s.slices + column];
            match self.fft_mode {
                FftMode::Twosided => (0..mfft).for_each(|row| buffer[row] = at(row)),
                FftMode::Centered => {
                    let shift = mfft.div_ceil(2);
                    (0..mfft).for_each(|row| buffer[(row + shift) % mfft] = at(row));
                }
                FftMode::Onesided | FftMode::Onesided2X => {
                    let factor = if self.fft_mode == FftMode::Onesided2X {
                        self.doubling()
                    } else {
                        1.0
                    };
                    let last = mfft / 2;
                    for row in 0..=last {
                        let edge = row == 0 || (mfft.is_multiple_of(2) && row == last);
                        let value = if edge {
                            Complex::new(at(row).re, 0.0)
                        } else {
                            at(row) / factor
                        };
                        buffer[row] = value;
                        if row != 0 && !edge {
                            buffer[mfft - row] = value.conj();
                        }
                    }
                }
            }
            inverse.process(&mut buffer);
            let p_s = self
                .phase_shift
                .map(|shift| (shift + mid).rem_euclid(m) as usize);
            let mut i0 = q * hop - mid;
            let i1 = (i0 + m).min(n_pts + k0);
            let mut j0 = 0;
            let j1 = i1 - i0;
            if i0 < k0 {
                j0 += k0 - i0;
                i0 = k0;
            }
            for (offset, j) in (j0..j1).enumerate() {
                let source = match p_s {
                    None => j as usize,
                    Some(p_s) => (j as usize + mfft - p_s) % mfft,
                };
                let mut value = match &dual_second {
                    None => buffer[source] / mfft as f64 * dual[j as usize],
                    Some(complex) => buffer[source] / mfft as f64 * complex[j as usize],
                };
                if self.onesided() {
                    value.im = 0.0;
                }
                x[(i0 - k0) as usize + offset] += value;
            }
        }
        x.truncate((k1 - k0) as usize);
        Ok(x)
    }
}

/// Extends `inner` by `left` and `right` samples, to a length of `total`.
fn pad(inner: &[f64], left: usize, right: usize, padding: StftPadding, total: usize) -> Vec<f64> {
    let (mut left, mut right) = (left, right);
    // A slice range that misses the signal leaves nothing to extend.
    if inner.is_empty() {
        return vec![0.0; total];
    }
    let mut current = inner.to_vec();
    match padding {
        StftPadding::Zeros | StftPadding::Edge => {
            let (first, last) = if padding == StftPadding::Zeros {
                (0.0, 0.0)
            } else {
                (current[0], current[current.len() - 1])
            };
            let mut out = vec![first; left];
            out.extend_from_slice(&current);
            out.extend(std::iter::repeat_n(last, right));
            current = out;
        }
        StftPadding::Even | StftPadding::Odd => {
            let odd = padding == StftPadding::Odd;
            while left > 0 || right > 0 {
                let length = current.len();
                if length == 1 {
                    let mut out = vec![current[0]; left];
                    out.push(current[0]);
                    out.extend(std::iter::repeat_n(current[0], right));
                    current = out;
                    break;
                }
                let (l, r) = (left.min(length - 1), right.min(length - 1));
                let (first, last) = (current[0], current[length - 1]);
                let mut out: Vec<f64> = current[1..=l]
                    .iter()
                    .rev()
                    .map(|value| if odd { 2.0 * first - value } else { *value })
                    .collect();
                out.extend_from_slice(&current);
                out.extend(
                    current[length - 1 - r..length - 1]
                        .iter()
                        .rev()
                        .map(|value| if odd { 2.0 * last - value } else { *value }),
                );
                current = out;
                left -= l;
                right -= r;
            }
        }
    }
    current.resize(total, 0.0);
    current
}
