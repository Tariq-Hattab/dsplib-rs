// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Polyphase resampling with reflected edges, and its vector kernels. The
//! anti-alias filter has a finite impulse response (FIR).

use crate::Result;
use dsplib_core::invalid;
use dsplib_filter::primitives::apply::RowKernel;
use dsplib_filter::{DEFAULT_FIR_TAP_LIMIT, FirBand, FirDesign};
use dsplib_tapers::Window;

/// The anti-alias filter split into its `up` phases.
///
/// Each phase is reversed and zero-filled to one width, so every output sample
/// is one dot product over consecutive input samples.
pub(crate) struct PolyphasePlan {
    up: usize,
    down: usize,
    width: usize,
    phases: Vec<f64>,
    pre_remove: usize,
    frames: usize,
    output_frames: usize,
}

/// Taps on each side of the filter's center, per unit of the larger factor.
pub(super) const HALF_LENGTH: usize = 10;

/// The anti-alias filter for the factors `up` and `down`, with `half_length`
/// taps on each side per unit of the larger factor, and at most `max_taps`
/// taps.
pub(super) fn resample_poly_taps(
    up: usize,
    down: usize,
    window: Window,
    half_length: usize,
    max_taps: usize,
) -> Result<Vec<f64>> {
    let max_rate = up.max(down);
    let taps = max_rate
        .checked_mul(half_length)
        .filter(|half_len| *half_len > 0)
        .and_then(|half_len| half_len.checked_mul(2))
        .and_then(|width| width.checked_add(1))
        .filter(|count| *count <= isize::MAX as usize / size_of::<f64>())
        .ok_or_else(|| invalid("the polyphase filter length is zero or overflows"))?;
    FirDesign {
        taps,
        band: FirBand::Lowpass {
            cutoff_hz: 1.0 / max_rate as f64,
        },
        window,
        sample_rate_hz: 2.0,
        max_taps,
    }
    .coefficients()
}

/// The zero-phase filter and kept-sample factor that equal the polyphase method
/// with [`FirPadding::MirrorUnlimited`](dsplib_filter::FirPadding::MirrorUnlimited).
///
/// `None` when the rates are equal or the output rate does not divide the input rate.
///
/// # Errors
///
/// Returns the errors of [`rate_factors`](crate::resample::rate_factors) and of the filter design.
pub fn polyphase_as_filter(
    input_rate_hz: f64,
    output_rate_hz: f64,
    window: Window,
) -> Result<Option<(Vec<f64>, usize)>> {
    polyphase_as_filter_with(
        input_rate_hz,
        output_rate_hz,
        window,
        HALF_LENGTH,
        DEFAULT_FIR_TAP_LIMIT,
    )
}

/// [`polyphase_as_filter`] with `half_length` taps on each side of the
/// center per unit of the down factor, and at most `max_taps` taps.
/// [`polyphase_as_filter`] uses ten and [`DEFAULT_FIR_TAP_LIMIT`].
///
/// # Errors
///
/// Returns the errors of [`polyphase_as_filter`], and
/// [`DspError::Invalid`](crate::DspError::Invalid) when `half_length` is zero
/// or the filter needs more than `max_taps` taps.
pub fn polyphase_as_filter_with(
    input_rate_hz: f64,
    output_rate_hz: f64,
    window: Window,
    half_length: usize,
    max_taps: usize,
) -> Result<Option<(Vec<f64>, usize)>> {
    let (up, down) = crate::resample::rate_factors(input_rate_hz, output_rate_hz)?;
    if up != 1 || down == 1 {
        return Ok(None);
    }
    Ok(Some((
        resample_poly_taps(up, down, window, half_length, max_taps)?,
        down,
    )))
}

impl PolyphasePlan {
    pub(crate) fn new(
        frames: usize,
        up: usize,
        down: usize,
        output_frames: usize,
        window: Window,
        max_taps: usize,
    ) -> Result<Self> {
        // Reflection uses signed sample indices up to twice the channel length.
        if frames > isize::MAX as usize / 2 {
            return Err(invalid("the reflected channel length overflows"));
        }
        let taps = resample_poly_taps(up, down, window, HALF_LENGTH, max_taps)?;
        let half_len = taps.len() / 2;
        // Zeros added before the taps align the output samples with the input.
        let pre_pad = down - half_len % down;
        let pre_remove = (half_len + pre_pad) / down;
        let width = (pre_pad + taps.len()).div_ceil(up);
        let mut phases = vec![0.0; up * width];
        for (index, tap) in taps.iter().enumerate() {
            let position = pre_pad + index;
            phases[(position % up) * width + width - 1 - position / up] = tap * up as f64;
        }
        pre_remove
            .checked_add(output_frames)
            .and_then(|count| count.checked_mul(down))
            .ok_or_else(|| invalid("the upsampled length overflows usize"))?;
        Ok(Self {
            up,
            down,
            width,
            phases,
            pre_remove,
            frames,
            output_frames,
        })
    }

    /// Returns the first input index and the filter phase for output sample `index`. The input
    /// index can lie beyond either end of the signal.
    fn first_input(&self, index: usize) -> (isize, usize) {
        let upsampled = (self.pre_remove + index) * self.down;
        let last = upsampled / self.up;
        (last as isize + 1 - self.width as isize, upsampled % self.up)
    }

    /// Reflects an index across the endpoints. The pattern repeats every `2 * (frames - 1)`
    /// samples.
    fn reflected(&self, index: isize) -> usize {
        let period = 2 * (self.frames - 1);
        let wrapped = index.rem_euclid(period as isize) as usize;
        if wrapped >= self.frames {
            period - wrapped
        } else {
            wrapped
        }
    }

    /// Reads `lo..hi` from `row`, which starts at sample `first`. Copy the interior as one slice
    /// and reflect each sample outside the signal.
    fn extended(&self, row: &[f64], first: usize, lo: isize, hi: isize) -> Vec<f64> {
        let frames = self.frames as isize;
        if lo <= -frames || hi > 2 * frames - 1 {
            // More than one mirror at an end: only for very short inputs.
            return (lo..hi)
                .map(|index| row[self.reflected(index) - first])
                .collect();
        }
        let mut values = Vec::with_capacity((hi - lo) as usize);
        values.extend((lo..hi.min(0)).map(|index| row[(-index) as usize - first]));
        let (inside_lo, inside_hi) = (lo.max(0), hi.min(frames));
        if inside_lo < inside_hi {
            values.extend_from_slice(&row[inside_lo as usize - first..inside_hi as usize - first]);
        }
        values.extend(
            (lo.max(frames)..hi).map(|index| row[(2 * (frames - 1) - index) as usize - first]),
        );
        values
    }

    /// The input samples that indices `lo..hi` read, as a range.
    fn source_range(&self, lo: isize, hi: isize) -> (usize, usize) {
        if lo >= 0 && hi <= self.frames as isize {
            return (lo as usize, hi as usize);
        }
        // The mirror turns at whole multiples of `frames - 1`.
        let fold = (self.frames - 1) as isize;
        let turns = (lo.div_euclid(fold) + 1..)
            .map(|turn| turn * fold)
            .take_while(|&index| index < hi - 1);
        let (mut least, mut most) = (usize::MAX, 0);
        for index in [lo, hi - 1].into_iter().chain(turns) {
            let sample = self.reflected(index);
            least = least.min(sample);
            most = most.max(sample);
        }
        (least, most + 1)
    }
}

impl RowKernel for PolyphasePlan {
    fn input_frames(&self) -> usize {
        self.frames
    }

    fn output_frames(&self) -> usize {
        self.output_frames
    }

    fn input_span(&self, start: usize, end: usize) -> (isize, isize) {
        let hi = self.first_input(end - 1).0 + self.width as isize;
        (self.first_input(start).0, hi)
    }

    fn source_range(&self, lo: isize, hi: isize) -> (usize, usize) {
        PolyphasePlan::source_range(self, lo, hi)
    }

    fn extended(&self, row: &[f64], first: usize, lo: isize, hi: isize) -> Vec<f64> {
        PolyphasePlan::extended(self, row, first, lo, hi)
    }

    fn compute(&self, input: &[f64], start: usize, out: &mut [f64]) -> Result<()> {
        resample_row(self, input, start, out);
        Ok(())
    }
}

/// Computes output samples `start..start + out.len()`. The first value of `extended` is the first
/// input sample needed for output `start`.
fn resample_row(plan: &PolyphasePlan, extended: &[f64], start: usize, out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx") {
        // SAFETY: the call is guarded by the runtime detection above, which is
        // the only condition the attribute requires.
        unsafe { resample_row_avx(plan, extended, start, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        resample_row_with(plan, extended, start, out, |operands| {
            // SAFETY: the check above found NEON.
            unsafe { dot4_neon(operands) }
        });
        return;
    }
    resample_row_with(plan, extended, start, out, dot4);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn resample_row_avx(plan: &PolyphasePlan, extended: &[f64], start: usize, out: &mut [f64]) {
    // Integer decimation uses one phase for all four outputs. Dispatch once
    // per row so each group can load the weights just once per chunk.
    if plan.up == 1 {
        resample_row_with(plan, extended, start, out, |operands| {
            dot4_avx::<true>(operands)
        });
    } else {
        resample_row_with(plan, extended, start, out, |operands| {
            dot4_avx::<false>(operands)
        });
    }
}

#[inline(always)]
fn resample_row_with(
    plan: &PolyphasePlan,
    extended: &[f64],
    start: usize,
    out: &mut [f64],
    vector_dot4: impl Fn([(&[f64], &[f64]); 4]) -> [f64; 4],
) {
    // Step the input position and phase by `down / up` per output, without dividing.
    let (step, carry) = (plan.down / plan.up, plan.down % plan.up);
    let (mut at, mut phase) = (0, plan.first_input(start).1);
    let mut next = || {
        let here = (at, phase);
        at += step;
        phase += carry;
        if phase >= plan.up {
            phase -= plan.up;
            at += 1;
        }
        here
    };
    let width = plan.width;
    let operands = |(at, phase): (usize, usize)| {
        (
            &plan.phases[phase * width..][..width],
            &extended[at..at + width],
        )
    };
    // Four outputs at a time keep four independent chains of additions in flight.
    let (groups, rest) = out.as_chunks_mut::<4>();
    for group in groups {
        *group = vector_dot4([next(), next(), next(), next()].map(operands));
    }
    for value in rest {
        *value = dot4([operands(next()); 4])[0];
    }
}

/// The eight running sums of a dot product, then the products past the last
/// whole group of eight, added in one fixed order.
fn finish(sums: &[f64; 8], weights: &[f64], samples: &[f64], full: usize) -> f64 {
    let tail: f64 = weights[full..]
        .iter()
        .zip(&samples[full..weights.len()])
        .map(|(weight, sample)| weight * sample)
        .sum();
    ((sums[0] + sums[4]) + (sums[1] + sums[5])) + ((sums[2] + sums[6]) + (sums[3] + sums[7])) + tail
}

/// Four dot products. Each keeps eight running sums, lane `l` adding the
/// products at positions `l, l + 8, ...`, so the vector versions below
/// compute the same bits.
fn dot4(operands: [(&[f64], &[f64]); 4]) -> [f64; 4] {
    let full = operands[0].0.len() / 8 * 8;
    operands.map(|(weights, samples)| {
        let mut sums = [0.0; 8];
        for (weight, sample) in weights[..full]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(samples[..full].as_chunks::<8>().0)
        {
            for ((sum, weight), sample) in sums.iter_mut().zip(weight).zip(sample) {
                *sum += weight * sample;
            }
        }
        finish(&sums, weights, samples, full)
    })
}

/// [`dot4`] with 256-bit AVX registers: lanes 0 to 3 and 4 to 7 of each sum
/// in two registers. Separate multiply and add, as `dot4` rounds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
fn dot4_avx<const SINGLE_PHASE: bool>(operands: [(&[f64], &[f64]); 4]) -> [f64; 4] {
    use std::arch::x86_64::{
        __m256d, _mm256_add_pd, _mm256_hadd_pd, _mm256_loadu_pd, _mm256_mul_pd,
        _mm256_permute2f128_pd, _mm256_set1_pd, _mm256_setr_pd, _mm256_setzero_pd,
        _mm256_storeu_pd,
    };
    let width = operands[0].0.len();
    let full = width / 8 * 8;
    for (weights, samples) in operands {
        assert!(weights.len() == width && samples.len() >= width);
    }
    let mut low: [__m256d; 4] = [_mm256_setzero_pd(); 4];
    let mut high: [__m256d; 4] = [_mm256_setzero_pd(); 4];
    for chunk in (0..full).step_by(8) {
        for ((low, high), (weights, samples)) in low.iter_mut().zip(&mut high).zip(operands) {
            let weights = if SINGLE_PHASE { operands[0].0 } else { weights };
            // SAFETY: `chunk + 8 <= full <= width`, and the assertion above
            // holds every slice to at least `width` values.
            unsafe {
                let weights = weights.as_ptr().add(chunk);
                let samples = samples.as_ptr().add(chunk);
                *low = _mm256_add_pd(
                    *low,
                    _mm256_mul_pd(_mm256_loadu_pd(weights), _mm256_loadu_pd(samples)),
                );
                *high = _mm256_add_pd(
                    *high,
                    _mm256_mul_pd(
                        _mm256_loadu_pd(weights.add(4)),
                        _mm256_loadu_pd(samples.add(4)),
                    ),
                );
            }
        }
    }
    let mut results = [0.0; 4];
    if !SINGLE_PHASE {
        // Match finish: add lanes four apart, then adjacent pairs. The low
        // half of each register holds the first pair for two outputs.
        for (lo, hi) in low.iter_mut().zip(high) {
            *lo = _mm256_add_pd(*lo, hi);
        }
        let ab = _mm256_hadd_pd(low[0], low[1]);
        let cd = _mm256_hadd_pd(low[2], low[3]);
        let sums = _mm256_add_pd(
            _mm256_permute2f128_pd::<0x20>(ab, cd),
            _mm256_permute2f128_pd::<0x31>(ab, cd),
        );
        // One lane per output. Start with the same signed zero as Iterator::sum.
        let mut tail = _mm256_set1_pd(std::iter::empty::<f64>().sum());
        for i in full..width {
            let [a, b, c, d] = operands;
            let weights = _mm256_setr_pd(a.0[i], b.0[i], c.0[i], d.0[i]);
            let samples = _mm256_setr_pd(a.1[i], b.1[i], c.1[i], d.1[i]);
            tail = _mm256_add_pd(tail, _mm256_mul_pd(weights, samples));
        }
        // SAFETY: results holds all four lanes.
        unsafe { _mm256_storeu_pd(results.as_mut_ptr(), _mm256_add_pd(sums, tail)) };
        return results;
    }
    for (((result, low), high), (weights, samples)) in
        results.iter_mut().zip(low).zip(high).zip(operands)
    {
        let mut sums = [0.0; 8];
        let (first, second) = sums.split_at_mut(4);
        // SAFETY: each half holds exactly four values.
        unsafe {
            _mm256_storeu_pd(first.as_mut_ptr(), low);
            _mm256_storeu_pd(second.as_mut_ptr(), high);
        }
        *result = finish(&sums, weights, samples, full);
    }
    results
}

/// [`dot4`] with 128-bit NEON registers: lanes 0 and 1, 2 and 3, 4 and 5, 6
/// and 7 of each sum in four registers. Separate multiply and add, as `dot4`
/// rounds.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn dot4_neon(operands: [(&[f64], &[f64]); 4]) -> [f64; 4] {
    use std::arch::aarch64::{
        float64x2_t, vaddq_f64, vdupq_n_f64, vld1q_f64, vmulq_f64, vst1q_f64,
    };
    let width = operands[0].0.len();
    let full = width / 8 * 8;
    for (weights, samples) in operands {
        assert!(weights.len() == width && samples.len() >= width);
    }
    let mut sums: [[float64x2_t; 4]; 4] = [[vdupq_n_f64(0.0); 4]; 4];
    for chunk in (0..full).step_by(8) {
        for (sums, (weights, samples)) in sums.iter_mut().zip(operands) {
            for (pair, sum) in sums.iter_mut().enumerate() {
                // SAFETY: `chunk + 8 <= full <= width`, and the assertion above
                // holds every slice to at least `width` values.
                unsafe {
                    let at = chunk + 2 * pair;
                    *sum = vaddq_f64(
                        *sum,
                        vmulq_f64(
                            vld1q_f64(weights.as_ptr().add(at)),
                            vld1q_f64(samples.as_ptr().add(at)),
                        ),
                    );
                }
            }
        }
    }
    let mut results = [0.0; 4];
    for ((result, pairs), (weights, samples)) in results.iter_mut().zip(sums).zip(operands) {
        let mut lanes = [0.0; 8];
        for (pair, sum) in pairs.into_iter().enumerate() {
            // SAFETY: `lanes` holds two values at `2 * pair` for every pair.
            unsafe { vst1q_f64(lanes.as_mut_ptr().add(2 * pair), sum) };
        }
        *result = finish(&lanes, weights, samples, full);
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vector kernel of this machine gives the scalar kernel's bits.
    #[test]
    fn the_vector_kernel_equals_the_scalar_one() {
        let values: Vec<f64> = (0..30_000_u32)
            .map(|index| ((index * 7919 % 1009) as f64 - 504.0) * 1e-3_f64.powi((index % 7) as i32))
            .collect();
        for width in [7, 8, 40, 41, 42, 43, 44, 45, 46, 47, 83, 87, 161, 10_241] {
            let operands: [(&[f64], &[f64]); 4] =
                std::array::from_fn(|k| (&values[k..k + width], &values[15_000 + k * 3..]));
            let scalar = dot4(operands);
            #[cfg(target_arch = "x86_64")]
            let vector = if is_x86_feature_detected!("avx") {
                // SAFETY: AVX was detected above.
                unsafe { dot4_avx::<false>(operands) }
            } else {
                scalar
            };
            #[cfg(target_arch = "aarch64")]
            let vector = if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: the check above found NEON.
                unsafe { dot4_neon(operands) }
            } else {
                scalar
            };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let vector = scalar;
            assert_eq!(
                vector.map(f64::to_bits),
                scalar.map(f64::to_bits),
                "{width}"
            );
        }
    }

    #[test]
    fn integer_decimation_matches_scalar_windows_bit_for_bit() {
        let input: Vec<_> = (0..1024)
            .map(|i| ((i * 7919 % 1009) as f64 - 504.0) * 1e-3_f64.powi(i % 7))
            .collect();
        for down in [2, 3, 7, 8, 16] {
            let count = input.len() / down;
            let plan = PolyphasePlan::new(
                input.len(),
                1,
                down,
                count,
                Window::Kaiser { beta: 5.0 },
                DEFAULT_FIR_TAP_LIMIT,
            )
            .unwrap();
            for (start, end) in [(0, 8), (13, 22), (19, 29), (count - 11, count)] {
                let (lo, hi) = plan.input_span(start, end);
                let extended = plan.extended(&input, 0, lo, hi);
                let mut scalar = vec![0.0; end - start];
                let mut actual = vec![0.0; end - start];
                resample_row_with(&plan, &extended, start, &mut scalar, dot4);
                resample_row(&plan, &extended, start, &mut actual);
                for (a, b) in actual.into_iter().zip(scalar) {
                    assert_eq!(a.to_bits(), b.to_bits(), "down={down}, start={start}");
                }
            }
        }
    }
}
