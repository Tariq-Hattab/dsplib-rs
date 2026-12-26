// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Convolution by direct summation or overlap-add with the fast Fourier transform (FFT).
//!
//! Both methods return all `signal + taps - 1` samples. The caller trims the output
//! and can compensate for [`crate::FirDesign::group_delay_samples`].

use std::cell::RefCell;
use std::sync::Arc;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use super::iir::kernel::all_finite;
use crate::{DspError, Result};
use dsplib_core::execution::workers::job_bytes;
use dsplib_core::invalid;

/// Estimates whether direct convolution is faster using `taps < 15 + 29000 / samples`.
///
/// The constants come from an earlier run of the `convolve` benchmark in
/// `crates/dsplib/benches/kernels.rs`, for 64 to 200,000 samples and 4 to 128 taps.
fn direct_is_faster(samples: usize, taps: usize) -> bool {
    taps < 15 + 29_000 / samples
}

fn validated(signal: &[f64], taps: &[f64]) -> Result<()> {
    if taps.is_empty() {
        return Err(invalid("a filter needs at least one tap"));
    }
    if signal.is_empty() {
        return Err(invalid("nothing to filter"));
    }
    if !taps.iter().all(|value| value.is_finite()) {
        return Err(invalid("a filter tap is not finite"));
    }
    if !all_finite(signal) {
        return Err(DspError::NonFinite("convolution input"));
    }
    signal
        .len()
        .checked_add(taps.len())
        .ok_or_else(|| invalid("the convolved length overflows"))?;
    Ok(())
}

/// Computes the full linear convolution directly, without a transform.
///
/// # Examples
///
/// A two-sample average has one extra output after the input ends.
/// [`convolve_into`] can instead write just the samples aligned with the input.
///
/// ```
/// use dsplib_filter::{convolve_direct, convolve_into};
///
/// let signal = [2.0, 4.0, 8.0];
/// let taps = [0.5, 0.5];
/// let full = convolve_direct(&signal, &taps)?;
/// assert_eq!(full, [1.0, 3.0, 6.0, 4.0]);
/// let mut part = [0.0; 2];
/// convolve_into(&signal, &taps, 1, &mut part);
/// assert_eq!(part, [3.0, 6.0]);
/// # Ok::<(), dsplib_filter::DspError>(())
/// ```
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `signal` or `taps` is empty, when a
/// tap is NaN or infinite, or when the output length overflows `usize`. Returns
/// [`DspError::NonFinite`] when a sample is NaN or infinite.
pub fn convolve_direct(signal: &[f64], taps: &[f64]) -> Result<Vec<f64>> {
    validated(signal, taps)?;
    let mut out = vec![0.0; signal.len() + taps.len() - 1];
    let reach = taps.len() - 1;
    // Whole blocks keep sums in registers. The two ends and any remainder
    // use the same tap order, with a shorter input slice for each tap.
    let interior = signal.len().saturating_sub(reach);
    let blocked = interior - interior % WIDEST_BLOCK;
    if blocked != 0 && !taps.contains(&0.0) {
        let (head, rest) = out.split_at_mut(reach);
        let (middle, tail) = rest.split_at_mut(blocked);
        full_taps(taps, signal, reach, middle);
        for (offset, &tap) in taps.iter().enumerate() {
            let before = reach - offset;
            add_tap(&mut head[offset..], &signal[..before], tap);
            add_tap(tail, &signal[before + blocked..], tap);
        }
    } else {
        for (offset, &tap) in taps.iter().enumerate() {
            if tap != 0.0 {
                add_tap(&mut out[offset..], signal, tap);
            }
        }
    }
    Ok(out)
}

#[inline]
fn add_tap(out: &mut [f64], signal: &[f64], tap: f64) {
    for (slot, &value) in out.iter_mut().zip(signal) {
        *slot += value * tap;
    }
}

const WIDEST_BLOCK: usize = 64;

/// Writes `out[i] = Σ_k taps[k] x[first + i - k]` for a slice of the full convolution.
///
/// The outputs cover `first..first + out.len()`. Summing from the first tap makes split calls
/// match bit for bit. Taps that reach before `x[0]` are left out.
///
/// # Panics
///
/// Panics when `x` ends before `first + out.len()`.
pub fn convolve_into(x: &[f64], taps: &[f64], first: usize, out: &mut [f64]) {
    assert!(first + out.len() <= x.len(), "an output past the signal");
    let full = taps
        .len()
        .saturating_sub(1)
        .max(first)
        .min(first + out.len());
    // The outputs whose taps reach before `x[0]`.
    for (time, slot) in (first..full).zip(out.iter_mut()) {
        let mut sum = 0.0;
        for (lag, &tap) in taps.iter().enumerate().take(time + 1) {
            sum += tap * x[time - lag];
        }
        *slot = sum;
    }
    full_taps(taps, x, full, &mut out[full - first..]);
}

/// The outputs of [`convolve_into`] from `first` on, whose taps all read `x`,
/// on the widest vectors this machine has. The width changes speed only.
fn full_taps(taps: &[f64], values: &[f64], first: usize, out: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: guarded by the runtime detection the attribute requires.
            return unsafe { full_taps_avx512(taps, values, first, out) };
        }
        if is_x86_feature_detected!("avx") {
            // SAFETY: guarded by the runtime detection the attribute requires.
            return unsafe { full_taps_avx(taps, values, first, out) };
        }
    }
    full_taps_blocked::<16>(taps, values, first, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn full_taps_avx(taps: &[f64], values: &[f64], first: usize, out: &mut [f64]) {
    full_taps_blocked::<32>(taps, values, first, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn full_taps_avx512(taps: &[f64], values: &[f64], first: usize, out: &mut [f64]) {
    full_taps_blocked::<WIDEST_BLOCK>(taps, values, first, out);
}

/// [`full_taps`] `BLOCK` outputs at a time, their sums held in registers across the
/// taps. Every output still adds its terms one after another from the first tap.
#[inline(always)]
fn full_taps_blocked<const BLOCK: usize>(
    taps: &[f64],
    values: &[f64],
    first: usize,
    out: &mut [f64],
) {
    let reach = taps.len().saturating_sub(1);
    let mut time = first;
    let (blocks, tail) = out.as_chunks_mut::<BLOCK>();
    for block in blocks {
        let mut sums = [0.0_f64; BLOCK];
        // `values[time - reach..time + BLOCK]`: the block and the samples its taps read.
        let window = &values[time - reach..time + BLOCK];
        for (lag, &tap) in taps.iter().enumerate() {
            if let Some(part) = window[reach - lag..].first_chunk::<BLOCK>() {
                for (sum, value) in sums.iter_mut().zip(part) {
                    *sum += tap * value;
                }
            }
        }
        *block = sums;
        time += BLOCK;
    }
    for slot in tail {
        let mut sum = 0.0;
        for (lag, &tap) in taps.iter().enumerate() {
            sum += tap * values[time - lag];
        }
        *slot = sum;
        time += 1;
    }
}

/// The FFT length to use for a filter of `taps` taps.
///
/// The smallest power of two at least four times the filter, so the useful part
/// of each block (`size - taps + 1`) is most of the work.
fn transform_length(taps: usize) -> usize {
    let mut size = 1_usize;
    while size < taps * 4 {
        size = size
            .checked_mul(2)
            .expect("four times the length of a slice of `f64` fits in `usize`");
    }
    size
}

struct Plans {
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
}

impl Plans {
    fn new(size: usize) -> Self {
        let mut planner = RealFftPlanner::new();
        Self {
            forward: planner.plan_fft_forward(size),
            inverse: planner.plan_fft_inverse(size),
        }
    }
}

/// Computes the full linear convolution by overlap-add.
///
/// Each block is convolved through the FFT, and its tail of `taps - 1` samples is
/// summed into the next block's region, which makes the result a linear convolution.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when `signal` or `taps` is empty, when a
/// tap is NaN or infinite, or when the output length overflows `usize`. Returns
/// [`DspError::NonFinite`] when a sample is NaN or infinite. Returns
/// [`DspError::Kernel`] when a forward or inverse FFT fails.
pub fn convolve_fft(signal: &[f64], taps: &[f64]) -> Result<Vec<f64>> {
    validated(signal, taps)?;
    let size = transform_length(taps.len());
    // Keep only the last pair of plans. As in an FIR chain, size the cache
    // for a transform whose samples and spectrum fit the worker's job size.
    thread_local! {
        static LAST_PLANS: RefCell<Option<Plans>> = const { RefCell::new(None) };
    }
    if size > job_bytes() / (2 * size_of::<f64>()) {
        return overlap_add(signal, taps, &Plans::new(size));
    }
    LAST_PLANS
        .try_with(|cache| {
            let mut slot = cache.borrow_mut();
            if slot
                .as_ref()
                .is_some_and(|plans| plans.forward.len() != size)
            {
                *slot = None;
            }
            overlap_add(signal, taps, slot.get_or_insert_with(|| Plans::new(size)))
        })
        .unwrap_or_else(|_| overlap_add(signal, taps, &Plans::new(size)))
}

fn overlap_add(signal: &[f64], taps: &[f64], plans: &Plans) -> Result<Vec<f64>> {
    // Dispatch once for the spectrum products and output sums of all blocks.
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx") {
        // SAFETY: the processor supports the instructions in this function.
        return unsafe { overlap_add_avx(signal, taps, plans) };
    }
    overlap_add_blocks(signal, taps, plans)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn overlap_add_avx(signal: &[f64], taps: &[f64], plans: &Plans) -> Result<Vec<f64>> {
    overlap_add_blocks(signal, taps, plans)
}

#[inline(always)]
fn overlap_add_blocks(signal: &[f64], taps: &[f64], plans: &Plans) -> Result<Vec<f64>> {
    // The two shortest transforms in the convolution benchmarks spend much
    // of their time outside the FFT. Give the compiler fixed buffer lengths
    // for their copies and spectrum products.
    match plans.forward.len() {
        16 => overlap_add_inner::<16>(signal, taps, plans),
        32 => overlap_add_inner::<32>(signal, taps, plans),
        _ => overlap_add_inner::<0>(signal, taps, plans),
    }
}

#[inline(always)]
fn overlap_add_inner<const SIZE: usize>(
    signal: &[f64],
    taps: &[f64],
    plans: &Plans,
) -> Result<Vec<f64>> {
    let Plans { forward, inverse } = plans;
    let size = forward.len();
    if SIZE != 0 {
        assert_eq!(size, SIZE);
    }
    let step = size - taps.len() + 1;

    // The filter is transformed once for all blocks.
    let mut block = forward.make_input_vec();
    block[..taps.len()].copy_from_slice(taps);
    let mut kernel = forward.make_output_vec();
    let mut work =
        vec![Default::default(); forward.get_scratch_len().max(inverse.get_scratch_len())];
    forward
        .process_with_scratch(&mut block, &mut kernel, &mut work)
        .map_err(|error| DspError::Kernel(format!("FFT of the filter failed: {error}")))?;

    let mut out = vec![0.0; signal.len() + taps.len() - 1];
    let mut spectrum = forward.make_output_vec();
    if SIZE != 0 {
        assert_eq!(block.len(), size);
        assert_eq!(kernel.len(), size / 2 + 1);
        assert_eq!(spectrum.len(), kernel.len());
    }
    // realfft normalizes neither direction, so the round trip scales by `size`.
    let scale = 1.0 / size as f64;

    let mut start = 0;
    while start < signal.len() {
        let take = step.min(signal.len() - start);
        block[..take].copy_from_slice(&signal[start..start + take]);
        block[take..].fill(0.0);
        forward
            .process_with_scratch(&mut block, &mut spectrum, &mut work)
            .map_err(|error| DspError::Kernel(format!("forward FFT failed: {error}")))?;
        for (slot, right) in spectrum.iter_mut().zip(&kernel) {
            let left = *slot;
            *slot = left * right;
        }
        inverse
            .process_with_scratch(&mut spectrum, &mut block, &mut work)
            .map_err(|error| DspError::Kernel(format!("inverse FFT failed: {error}")))?;
        let span = take + taps.len() - 1;
        for (slot, value) in out[start..start + span].iter_mut().zip(&block[..span]) {
            *slot += value * scale;
        }
        start += take;
    }
    Ok(out)
}

/// Computes the full linear convolution using a length-based estimate of cost.
///
/// The faster method depends on the processor. To choose a method explicitly,
/// use [`convolve_direct`] or [`convolve_fft`]. Their results can differ by rounding.
///
/// # Errors
///
/// Returns the errors of [`convolve_direct`] or [`convolve_fft`], whichever runs.
pub fn convolve(signal: &[f64], taps: &[f64]) -> Result<Vec<f64>> {
    if direct_is_faster(signal.len().max(1), taps.len()) {
        convolve_direct(signal, taps)
    } else {
        convolve_fft(signal, taps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent input, spectrum and output buffers for every block.
    fn fresh_fft(input: &[f64], taps: &[f64]) -> Vec<f64> {
        let size = (4 * taps.len()).next_power_of_two();
        let step = size - taps.len() + 1;
        let mut planner = RealFftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let transform = |values: &[f64]| {
            let mut padded = forward.make_input_vec();
            padded[..values.len()].copy_from_slice(values);
            let mut bins = forward.make_output_vec();
            forward.process(&mut padded, &mut bins).unwrap();
            bins
        };
        let kernel = transform(taps);
        let mut out = vec![0.0; input.len() + taps.len() - 1];
        for (index, block) in input.chunks(step).enumerate() {
            let mut product: Vec<_> = transform(block)
                .iter()
                .zip(&kernel)
                .map(|(left, right)| left * right)
                .collect();
            let mut result = inverse.make_output_vec();
            inverse.process(&mut product, &mut result).unwrap();
            for i in 0..block.len() + taps.len() - 1 {
                out[index * step + i] += result[i] * (1.0 / size as f64);
            }
        }
        out
    }

    #[test]
    fn convolution_keeps_the_bits_of_separate_blocks_and_tap_sums() {
        let input: Vec<_> = (0..2000).map(|i| (f64::from(i) * 0.031).sin()).collect();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for count in [
            1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 48, 64, 128, 129, 4,
        ] {
            let mut taps = input[1..=count].to_vec();
            let step = transform_length(count) - count + 1;
            let plans = Plans::new(transform_length(count));
            for length in [1, count + 62, count + 63, count + 126, step, step + 1, 2000] {
                let signal = &input[..length];
                taps.reverse();
                let mut want = vec![0.0; length + count - 1];
                for (offset, &tap) in taps.iter().enumerate() {
                    if tap != 0.0 {
                        for (index, &value) in signal.iter().enumerate() {
                            want[index + offset] += value * tap;
                        }
                    }
                }
                assert_eq!(bits(&convolve_direct(signal, &taps).unwrap()), bits(&want));
                let reference = bits(&fresh_fft(signal, &taps));
                assert_eq!(bits(&convolve_fft(signal, &taps).unwrap()), reference);
                // Exercise the portable loop even when runtime dispatch selects AVX.
                assert_eq!(
                    bits(&overlap_add_blocks(signal, &taps, &plans).unwrap()),
                    reference
                );
                if length == step {
                    taps[0] = -0.0;
                }
            }
        }
    }

    /// The causal filter summed one tap at a time over every output.
    fn causal_by_tap(taps: &[f64], history: &[f64], values: &[f64]) -> Vec<f64> {
        let (held, length) = (history.len(), values.len());
        let mut out = vec![0.0; length];
        for (lag, &tap) in taps.iter().enumerate() {
            let first = lag.saturating_sub(held);
            let split = lag.min(length);
            if first < split {
                for (slot, value) in out[first..split]
                    .iter_mut()
                    .zip(&history[held + first - lag..held + split - lag])
                {
                    *slot += tap * value;
                }
            }
            if lag < length {
                for (slot, value) in out[lag..].iter_mut().zip(values) {
                    *slot += tap * value;
                }
            }
        }
        out
    }

    #[test]
    fn the_causal_filter_keeps_the_bits_of_one_tap_at_a_time() {
        let values: Vec<f64> = (0..1000)
            .map(|index| (f64::from(index) * 0.37).sin() * 1e3 + f64::from(index % 7))
            .collect();
        for count in [1_usize, 2, 41, 70] {
            let mut taps = vec![1.0 / (count as f64 - 0.4); count];
            taps[count - 1] = 0.6 / (count as f64 - 0.4);
            for held in [0, 3, count - 1, count + 5] {
                for length in [0, 1, 5, 40, 41, 97, 900] {
                    let (history, part) = (&values[..held], &values[held..held + length]);
                    let mut out = vec![f64::NAN; length];
                    convolve_into(&values[..held + length], &taps, held, &mut out);
                    let want = causal_by_tap(&taps, history, part);
                    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(
                        bits(&out),
                        bits(&want),
                        "{count} taps, {held} held, {length}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_transform_length_is_a_power_of_two_at_least_four_times_the_taps() {
        for taps in [1_usize, 2, 3, 64, 65, 1000, 4096, 4097] {
            let size = transform_length(taps);
            assert!(size.is_power_of_two(), "{taps} gave {size}");
            assert!(size >= taps * 4, "{taps} gave {size}");
            assert!(size - taps + 1 > 0);
        }
    }
}
