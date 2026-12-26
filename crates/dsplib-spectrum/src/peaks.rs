// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Local maxima of a sequence, their prominences and their widths.
//! [`peaks_with_prominence`] follows MATLAB's `findpeaks`. The other functions
//! follow SciPy, where [`find_peaks_with`] is `find_peaks`.

use serde::{Deserialize, Serialize};

use crate::Result;
use dsplib_core::invalid;

/// Returns the index and prominence of each local maximum, in index order.
///
/// A flat top reports its first sample, and an end sample is never a peak.
/// Matches MATLAB's `findpeaks`.
#[must_use]
pub fn peaks_with_prominence(values: &[f64]) -> Vec<(usize, f64)> {
    let n = values.len();
    let mut peaks = Vec::new();
    let mut i = 1;
    while i + 1 < n {
        if values[i] > values[i - 1] {
            let mut j = i;
            while j + 1 < n && values[j + 1] == values[i] {
                j += 1;
            }
            if j + 1 < n && values[j + 1] < values[i] {
                peaks.push(i);
            }
            i = j + 1;
        } else {
            i += 1;
        }
    }
    peaks
        .into_iter()
        .map(|p| {
            let height = values[p];
            let mut left_min = height;
            let mut k = p;
            while k > 0 {
                k -= 1;
                if values[k] > height {
                    break;
                }
                left_min = left_min.min(values[k]);
            }
            let mut right_min = height;
            let mut k = p;
            while k + 1 < n {
                k += 1;
                if values[k] > height {
                    break;
                }
                right_min = right_min.min(values[k]);
            }
            (p, height - left_min.max(right_min))
        })
        .collect()
}

/// One side of a peak condition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum PeakBound {
    /// One value for every peak.
    Scalar(f64),
    /// One value per sample of the signal. Each peak reads its own sample.
    PerSample(Vec<f64>),
}

/// The closed interval a peak property must lie in. A missing side is open.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PeakInterval {
    /// The smallest value kept.
    #[serde(default)]
    pub min: Option<PeakBound>,
    /// The largest value kept.
    #[serde(default)]
    pub max: Option<PeakBound>,
}

impl PeakInterval {
    /// Keeps every peak and reports the property.
    #[must_use]
    pub fn any() -> Self {
        Self::default()
    }

    /// Keeps values of `min` or more.
    #[must_use]
    pub fn at_least(min: f64) -> Self {
        Self {
            min: Some(PeakBound::Scalar(min)),
            max: None,
        }
    }

    /// Keeps values from `min` to `max` inclusive.
    #[must_use]
    pub fn between(min: f64, max: f64) -> Self {
        Self {
            min: Some(PeakBound::Scalar(min)),
            max: Some(PeakBound::Scalar(max)),
        }
    }

    /// Each side resolved at `peaks`.
    fn unpack(&self, signal_len: usize, peaks: &[usize]) -> Result<[Option<Vec<f64>>; 2]> {
        let side = |bound: &Option<PeakBound>| -> Result<Option<Vec<f64>>> {
            match bound {
                None => Ok(None),
                Some(PeakBound::Scalar(value)) => Ok(Some(vec![*value; peaks.len()])),
                Some(PeakBound::PerSample(values)) => {
                    if values.len() != signal_len {
                        return Err(invalid(format!(
                            "a per-sample peak condition of {} values does not match {signal_len} \
                             samples",
                            values.len()
                        )));
                    }
                    Ok(Some(peaks.iter().map(|peak| values[*peak]).collect()))
                }
            }
        };
        Ok([side(&self.min)?, side(&self.max)?])
    }
}

/// A `None` condition in [`find_peaks_with`] skips that filter. A width request also
/// computes and reports prominence, even when the prominence filter is off.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FindPeaksOptions {
    /// Required peak height.
    #[serde(default)]
    pub height: Option<PeakInterval>,
    /// Required vertical distance to both neighboring samples.
    #[serde(default)]
    pub threshold: Option<PeakInterval>,
    /// Smallest horizontal distance between kept peaks, in samples, at least 1.
    /// Smaller peaks are removed first.
    #[serde(default)]
    pub distance: Option<f64>,
    /// Required prominence.
    #[serde(default)]
    pub prominence: Option<PeakInterval>,
    /// Required width in samples.
    #[serde(default)]
    pub width: Option<PeakInterval>,
    /// Window in samples for the prominence search, above 1. `None` searches the whole signal.
    #[serde(default)]
    pub wlen: Option<f64>,
    /// The fraction of the prominence at which the width is measured. The default is 0.5.
    #[serde(default = "default_relative_height")]
    pub rel_height: f64,
    /// Required size of the flat top, in samples.
    #[serde(default)]
    pub plateau_size: Option<PeakInterval>,
}

fn default_relative_height() -> f64 {
    0.5
}

impl Default for FindPeaksOptions {
    fn default() -> Self {
        Self {
            height: None,
            threshold: None,
            distance: None,
            prominence: None,
            width: None,
            wlen: None,
            rel_height: 0.5,
            plateau_size: None,
        }
    }
}

/// The peaks of [`find_peaks_with`] and the properties its conditions computed.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Peaks {
    /// Sample index of each peak. A flat top reports its middle, rounded down.
    pub peaks: Vec<usize>,
    /// Flat-top sizes, with `plateau_size`.
    pub plateau_sizes: Option<Vec<usize>>,
    /// First sample of each flat top, with `plateau_size`.
    pub left_edges: Option<Vec<usize>>,
    /// Last sample of each flat top, with `plateau_size`.
    pub right_edges: Option<Vec<usize>>,
    /// Peak heights, with `height`.
    pub peak_heights: Option<Vec<f64>>,
    /// Height above the sample before, with `threshold`.
    pub left_thresholds: Option<Vec<f64>>,
    /// Height above the sample after, with `threshold`.
    pub right_thresholds: Option<Vec<f64>>,
    /// Prominences and bases, with `prominence` or `width`.
    pub prominences: Option<PeakProminences>,
    /// Widths, with `width`.
    pub widths: Option<PeakWidths>,
}

/// The prominences and bases of a set of peaks.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PeakProminences {
    /// Height of each peak above its higher base.
    pub prominences: Vec<f64>,
    /// Sample of the lowest point on the left side.
    pub left_bases: Vec<usize>,
    /// Sample of the lowest point on the right side.
    pub right_bases: Vec<usize>,
}

/// The widths of a set of peaks and where they were measured.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PeakWidths {
    /// Width of each peak in samples.
    pub widths: Vec<f64>,
    /// The height at which each width was measured.
    pub width_heights: Vec<f64>,
    /// Interpolated left crossing of that height.
    pub left_ips: Vec<f64>,
    /// Interpolated right crossing of that height.
    pub right_ips: Vec<f64>,
}

/// The middle, first and last sample of each maximum.
fn local_maxima(x: &[f64]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let (mut middles, mut lefts, mut rights) = (Vec::new(), Vec::new(), Vec::new());
    if x.len() < 3 {
        return (middles, lefts, rights);
    }
    let last = x.len() - 1;
    let mut i = 1;
    while i < last {
        if x[i - 1] < x[i] {
            let mut ahead = i + 1;
            while ahead < last && x[ahead] == x[i] {
                ahead += 1;
            }
            if x[ahead] < x[i] {
                lefts.push(i);
                rights.push(ahead - 1);
                middles.push((i + ahead - 1) / 2);
                i = ahead;
            }
        }
        i += 1;
    }
    (middles, lefts, rights)
}

/// Which values lie inside the bounds, ends included.
fn select(values: &[f64], bounds: &[Option<Vec<f64>>; 2]) -> Vec<bool> {
    let mut keep = vec![true; values.len()];
    if let Some(min) = &bounds[0] {
        for ((keep, value), min) in keep.iter_mut().zip(values).zip(min) {
            *keep &= min <= value;
        }
    }
    if let Some(max) = &bounds[1] {
        for ((keep, value), max) in keep.iter_mut().zip(values).zip(max) {
            *keep &= value <= max;
        }
    }
    keep
}

fn retain<T: Copy>(values: &mut Vec<T>, keep: &[bool]) {
    let mut flags = keep.iter();
    values.retain(|_| flags.next().copied().unwrap_or(false));
}

fn retain_some<T: Copy>(values: &mut Option<Vec<T>>, keep: &[bool]) {
    if let Some(values) = values {
        retain(values, keep);
    }
}

impl Peaks {
    fn retain(&mut self, keep: &[bool]) {
        retain(&mut self.peaks, keep);
        retain_some(&mut self.plateau_sizes, keep);
        retain_some(&mut self.left_edges, keep);
        retain_some(&mut self.right_edges, keep);
        retain_some(&mut self.peak_heights, keep);
        retain_some(&mut self.left_thresholds, keep);
        retain_some(&mut self.right_thresholds, keep);
        if let Some(p) = &mut self.prominences {
            retain(&mut p.prominences, keep);
            retain(&mut p.left_bases, keep);
            retain(&mut p.right_bases, keep);
        }
        if let Some(w) = &mut self.widths {
            retain(&mut w.widths, keep);
            retain(&mut w.width_heights, keep);
            retain(&mut w.left_ips, keep);
            retain(&mut w.right_ips, keep);
        }
    }
}

/// Finds local maxima and keeps those that meet every condition.
///
/// A flat top reports its middle sample. Matches SciPy's `find_peaks`, except
/// for ties under `distance`.
///
/// # Order of the conditions
///
/// The conditions apply in this order: plateau size, height, threshold,
/// distance, prominence and width. With `distance`, the order in which peaks of
/// equal height are kept is deterministic but is not index order. SciPy's order
/// depends on the processor.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `distance` is
/// nonfinite or below 1, or a per-sample condition differs from the signal in
/// length. Prominence and width checks can also return the errors of
/// [`peak_prominences`] and [`peak_widths`].
pub fn find_peaks_with(x: &[f64], options: &FindPeaksOptions) -> Result<Peaks> {
    if let Some(distance) = options.distance
        && (!distance.is_finite() || distance < 1.0)
    {
        return Err(invalid("`distance` must be finite and at least 1"));
    }
    let (peaks, left_edges, right_edges) = local_maxima(x);
    let mut found = Peaks {
        peaks,
        ..Peaks::default()
    };
    if let Some(interval) = &options.plateau_size {
        let sizes: Vec<usize> = left_edges
            .iter()
            .zip(&right_edges)
            .map(|(left, right)| right - left + 1)
            .collect();
        let bounds = interval.unpack(x.len(), &found.peaks)?;
        let as_float: Vec<f64> = sizes.iter().map(|size| *size as f64).collect();
        let keep = select(&as_float, &bounds);
        found.plateau_sizes = Some(sizes);
        found.left_edges = Some(left_edges);
        found.right_edges = Some(right_edges);
        found.retain(&keep);
    }
    if let Some(interval) = &options.height {
        let heights: Vec<f64> = found.peaks.iter().map(|peak| x[*peak]).collect();
        let bounds = interval.unpack(x.len(), &found.peaks)?;
        let keep = select(&heights, &bounds);
        found.peak_heights = Some(heights);
        found.retain(&keep);
    }
    if let Some(interval) = &options.threshold {
        let bounds = interval.unpack(x.len(), &found.peaks)?;
        let left: Vec<f64> = found.peaks.iter().map(|p| x[*p] - x[*p - 1]).collect();
        let right: Vec<f64> = found.peaks.iter().map(|p| x[*p] - x[*p + 1]).collect();
        let mut keep = vec![true; left.len()];
        // The smaller and the larger difference carry a NaN, and a NaN fails the test.
        let carry = |l: f64, r: f64, pick: fn(f64, f64) -> f64| {
            if l.is_nan() || r.is_nan() {
                f64::NAN
            } else {
                pick(l, r)
            }
        };
        if let Some(min) = &bounds[0] {
            for (i, min) in min.iter().enumerate() {
                keep[i] &= *min <= carry(left[i], right[i], f64::min);
            }
        }
        if let Some(max) = &bounds[1] {
            for (i, max) in max.iter().enumerate() {
                keep[i] &= carry(left[i], right[i], f64::max) <= *max;
            }
        }
        found.left_thresholds = Some(left);
        found.right_thresholds = Some(right);
        found.retain(&keep);
    }
    if let Some(distance) = options.distance {
        let keep = select_by_distance(&found.peaks, x, distance);
        found.retain(&keep);
    }
    if options.prominence.is_some() || options.width.is_some() {
        found.prominences = Some(peak_prominences(x, &found.peaks, options.wlen)?);
    }
    if let Some(interval) = &options.prominence {
        let bounds = interval.unpack(x.len(), &found.peaks)?;
        let keep = match &found.prominences {
            Some(p) => select(&p.prominences, &bounds),
            None => Vec::new(),
        };
        found.retain(&keep);
    }
    if let Some(interval) = &options.width {
        let widths = match &found.prominences {
            Some(p) => widths_at(x, &found.peaks, options.rel_height, p)?,
            None => PeakWidths::default(),
        };
        let bounds = interval.unpack(x.len(), &found.peaks)?;
        let keep = select(&widths.widths, &bounds);
        found.widths = Some(widths);
        found.retain(&keep);
    }
    Ok(found)
}

/// The sort order of doubles. A NaN sorts after every number.
fn sorts_before(a: f64, b: f64) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

/// Sorts the indices `order` by heap sort, the fallback of [`introsort_indices`].
fn heap_sort_indices(values: &[f64], order: &mut [usize]) {
    let n = order.len();
    // Positions count from one.
    let key = |order: &[usize], position: usize| values[order[position - 1]];
    let sift = |order: &mut [usize], start: usize, held: usize, n: usize| {
        let (mut i, mut j) = (start, start * 2);
        while j <= n {
            if j < n && sorts_before(key(order, j), key(order, j + 1)) {
                j += 1;
            }
            if sorts_before(values[held], key(order, j)) {
                order[i - 1] = order[j - 1];
                i = j;
                j += j;
            } else {
                break;
            }
        }
        order[i - 1] = held;
    };
    for l in (1..=n / 2).rev() {
        let held = order[l - 1];
        sift(order, l, held, n);
    }
    let mut n = n;
    while n > 1 {
        let held = order[n - 1];
        order[n - 1] = order[0];
        n -= 1;
        sift(order, 1, held, n);
    }
}

/// The indices that sort `values`, by introsort. Ties keep the order of NumPy's
/// `argsort` without SIMD instructions.
fn introsort_indices(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    if order.len() < 2 {
        return order;
    }
    let lt = |a: usize, b: usize| sorts_before(values[a], values[b]);
    let mut stack: Vec<(usize, usize, i32)> = Vec::new();
    let (mut pl, mut pr) = (0_usize, order.len() - 1);
    let mut depth = 2 * order.len().ilog2() as i32;
    loop {
        if depth < 0 {
            heap_sort_indices(values, &mut order[pl..=pr]);
        } else {
            while pr - pl > 16 {
                let pm = pl + ((pr - pl) >> 1);
                if lt(order[pm], order[pl]) {
                    order.swap(pm, pl);
                }
                if lt(order[pr], order[pm]) {
                    order.swap(pr, pm);
                }
                if lt(order[pm], order[pl]) {
                    order.swap(pm, pl);
                }
                let pivot = values[order[pm]];
                let (mut pi, mut pj) = (pl, pr - 1);
                order.swap(pm, pj);
                loop {
                    pi += 1;
                    while sorts_before(values[order[pi]], pivot) {
                        pi += 1;
                    }
                    pj -= 1;
                    while sorts_before(pivot, values[order[pj]]) {
                        pj -= 1;
                    }
                    if pi >= pj {
                        break;
                    }
                    order.swap(pi, pj);
                }
                order.swap(pi, pr - 1);
                depth -= 1;
                // The larger part waits on the stack.
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, depth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, depth));
                    pl = pi + 1;
                }
            }
            for pi in pl + 1..=pr {
                let held = order[pi];
                let mut pj = pi;
                while pj > pl && sorts_before(values[held], values[order[pj - 1]]) {
                    order[pj] = order[pj - 1];
                    pj -= 1;
                }
                order[pj] = held;
            }
        }
        match stack.pop() {
            Some((low, high, saved)) => {
                pl = low;
                pr = high;
                depth = saved;
            }
            None => break,
        }
    }
    order
}

/// Which peaks to keep. The highest peaks come first and drop their neighbors
/// closer than `distance`.
fn select_by_distance(peaks: &[usize], x: &[f64], distance: f64) -> Vec<bool> {
    let distance = distance.ceil() as usize;
    let mut keep = vec![true; peaks.len()];
    let priority: Vec<f64> = peaks.iter().map(|peak| x[*peak]).collect();
    let order = introsort_indices(&priority);
    for &j in order.iter().rev() {
        if !keep[j] {
            continue;
        }
        let mut k = j;
        while k > 0 && peaks[j] - peaks[k - 1] < distance {
            k -= 1;
            keep[k] = false;
        }
        let mut k = j + 1;
        while k < peaks.len() && peaks[k] - peaks[j] < distance {
            keep[k] = false;
            k += 1;
        }
    }
    keep
}

/// Computes each peak's height above the higher of its two bases.
///
/// `wlen` limits the base search to a window of that many samples around the
/// peak, rounded up to an odd count. `None` searches the whole signal.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when a peak lies
/// outside the signal or when `wlen` is 1 or less.
pub fn peak_prominences(x: &[f64], peaks: &[usize], wlen: Option<f64>) -> Result<PeakProminences> {
    let half_window = match wlen {
        None => None,
        Some(value) if value > 1.0 => Some(value.ceil() as usize / 2),
        Some(value) => {
            return Err(invalid(format!(
                "`wlen` must be larger than 1, not {value}"
            )));
        }
    };
    let mut out = PeakProminences::default();
    for &peak in peaks {
        if peak >= x.len() {
            return Err(invalid(format!("peak {peak} is not a valid index for `x`")));
        }
        let (mut low, mut high) = (0, x.len() - 1);
        if let Some(half_window) = half_window {
            low = peak.saturating_sub(half_window);
            high = (peak + half_window).min(high);
        }
        let height = x[peak];
        let (mut left_base, mut left_min) = (peak, height);
        let mut i = peak + 1;
        while low < i && x[i - 1] <= height {
            i -= 1;
            if x[i] < left_min {
                left_min = x[i];
                left_base = i;
            }
        }
        let (mut right_base, mut right_min) = (peak, height);
        let mut i = peak;
        while i <= high && x[i] <= height {
            if x[i] < right_min {
                right_min = x[i];
                right_base = i;
            }
            i += 1;
        }
        out.prominences.push(height - left_min.max(right_min));
        out.left_bases.push(left_base);
        out.right_bases.push(right_base);
    }
    Ok(out)
}

/// Computes each peak's width at `rel_height` of its prominence.
///
/// `prominences` are those of [`peak_prominences`] for the same peaks. `None`
/// computes them with `wlen`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `rel_height`
/// is negative or nonfinite, a prominence is negative or the prominence data
/// do not match the peaks. Computing the prominences can also return the
/// errors of [`peak_prominences`].
pub fn peak_widths(
    x: &[f64],
    peaks: &[usize],
    rel_height: f64,
    prominences: Option<&PeakProminences>,
    wlen: Option<f64>,
) -> Result<PeakWidths> {
    match prominences {
        Some(given) => widths_at(x, peaks, rel_height, given),
        None => widths_at(x, peaks, rel_height, &peak_prominences(x, peaks, wlen)?),
    }
}

fn widths_at(
    x: &[f64],
    peaks: &[usize],
    rel_height: f64,
    data: &PeakProminences,
) -> Result<PeakWidths> {
    if !rel_height.is_finite() || rel_height < 0.0 {
        return Err(invalid("`rel_height` must be finite and at least 0"));
    }
    if data.prominences.len() != peaks.len()
        || data.left_bases.len() != peaks.len()
        || data.right_bases.len() != peaks.len()
    {
        return Err(invalid(
            "the prominence data must have one entry for each peak",
        ));
    }
    let mut out = PeakWidths::default();
    for (p, &peak) in peaks.iter().enumerate() {
        let (low, high) = (data.left_bases[p], data.right_bases[p]);
        if data.prominences[p] < 0.0 || !(low <= peak && peak <= high && high < x.len()) {
            return Err(invalid(format!(
                "prominence data is invalid for peak {peak}"
            )));
        }
        let height = x[peak] - data.prominences[p] * rel_height;
        let mut i = peak;
        while low < i && height < x[i] {
            i -= 1;
        }
        let mut left = i as f64;
        if x[i] < height {
            left += (height - x[i]) / (x[i + 1] - x[i]);
        }
        let mut i = peak;
        while i < high && height < x[i] {
            i += 1;
        }
        let mut right = i as f64;
        if x[i] < height {
            right -= (height - x[i]) / (x[i - 1] - x[i]);
        }
        out.widths.push(right - left);
        out.width_heights.push(height);
        out.left_ips.push(left);
        out.right_ips.push(right);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_peak_is_reported_with_its_prominence() {
        let x = [0.0, 3.0, 1.0, 5.0, 0.0, 2.0, 2.0, 1.0];
        let peaks = peaks_with_prominence(&x);
        assert_eq!(peaks.iter().map(|p| p.0).collect::<Vec<_>>(), vec![1, 3, 5]);
        assert!((peaks[0].1 - 2.0).abs() < 1e-12);
        assert!((peaks[1].1 - 5.0).abs() < 1e-12);
        assert!((peaks[2].1 - 1.0).abs() < 1e-12);
    }
}
