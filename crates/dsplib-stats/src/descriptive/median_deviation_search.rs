// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The exact median absolute deviation of a series too long to hold in memory.

use super::median_ranks;
use super::order_search::{
    OpenInterval, OrderSearch, SEARCH_HELD, Tally, empty_bins, guessed_span,
};

/// Candidate ranges for the median and median absolute deviation.
/// The first pass of [`MedianDeviationSearch`] sets these ranges for the second pass.
struct HeldDeviations {
    center_span: (f64, f64),
    center_below: u64,
    center: Vec<f64>,
    left: (f64, f64),
    right: (f64, f64),
    /// Values strictly inside are nearer than the deviation sought, for any median.
    inner: (f64, f64),
    inner_count: u64,
    held: Vec<f64>,
}

/// The stage of a [`MedianDeviationSearch`].
enum DeviationPhase {
    Cells(OpenInterval),
    Held(HeldDeviations),
    Median(OrderSearch),
    Spread { center: f64, search: OrderSearch },
    Done(f64),
}

/// Finds the exact median absolute deviation of a series too long to hold in memory.
///
/// The first pass counts the samples in bins. The next pass holds the samples that can decide
/// the result. When these are too many, an [`OrderSearch`] finds it in more passes.
pub struct MedianDeviationSearch {
    length: u64,
    phase: DeviationPhase,
    deviations: Vec<f64>,
}

/// Returns the mean of the values at `below` and `above` of `sorted`, as [`median`] does.
fn middle_of(sorted: &[f64], below: u64, above: u64) -> f64 {
    let lower = sorted[below as usize];
    if below == above {
        lower
    } else {
        lower.midpoint(sorted[above as usize])
    }
}

/// The nonempty cells of a pass, with the samples before each.
struct Cells {
    lows: Vec<f64>,
    highs: Vec<f64>,
    before: Vec<u64>,
}

impl Cells {
    fn new(counts: &[u64], lows: &[f64], highs: &[f64]) -> Self {
        let mut cells = Self {
            lows: Vec::new(),
            highs: Vec::new(),
            before: vec![0],
        };
        let mut total = 0;
        for (bin, &count) in counts.iter().enumerate() {
            if count > 0 {
                total += count;
                cells.lows.push(lows[bin]);
                cells.highs.push(highs[bin]);
                cells.before.push(total);
            }
        }
        cells
    }

    /// Returns the cell that holds `rank`.
    fn holding(&self, rank: u64) -> usize {
        self.before.partition_point(|before| *before <= rank) - 1
    }

    /// Counts the samples of the cells that lie wholly in the span.
    fn wholly_in(&self, (low, high): (f64, f64)) -> u64 {
        let first = self.lows.partition_point(|value| *value < low);
        let last = self.highs.partition_point(|value| *value <= high);
        self.before[last.max(first)] - self.before[first]
    }

    /// Counts the samples of the cells that overlap the span.
    fn overlapping(&self, (low, high): (f64, f64)) -> u64 {
        let first = self.highs.partition_point(|value| *value < low);
        let last = self.lows.partition_point(|value| *value <= high);
        self.before[last.max(first)] - self.before[first]
    }
}

impl MedianDeviationSearch {
    /// Creates a search over `length` samples. Use a positive length. The first bins span
    /// `guess`, such as the range of the first read.
    #[must_use]
    pub fn new(length: u64, guess: (f64, f64)) -> Self {
        let (low, high) = guessed_span(guess);
        Self {
            length,
            phase: DeviationPhase::Cells(OpenInterval {
                low,
                high,
                tails: true,
                below: 0,
                ranks: Vec::new(),
                tally: empty_bins(low, high),
            }),
            deviations: Vec::new(),
        }
    }

    /// Adds the next samples of the current pass.
    pub fn add(&mut self, samples: &[f64]) {
        match &mut self.phase {
            DeviationPhase::Cells(cells) => cells.add(samples),
            DeviationPhase::Held(held) => {
                let (low, high) = held.center_span;
                let (left, right, inner) = (held.left, held.right, held.inner);
                for &value in samples {
                    if value >= low && value <= high {
                        held.center.push(value);
                    }
                    if (value >= left.0 && value <= left.1)
                        || (value >= right.0 && value <= right.1)
                    {
                        held.held.push(value);
                    } else if value > inner.0 && value < inner.1 {
                        held.inner_count += 1;
                    }
                }
            }
            DeviationPhase::Median(search) => search.add(samples),
            DeviationPhase::Spread { center, search } => {
                self.deviations.clear();
                self.deviations
                    .extend(samples.iter().map(|value| (value - *center).abs()));
                search.add(&self.deviations);
            }
            DeviationPhase::Done(_) => {}
        }
    }

    /// Returns the phase after the first pass.
    ///
    /// It holds the samples inside the brackets that the cell counts give. When the brackets
    /// hold more than `SEARCH_HELD` samples, it searches the whole series again.
    fn after_cells(length: u64, cells: &OpenInterval) -> DeviationPhase {
        let Tally::Bins {
            counts,
            lows,
            highs,
            ..
        } = &cells.tally
        else {
            return DeviationPhase::Done(f64::NAN);
        };
        let cells = Cells::new(counts, lows, highs);
        let (below, above) = median_ranks(length);
        let ranks: &[u64] = if below == above {
            &[below]
        } else {
            &[below, above]
        };
        let (first, last) = (cells.holding(below), cells.holding(above));
        let (center_low, center_high) = (cells.lows[first], cells.highs[last]);
        let (smallest, largest) = (cells.lows[0], cells.highs[cells.highs.len() - 1]);
        let reach = (center_high - smallest).max(largest - center_low);
        // Bounds of the median absolute deviation, for any median in the bracket. The upper
        // bound is the smallest reach whose wholly covered cells hold more than `above` samples.
        // The lower bound is the largest reach whose overlapped cells hold at most `below` samples.
        let (mut low, mut high) = (0.0_f64, reach);
        for _ in 0..200 {
            let middle = low.midpoint(high);
            if middle <= low || middle >= high {
                break;
            }
            if cells.wholly_in((center_high - middle, center_low + middle)) > above {
                high = middle;
            } else {
                low = middle;
            }
        }
        let upper = high;
        let (mut low, mut high) = (0.0_f64, upper);
        for _ in 0..200 {
            let middle = low.midpoint(high);
            if middle <= low || middle >= high {
                break;
            }
            if cells.overlapping((center_low - middle, center_high + middle)) <= below {
                low = middle;
            } else {
                high = middle;
            }
        }
        // Rounding of the sums below must not move a value across a bracket.
        let slack = 16.0 * f64::EPSILON * (center_low.abs() + center_high.abs() + upper);
        let (upper, lower) = (upper + slack, (low - slack).max(0.0));
        let left = (center_low - upper, center_high - lower);
        let right = (center_low + lower, center_high + upper);
        let center_samples = cells.before[last + 1] - cells.before[first];
        if center_samples + cells.overlapping(left) + cells.overlapping(right) > SEARCH_HELD {
            return DeviationPhase::Median(OrderSearch::new(length, ranks, (smallest, largest)));
        }
        DeviationPhase::Held(HeldDeviations {
            center_span: (center_low, center_high),
            center_below: cells.before[first],
            center: Vec::with_capacity(center_samples as usize),
            left,
            right,
            inner: (center_high - lower, center_low + lower),
            inner_count: 0,
            held: Vec::new(),
        })
    }

    /// Ends a pass. If this returns `true`, feed the same samples through `add` again.
    pub fn finish_pass(&mut self) -> bool {
        let (below, above) = median_ranks(self.length);
        let ranks: &[u64] = if below == above {
            &[below]
        } else {
            &[below, above]
        };
        let middle_found = |search: &OrderSearch| {
            if below == above {
                search.value(below)
            } else {
                search.value(below).midpoint(search.value(above))
            }
        };
        let next = match &mut self.phase {
            DeviationPhase::Cells(cells) => Self::after_cells(self.length, cells),
            DeviationPhase::Held(held) => {
                held.center.sort_unstable_by(f64::total_cmp);
                let center = middle_of(
                    &held.center,
                    below - held.center_below,
                    above - held.center_below,
                );
                let mut deviations: Vec<f64> = held
                    .held
                    .iter()
                    .map(|value| (value - center).abs())
                    .collect();
                deviations.sort_unstable_by(f64::total_cmp);
                DeviationPhase::Done(middle_of(
                    &deviations,
                    below - held.inner_count,
                    above - held.inner_count,
                ))
            }
            DeviationPhase::Median(search) => {
                if search.finish_pass() {
                    return true;
                }
                let center = middle_found(search);
                let (low, high) = search.bounds();
                let reach = (low - center).abs().max((high - center).abs());
                DeviationPhase::Spread {
                    center,
                    search: OrderSearch::new(self.length, ranks, (0.0, reach)),
                }
            }
            DeviationPhase::Spread { search, .. } => {
                if search.finish_pass() {
                    return true;
                }
                DeviationPhase::Done(middle_found(search))
            }
            DeviationPhase::Done(_) => return false,
        };
        self.phase = next;
        !matches!(self.phase, DeviationPhase::Done(_))
    }

    /// Returns the median absolute deviation, or `None` before it is found.
    #[must_use]
    pub fn value(&self) -> Option<f64> {
        match self.phase {
            DeviationPhase::Done(value) => Some(value),
            _ => None,
        }
    }
}
