// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Exact order statistics of a series too long to hold in memory.

/// Each histogram of [`OrderSearch`] has enough bins for all 16-bit values. A pass
/// suffices when each bin holds at most one distinct sample value.
const SEARCH_BINS: usize = 1 << 16;

/// Maximum samples that [`OrderSearch`] stores and sorts from one interval.
/// These samples take as much memory as one histogram.
pub(super) const SEARCH_HELD: u64 = 3 * SEARCH_BINS as u64;

/// The bins, and a cell on each side for the values outside a guessed span.
const SEARCH_CELLS: usize = SEARCH_BINS + 2;

/// What one open interval of [`OrderSearch`] gathers in a pass.
pub(super) enum Tally {
    Held(Vec<f64>),
    Bins {
        scale: f64,
        counts: Vec<u64>,
        lows: Vec<f64>,
        highs: Vec<f64>,
    },
}

/// A value interval that holds ranks not yet found.
pub(super) struct OpenInterval {
    pub(super) low: f64,
    pub(super) high: f64,
    /// Whether values outside the span are in the interval, in the outer cells.
    pub(super) tails: bool,
    pub(super) below: u64,
    pub(super) ranks: Vec<u64>,
    pub(super) tally: Tally,
}

impl OpenInterval {
    pub(super) fn add(&mut self, samples: &[f64]) {
        let (low, high, tails) = (self.low, self.high, self.tails);
        match &mut self.tally {
            Tally::Held(values) => {
                values.extend(
                    samples
                        .iter()
                        .filter(|value| **value >= low && **value <= high),
                );
            }
            Tally::Bins {
                scale,
                counts,
                lows,
                highs,
            } => {
                let scale = *scale;
                for &value in samples {
                    let bin = if value < low {
                        if !tails {
                            continue;
                        }
                        0
                    } else if value > high {
                        if !tails {
                            continue;
                        }
                        SEARCH_CELLS - 1
                    } else if value == high {
                        // Separate the endpoints even if the upper bound is infinite.
                        SEARCH_BINS
                    } else {
                        let position = if scale == 0.0 {
                            // An overflowing span would put every sample in the first
                            // bin and repeat the same search on the next pass.
                            (value * 0.5 - low * 0.5) / (high * 0.5 - low * 0.5)
                                * SEARCH_BINS as f64
                        } else if scale.is_infinite() {
                            (value - low) / (high - low) * SEARCH_BINS as f64
                        } else {
                            (value - low) * scale
                        };
                        (position as usize).min(SEARCH_BINS - 1) + 1
                    };
                    counts[bin] += 1;
                    lows[bin] = lows[bin].min(value);
                    highs[bin] = highs[bin].max(value);
                }
            }
        }
    }
}

/// Finds the exact values at given ranks of a series too long to hold in memory.
///
/// Ranks are zero-based and ascending. Each pass over the series counts the samples in bins. The
/// next pass looks inside the bins that hold a rank.
pub struct OrderSearch {
    bounds: (f64, f64),
    found: Vec<(u64, f64)>,
    open: Vec<OpenInterval>,
}

/// Returns the empty bins of a span, with `SEARCH_CELLS` cells.
pub(super) fn empty_bins(low: f64, high: f64) -> Tally {
    Tally::Bins {
        scale: SEARCH_BINS as f64 / (high - low),
        counts: vec![0; SEARCH_CELLS],
        lows: vec![f64::INFINITY; SEARCH_CELLS],
        highs: vec![f64::NEG_INFINITY; SEARCH_CELLS],
    }
}

/// Returns a span of more than one value that holds `low` and `high`.
pub(super) fn guessed_span((low, high): (f64, f64)) -> (f64, f64) {
    if high > low {
        (low, high)
    } else {
        (low, low + low.abs().max(1.0))
    }
}

impl OrderSearch {
    /// Creates a search for `ranks`, ascending, whose first bins span a guess at the values,
    /// such as the range of the first read.
    ///
    /// Values outside the guess need another pass only when a rank falls among them.
    #[must_use]
    pub fn from_guess(ranks: &[u64], guess: (f64, f64)) -> Self {
        let (low, high) = guessed_span(guess);
        Self {
            bounds: (low, high),
            found: Vec::with_capacity(ranks.len()),
            open: vec![OpenInterval {
                low,
                high,
                tails: true,
                below: 0,
                ranks: ranks.to_vec(),
                tally: empty_bins(low, high),
            }],
        }
    }

    /// Creates a search for `ranks`, ascending, in `length` samples that all lie in
    /// `low..=high`.
    #[must_use]
    pub fn new(length: u64, ranks: &[u64], (low, high): (f64, f64)) -> Self {
        let mut search = Self {
            bounds: (low, high),
            found: Vec::with_capacity(ranks.len()),
            open: Vec::new(),
        };
        search.open_interval((low, high), 0, length, ranks.to_vec());
        search
    }

    fn open_interval(&mut self, (low, high): (f64, f64), below: u64, count: u64, ranks: Vec<u64>) {
        if low == high {
            self.found.extend(ranks.into_iter().map(|rank| (rank, low)));
            return;
        }
        let tally = if count <= SEARCH_HELD {
            Tally::Held(Vec::with_capacity(count as usize))
        } else {
            empty_bins(low, high)
        };
        self.open.push(OpenInterval {
            low,
            high,
            tails: false,
            below,
            ranks,
            tally,
        });
    }

    /// Adds the next samples of the current pass.
    pub fn add(&mut self, samples: &[f64]) {
        for interval in &mut self.open {
            interval.add(samples);
        }
    }

    /// Ends a pass. If this returns `true`, feed the same samples through `add` again.
    pub fn finish_pass(&mut self) -> bool {
        for interval in std::mem::take(&mut self.open) {
            let OpenInterval {
                below,
                ranks,
                tally,
                ..
            } = interval;
            match tally {
                Tally::Held(mut values) => {
                    values.sort_unstable_by(f64::total_cmp);
                    self.found.extend(
                        ranks
                            .into_iter()
                            .map(|rank| (rank, values[(rank - below) as usize])),
                    );
                }
                Tally::Bins {
                    counts,
                    lows,
                    highs,
                    ..
                } => {
                    let mut ranks = ranks.into_iter().peekable();
                    let mut before = below;
                    for (bin, &count) in counts.iter().enumerate() {
                        let past = before + count;
                        let mut inside = Vec::new();
                        while let Some(rank) = ranks.next_if(|rank| *rank < past) {
                            if rank == before || lows[bin] == highs[bin] {
                                self.found.push((rank, lows[bin]));
                            } else if rank + 1 == past {
                                self.found.push((rank, highs[bin]));
                            } else {
                                inside.push(rank);
                            }
                        }
                        if !inside.is_empty() {
                            self.open_interval((lows[bin], highs[bin]), before, count, inside);
                        }
                        before = past;
                    }
                }
            }
        }
        !self.open.is_empty()
    }

    /// Returns the bounds the search started with.
    #[must_use]
    pub fn bounds(&self) -> (f64, f64) {
        self.bounds
    }

    /// Returns the value at `rank`, or NaN before it is found.
    #[must_use]
    pub fn value(&self, rank: u64) -> f64 {
        self.found
            .iter()
            .find(|(found, _)| *found == rank)
            .map_or(f64::NAN, |(_, value)| *value)
    }
}
