// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Sample buffers that the process keeps for later work.
//!
//! A computation then writes to memory pages that an earlier one touched. The
//! first write to a new page can take longer than the filter that fills it.

use std::sync::Mutex;

struct Kept {
    buffers: Vec<Vec<f64>>,
    /// The largest number of buffers the live shares claimed at one time.
    most: usize,
    /// Number of buffers claimed by all active shares.
    live: usize,
}

static KEPT: Mutex<Kept> = Mutex::new(Kept {
    buffers: Vec::new(),
    most: 0,
    live: 0,
});

/// Records how many buffers a computation needs at once.
///
/// The process keeps at most the largest total that live shares claimed at one time.
/// Later runs can draw from these buffers when they are available and large enough.
#[derive(Debug)]
pub struct SpareShare {
    count: usize,
}

impl SpareShare {
    /// Claims `count` buffers for as long as the share lives.
    #[must_use]
    pub fn new(count: usize) -> Self {
        if let Ok(mut kept) = KEPT.lock() {
            kept.live += count;
            kept.most = kept.most.max(kept.live);
        }
        Self { count }
    }
}

impl Drop for SpareShare {
    fn drop(&mut self) {
        if let Ok(mut kept) = KEPT.lock() {
            kept.live -= self.count;
        }
    }
}

/// Returns the smallest available buffer with room for `samples` values, or the largest
/// available buffer if none fits. Its length stays unchanged. An empty pool gives a new,
/// empty buffer.
#[must_use]
pub fn take(samples: usize) -> Vec<f64> {
    let Ok(mut kept) = KEPT.lock() else {
        return Vec::new();
    };
    let capacities = kept.buffers.iter().map(Vec::capacity).enumerate();
    let fits = capacities
        .clone()
        .filter(|&(_, capacity)| capacity >= samples)
        .min_by_key(|&(_, capacity)| capacity);
    match fits.or_else(|| capacities.max_by_key(|&(_, capacity)| capacity)) {
        Some((index, _)) => kept.buffers.swap_remove(index),
        None => Vec::new(),
    }
}

/// Keeps `buffer` for a later [`take`]. The buffer is freed when the process already
/// holds the largest total that live shares claimed at one time.
pub fn give(buffer: Vec<f64>) {
    if buffer.capacity() == 0 {
        return;
    }
    if let Ok(mut kept) = KEPT.lock()
        && kept.buffers.len() < kept.most
    {
        kept.buffers.push(buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A kept buffer goes to the next [`take`] whose sample count fits in it.
    #[test]
    fn a_given_buffer_returns_to_a_taker_it_fits() {
        let _share = SpareShare::new(2);
        let mut buffer = take(1 << 20);
        buffer.resize(1 << 20, 1.0);
        let address = buffer.as_ptr();
        give(buffer);
        let again = take(1 << 20);
        assert_eq!(again.as_ptr(), address);
        assert_eq!(again.len(), 1 << 20);
        give(again);
    }
}
