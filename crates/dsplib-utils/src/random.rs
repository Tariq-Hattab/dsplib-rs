// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Seeded random generators. The same seed reproduces a result exactly.

use std::f64::consts::TAU;

/// A small deterministic generator: splitmix64, and Box-Muller for Gaussians.
#[derive(Debug, Clone)]
pub struct SeededRng(u64);

impl SeededRng {
    /// Creates a generator that starts from `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Draws a uniform value on (0, 1).
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // A 52-bit midpoint is exactly representable even at the upper end.
        // A 53-bit midpoint rounds to 1.0 for the largest integer.
        open_unit_from_bits(z)
    }

    /// Draws a standard normal value.
    pub fn gaussian(&mut self) -> f64 {
        (-2.0 * self.uniform().ln()).sqrt() * (TAU * self.uniform()).cos()
    }
}

fn open_unit_from_bits(bits: u64) -> f64 {
    ((bits >> 12) as f64 + 0.5) / (1u64 << 52) as f64
}

/// The MT19937 generator.
///
/// A seed gives the same uniform values as NumPy's legacy `RandomState`, bit for bit.
#[derive(Debug, Clone)]
pub struct MersenneTwister {
    state: Box<[u32; 624]>,
    index: usize,
    gauss: Option<f64>,
}

impl MersenneTwister {
    /// Creates the state for `seed`.
    #[must_use]
    pub fn new(seed: u32) -> Self {
        let mut state = Box::new([0_u32; 624]);
        state[0] = seed;
        for index in 1..624 {
            let previous = state[index - 1];
            state[index] = 1_812_433_253_u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(index as u32);
        }
        Self {
            state,
            index: 624,
            gauss: None,
        }
    }

    /// Returns the next 32-bit output.
    pub fn next_u32(&mut self) -> u32 {
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7fff_ffff;
        const MATRIX: u32 = 0x9908_b0df;
        if self.index >= 624 {
            let state = &mut self.state;
            for k in 0..624 {
                let y = (state[k] & UPPER) | (state[(k + 1) % 624] & LOWER);
                let mut next = state[(k + 397) % 624] ^ (y >> 1);
                if y & 1 == 1 {
                    next ^= MATRIX;
                }
                state[k] = next;
            }
            self.index = 0;
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// Draws a uniform value on [0, 1).
    pub fn random_sample(&mut self) -> f64 {
        let high = f64::from(self.next_u32() >> 5);
        let low = f64::from(self.next_u32() >> 6);
        (high * 67_108_864.0 + low) / 9_007_199_254_740_992.0
    }

    /// Draws a standard normal value by the polar method, which makes two and keeps the
    /// second for the next call.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(value) = self.gauss.take() {
            return value;
        }
        loop {
            let x1 = 2.0 * self.random_sample() - 1.0;
            let x2 = 2.0 * self.random_sample() - 1.0;
            let r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * r2.ln() / r2).sqrt();
                self.gauss = Some(f * x1);
                return f * x2;
            }
        }
    }

    /// Draws a uniform integer in `0..=max`.
    ///
    /// It takes the low bits of a 32-bit output under the smallest covering mask, and
    /// draws again until they fall in range.
    pub fn interval(&mut self, max: u32) -> u32 {
        let mut mask = max;
        for shift in [1, 2, 4, 8, 16] {
            mask |= mask >> shift;
        }
        loop {
            let value = self.next_u32() & mask;
            if value <= max {
                return value;
            }
        }
    }

    /// Shuffles `values` in place.
    ///
    /// # Panics
    ///
    /// Panics when the last index in `values` exceeds `u32::MAX`.
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.interval(u32::try_from(i).expect("a 32-bit length")) as usize;
            values.swap(i, j);
        }
    }

    /// Returns `0..n` in random order.
    ///
    /// # Panics
    ///
    /// Panics when the last index exceeds `u32::MAX` or the array size overflows.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut values: Vec<usize> = (0..n).collect();
        self.shuffle(&mut values);
        values
    }
}

#[cfg(test)]
mod tests {
    use super::MersenneTwister;

    #[test]
    fn a_seed_gives_the_reference_draws() {
        // `numpy.random.RandomState(435656).rand(4)` and `RandomState(0).rand(2)`
        // in NumPy 1.26.4.
        let mut state = MersenneTwister::new(435_656);
        let draws: Vec<f64> = (0..4).map(|_| state.random_sample()).collect();
        assert_eq!(
            draws,
            [
                0.089_254_755_569_227_9,
                0.769_612_229_112_802_1,
                0.904_621_178_979_198_4,
                0.524_364_836_229_025_2
            ]
        );
        let mut zero = MersenneTwister::new(0);
        assert_eq!(zero.random_sample(), 0.548_813_503_927_324_8);
        assert_eq!(zero.random_sample(), 0.715_189_366_372_419_5);
    }

    #[test]
    fn a_seed_gives_the_reference_permutation() {
        // `numpy.random.RandomState(0).permutation(10)` in NumPy 1.26.4.
        assert_eq!(
            MersenneTwister::new(0).permutation(10),
            [2, 8, 4, 9, 1, 6, 7, 3, 0, 5]
        );
    }
}
