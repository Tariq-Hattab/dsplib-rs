// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A cascade of second-order sections over one to eight interleaved channels. Each single
//! instruction, multiple data (SIMD) lane runs the recurrence of one channel. Separate
//! multiplies and adds give every lane width the same rounding.

use filtfilt::SosFilter;

use crate::primitives::apply::lanes::MAX_LANES;
use crate::{DspError, Result};

/// One normalized second-order section with its denominator negated.
///
/// [`crate::FilterPlan`] requires `a0 == 1`. `na1` and `na2` are exact sign flips of
/// `a1` and `a2`, so every result stays bit-identical.
#[derive(Clone, Copy, Debug, Default)]
struct Section {
    b0: f64,
    b1: f64,
    b2: f64,
    na1: f64,
    na2: f64,
}

impl From<&SosFilter<f64>> for Section {
    fn from(filter: &SosFilter<f64>) -> Self {
        Self {
            b0: filter.b[0],
            b1: filter.b[1],
            b2: filter.b[2],
            na1: -filter.a[1],
            na2: -filter.a[2],
        }
    }
}

/// The transposed direct form II state of one section: `[z0[lane], z1[lane]]`.
type LaneState<const L: usize> = [[f64; L]; 2];

/// Running check for NaN and infinite values, with one sum per lane for the
/// input and one for the output. A sum of zero means every value was finite.
#[derive(Clone, Copy, Debug)]
struct Guard<const L: usize> {
    input: [f64; L],
    output: [f64; L],
}

impl<const L: usize> Default for Guard<L> {
    fn default() -> Self {
        Self {
            input: [0.0; L],
            output: [0.0; L],
        }
    }
}

/// Filters one sample position of every lane.
///
/// `guard` sums `x * 0.0`, which is zero for a finite `x` and NaN otherwise. Rust
/// never assumes that values are not NaN, so the compiler keeps the sum.
#[inline(always)]
fn step<const L: usize, const N: usize>(
    sections: &[Section; N],
    state: &mut [LaneState<L>; N],
    values: &mut [f64; L],
    guard: &mut Guard<L>,
) {
    let mut v = *values;
    for (tally, value) in guard.input.iter_mut().zip(&v) {
        *tally += *value * 0.0;
    }
    for index in 0..N {
        let section = sections[index];
        let lane = &mut state[index];
        let mut y = [0.0_f64; L];
        for slot in 0..L {
            y[slot] = section.b0 * v[slot] + lane[0][slot];
        }
        for slot in 0..L {
            lane[0][slot] = section.b1 * v[slot] + (section.na1 * y[slot] + lane[1][slot]);
        }
        for slot in 0..L {
            lane[1][slot] = section.b2 * v[slot] + section.na2 * y[slot];
        }
        v = y;
    }
    for (tally, value) in guard.output.iter_mut().zip(&v) {
        *tally += *value * 0.0;
    }
    *values = v;
}

/// Runs the recurrence of [`step`] with a section count known only at run time,
/// for cascades longer than the unrolled set.
#[inline(always)]
fn step_dynamic<const L: usize>(
    sections: &[Section],
    state: &mut [LaneState<L>],
    values: &mut [f64; L],
    guard: &mut Guard<L>,
) {
    let mut v = *values;
    for (tally, value) in guard.input.iter_mut().zip(&v) {
        *tally += *value * 0.0;
    }
    for (section, lane) in sections.iter().zip(state.iter_mut()) {
        let mut y = [0.0_f64; L];
        for slot in 0..L {
            y[slot] = section.b0 * v[slot] + lane[0][slot];
        }
        for slot in 0..L {
            lane[0][slot] = section.b1 * v[slot] + (section.na1 * y[slot] + lane[1][slot]);
        }
        for slot in 0..L {
            lane[1][slot] = section.b2 * v[slot] + section.na2 * y[slot];
        }
        v = y;
    }
    for (tally, value) in guard.output.iter_mut().zip(&v) {
        *tally += *value * 0.0;
    }
    *values = v;
}

/// Scales the steady state by each lane's first value of the pass.
#[inline(always)]
fn seed<const L: usize>(
    zi: &[[f64; 2]],
    state: &mut [LaneState<L>],
    positions: &[[f64; L]],
    reverse: bool,
) {
    let first = if reverse {
        positions.last()
    } else {
        positions.first()
    };
    let Some(first) = first else { return };
    for (rest, lane) in zi.iter().zip(state.iter_mut()) {
        for slot in 0..L {
            lane[0][slot] = rest[0] * first[slot];
            lane[1][slot] = rest[1] * first[slot];
        }
    }
}

/// Filters one interleaved block with a fully unrolled cascade.
///
/// Coefficients and state are copied into locals, so the compiler can keep both
/// in registers for the whole block.
#[inline(always)]
fn run_block<const L: usize, const N: usize>(
    sections: &[Section],
    zi: &[[f64; 2]],
    state: &mut [LaneState<L>],
    data: &mut [f64],
    reverse: bool,
    start_pass: bool,
) -> Guard<L> {
    let mut coefficients = [Section::default(); N];
    coefficients.copy_from_slice(&sections[..N]);
    let mut local = [[[0.0_f64; L]; 2]; N];
    local.copy_from_slice(&state[..N]);
    let mut guard = Guard::<L>::default();
    let (positions, _) = data.as_chunks_mut::<L>();
    if start_pass {
        seed(zi, &mut local, positions, reverse);
    }
    if reverse {
        for values in positions.iter_mut().rev() {
            step::<L, N>(&coefficients, &mut local, values, &mut guard);
        }
    } else {
        for values in positions {
            step::<L, N>(&coefficients, &mut local, values, &mut guard);
        }
    }
    state[..N].copy_from_slice(&local);
    guard
}

/// Filters one interleaved block of a long cascade with [`step_dynamic`]. The
/// arithmetic is that of [`run_block`].
#[inline(always)]
fn run_block_dynamic<const L: usize>(
    sections: &[Section],
    zi: &[[f64; 2]],
    state: &mut [LaneState<L>],
    data: &mut [f64],
    reverse: bool,
    start_pass: bool,
) -> Guard<L> {
    let mut guard = Guard::<L>::default();
    let (positions, _) = data.as_chunks_mut::<L>();
    if start_pass {
        seed(zi, state, positions, reverse);
    }
    if reverse {
        for values in positions.iter_mut().rev() {
            step_dynamic(sections, state, values, &mut guard);
        }
    } else {
        for values in positions {
            step_dynamic(sections, state, values, &mut guard);
        }
    }
    guard
}

/// Runs the unrolled kernel for this cascade length, or the dynamic one past
/// eight sections.
#[inline(always)]
fn run_lanes<const L: usize>(
    sections: &[Section],
    zi: &[[f64; 2]],
    state: &mut [LaneState<L>],
    data: &mut [f64],
    reverse: bool,
    start_pass: bool,
) -> Guard<L> {
    macro_rules! unrolled {
        ($($count:literal),*) => {
            match sections.len() {
                $($count => run_block::<L, $count>(sections, zi, state, data, reverse, start_pass),)*
                _ => run_block_dynamic::<L>(sections, zi, state, data, reverse, start_pass),
            }
        };
    }
    unrolled!(1, 2, 3, 4, 5, 6, 7, 8)
}

// SSE2 is part of the x86-64 baseline, so the two-lane kernel needs no gate. Each
// wider kernel is compiled for its feature set and runs only after a runtime check.
// One binary therefore runs on every x86-64 machine.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn run_lanes_avx(
    sections: &[Section],
    zi: &[[f64; 2]],
    state: &mut [LaneState<4>],
    data: &mut [f64],
    reverse: bool,
    start_pass: bool,
) -> Guard<4> {
    run_lanes::<4>(sections, zi, state, data, reverse, start_pass)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn run_lanes_avx512(
    sections: &[Section],
    zi: &[[f64; 2]],
    state: &mut [LaneState<8>],
    data: &mut [f64],
    reverse: bool,
    start_pass: bool,
) -> Guard<8> {
    run_lanes::<8>(sections, zi, state, data, reverse, start_pass)
}

/// State and coefficients for one lane width.
#[derive(Clone, Debug)]
struct Lanes<const L: usize> {
    sections: Vec<Section>,
    zi: Vec<[f64; 2]>,
    state: Vec<LaneState<L>>,
}

impl<const L: usize> Lanes<L> {
    fn new(sections: Vec<Section>, zi: Vec<[f64; 2]>) -> Self {
        let state = vec![[[0.0; L]; 2]; sections.len()];
        Self {
            sections,
            zi,
            state,
        }
    }

    /// Sets the state for a pass that does not start from its first value.
    fn set_state(&mut self, start: Start<'_>) -> Result<()> {
        match start {
            Start::SteadyState => {}
            Start::Rest => self.state.fill([[0.0; L]; 2]),
            Start::States(values) => {
                let per_lane = 2 * self.state.len();
                if values.len() != per_lane * L {
                    return Err(DspError::Invalid(
                        "initial states must hold two values per section for every lane".into(),
                    ));
                }
                for (lane, states) in values.chunks_exact(per_lane).enumerate() {
                    for (section, pair) in self.state.iter_mut().zip(states.as_chunks::<2>().0) {
                        section[0][lane] = pair[0];
                        section[1][lane] = pair[1];
                    }
                }
            }
        }
        Ok(())
    }

    /// The state in the layout [`Start::States`] reads.
    fn states(&self) -> Vec<f64> {
        let mut values = Vec::with_capacity(2 * self.state.len() * L);
        for lane in 0..L {
            for section in &self.state {
                values.push(section[0][lane]);
                values.push(section[1][lane]);
            }
        }
        values
    }

    fn state_is_finite(&self) -> bool {
        self.state
            .iter()
            .all(|lane| all_finite(&lane[0]) && all_finite(&lane[1]))
    }
}

/// The state a pass starts from.
#[derive(Clone, Copy, Debug)]
pub enum Start<'a> {
    /// The steady state, scaled by the first value of the pass.
    SteadyState,
    /// Zero state.
    Rest,
    /// Explicit states: two per section, sections in order, lane after lane.
    States(&'a [f64]),
}

/// A cascade over interleaved channels.
///
/// It holds the state across every block of a pass. [`Cascade::begin`] starts
/// the next pass from the chosen state.
#[derive(Clone, Debug)]
pub struct Cascade {
    width: Width,
    start_pass: bool,
}

#[derive(Clone, Debug)]
enum Width {
    One(Lanes<1>),
    Two(Lanes<2>),
    Four(Lanes<4>),
    Eight(Lanes<8>),
}

impl Cascade {
    /// Builds the cascade and its steady state for `lanes` channels.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `lanes` is not a supported width or
    /// [`crate::sosfilt_zi`] rejects the cascade. Returns
    /// [`DspError::NonFinite`] when the steady state is NaN or infinite.
    pub fn new(rows: &[[f64; 6]], lanes: usize) -> Result<Self> {
        if lanes == 0 || lanes > MAX_LANES || !lanes.is_power_of_two() {
            return Err(DspError::Invalid(
                "lane count must be a power of two within the supported width".into(),
            ));
        }
        let filters: Vec<SosFilter<f64>> = rows.iter().copied().map(SosFilter::from).collect();
        let zi = crate::primitives::transients::initial_conditions::sosfilt_zi(rows)?;
        if !zi.iter().all(|rest| all_finite(rest)) {
            return Err(DspError::NonFinite("initialization"));
        }
        let sections: Vec<Section> = filters.iter().map(Section::from).collect();
        let width = match lanes {
            1 => Width::One(Lanes::new(sections, zi)),
            2 => Width::Two(Lanes::new(sections, zi)),
            4 => Width::Four(Lanes::new(sections, zi)),
            _ => Width::Eight(Lanes::new(sections, zi)),
        };
        Ok(Self {
            width,
            start_pass: true,
        })
    }

    pub(crate) fn lanes(&self) -> usize {
        match &self.width {
            Width::One(_) => 1,
            Width::Two(_) => 2,
            Width::Four(_) => 4,
            Width::Eight(_) => MAX_LANES,
        }
    }

    /// The current state: two per section, sections in order, lane after lane.
    ///
    /// A pass that starts from [`Start::States`] with these values continues
    /// bit-identically.
    pub(crate) fn states(&self) -> Vec<f64> {
        match &self.width {
            Width::One(lanes) => lanes.states(),
            Width::Two(lanes) => lanes.states(),
            Width::Four(lanes) => lanes.states(),
            Width::Eight(lanes) => lanes.states(),
        }
    }

    /// Begins a new pass from `start`. A steady-state pass scales its state by
    /// the first value of its first block.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when explicit states have another length.
    pub fn begin(&mut self, start: Start<'_>) -> Result<()> {
        self.start_pass = matches!(start, Start::SteadyState);
        match &mut self.width {
            Width::One(lanes) => lanes.set_state(start),
            Width::Two(lanes) => lanes.set_state(start),
            Width::Four(lanes) => lanes.set_state(start),
            Width::Eight(lanes) => lanes.set_state(start),
        }
    }

    /// Filters one interleaved block in place and keeps the state for the next.
    ///
    /// `data` holds a positive whole number of sample positions, each with one
    /// value per lane. A `reverse` pass runs from the last position to the first.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`] when `data` is empty or is not whole
    /// positions. Returns [`DspError::NonFinite`] when a value or the state is
    /// NaN or infinite.
    pub fn process(&mut self, data: &mut [f64], reverse: bool) -> Result<()> {
        let lanes = self.lanes();
        if data.is_empty() || !data.len().is_multiple_of(lanes) {
            return Err(DspError::Invalid(
                "internal filter block must hold a positive whole number of sample positions"
                    .into(),
            ));
        }
        let start_pass = self.start_pass;
        let (input, output, state) = match &mut self.width {
            Width::One(lanes) => lanes.run(data, reverse, start_pass, run_lanes::<1>),
            Width::Two(lanes) => lanes.run(data, reverse, start_pass, run_lanes::<2>),
            Width::Four(lanes) => lanes.run(data, reverse, start_pass, dispatch_four),
            Width::Eight(lanes) => lanes.run(data, reverse, start_pass, dispatch_eight),
        };
        self.start_pass = false;
        // The input is checked first, so a non-finite input is reported as such
        // even when it also made the output non-finite.
        if !input {
            return Err(DspError::NonFinite("filter input"));
        }
        if !output {
            return Err(DspError::NonFinite("filter output"));
        }
        if !state {
            return Err(DspError::NonFinite(if start_pass {
                "scaled initialization"
            } else {
                "filter state"
            }));
        }
        Ok(())
    }
}

type Runner<const L: usize> =
    fn(&[Section], &[[f64; 2]], &mut [LaneState<L>], &mut [f64], bool, bool) -> Guard<L>;

impl<const L: usize> Lanes<L> {
    /// Runs one block and returns whether the input, the output and the state
    /// were finite.
    fn run(
        &mut self,
        data: &mut [f64],
        reverse: bool,
        start_pass: bool,
        runner: Runner<L>,
    ) -> (bool, bool, bool) {
        let guard = runner(
            &self.sections,
            &self.zi,
            &mut self.state,
            data,
            reverse,
            start_pass,
        );
        (
            all_finite(&guard.input),
            all_finite(&guard.output),
            self.state_is_finite(),
        )
    }
}

/// Runs the four-lane kernel, compiled for AVX when the processor has it.
fn dispatch_four(
    sections: &[Section],
    zi: &[[f64; 2]],
    state: &mut [LaneState<4>],
    data: &mut [f64],
    reverse: bool,
    start_pass: bool,
) -> Guard<4> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx") {
        // SAFETY: the call is guarded by the runtime detection above, which is
        // the only condition the attribute requires.
        return unsafe { run_lanes_avx(sections, zi, state, data, reverse, start_pass) };
    }
    run_lanes::<4>(sections, zi, state, data, reverse, start_pass)
}

/// Runs the eight-lane kernel, compiled for AVX-512 when the processor has it.
fn dispatch_eight(
    sections: &[Section],
    zi: &[[f64; 2]],
    state: &mut [LaneState<8>],
    data: &mut [f64],
    reverse: bool,
    start_pass: bool,
) -> Guard<8> {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") {
        // SAFETY: the call is guarded by the runtime detection above, which is
        // the only condition the attribute requires.
        return unsafe { run_lanes_avx512(sections, zi, state, data, reverse, start_pass) };
    }
    run_lanes::<8>(sections, zi, state, data, reverse, start_pass)
}

/// Returns whether every value is finite.
///
/// The `&` operator evaluates every sample, allowing the compiler to check several values in
/// parallel.
#[inline]
pub(crate) fn all_finite(values: &[f64]) -> bool {
    let mut finite = true;
    for &value in values {
        finite &= value.is_finite();
    }
    finite
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lowpass_sections() -> Vec<[f64; 6]> {
        // A stable fourth-order cascade.
        vec![
            [
                0.02008337,
                0.04016673,
                0.02008337,
                1.0,
                -1.56101808,
                0.64135154,
            ],
            [1.0, 2.0, 1.0, 1.0, -1.78403864, 0.87107659],
        ]
    }

    fn ramp(channels: usize, samples: usize) -> Vec<Vec<f64>> {
        (0..channels)
            .map(|channel| {
                (0..samples)
                    .map(|index| {
                        let phase = (index as f64) * 0.017 + (channel as f64) * 1.31;
                        phase.sin() * 40.0 + (index as f64) * 1e-3
                    })
                    .collect()
            })
            .collect()
    }

    fn filter_scalar(rows: &[[f64; 6]], signal: &[f64], reverse: bool) -> Vec<f64> {
        let mut cascade = Cascade::new(rows, 1).unwrap();
        let mut data = signal.to_vec();
        cascade.process(&mut data, reverse).unwrap();
        data
    }

    fn filter_lanes(
        rows: &[[f64; 6]],
        channels: &[Vec<f64>],
        lanes: usize,
        reverse: bool,
    ) -> Vec<Vec<f64>> {
        let samples = channels[0].len();
        let mut interleaved = vec![0.0; samples * lanes];
        for (index, channel) in channels.iter().enumerate() {
            for (position, value) in channel.iter().enumerate() {
                interleaved[position * lanes + index] = *value;
            }
        }
        let mut cascade = Cascade::new(rows, lanes).unwrap();
        cascade.process(&mut interleaved, reverse).unwrap();
        (0..lanes)
            .map(|index| {
                (0..samples)
                    .map(|position| interleaved[position * lanes + index])
                    .collect()
            })
            .collect()
    }

    #[test]
    fn every_lane_width_is_bit_identical_to_the_scalar_cascade() {
        let rows = lowpass_sections();
        for &lanes in &[2_usize, 4, 8] {
            let channels = ramp(lanes, 4096);
            for reverse in [false, true] {
                let wide = filter_lanes(&rows, &channels, lanes, reverse);
                for (index, channel) in channels.iter().enumerate() {
                    let scalar = filter_scalar(&rows, channel, reverse);
                    assert_eq!(
                        scalar, wide[index],
                        "lane {index} of a {lanes}-wide kernel diverged (reverse={reverse})"
                    );
                }
            }
        }
    }

    #[test]
    fn splitting_a_pass_into_blocks_changes_no_bit() {
        let rows = lowpass_sections();
        let signal = ramp(1, 5000).remove(0);
        let whole = filter_scalar(&rows, &signal, false);
        for block in [1_usize, 7, 64, 257, 4096] {
            let mut cascade = Cascade::new(&rows, 1).unwrap();
            let mut data = signal.clone();
            let mut start = 0;
            while start < data.len() {
                let end = (start + block).min(data.len());
                cascade.process(&mut data[start..end], false).unwrap();
                start = end;
            }
            assert_eq!(whole, data, "block size {block} changed the output");
        }
    }

    #[test]
    fn a_long_cascade_uses_the_dynamic_path_and_stays_lane_exact() {
        let mut rows = lowpass_sections();
        while rows.len() <= 8 {
            rows.push([1.0, 0.0, 0.0, 1.0, -0.5, 0.2]);
        }
        assert!(
            rows.len() > 8,
            "the dynamic path needs more than eight sections"
        );
        let channels = ramp(4, 1024);
        let wide = filter_lanes(&rows, &channels, 4, false);
        for (index, channel) in channels.iter().enumerate() {
            assert_eq!(filter_scalar(&rows, channel, false), wide[index]);
        }
    }

    #[test]
    fn non_finite_input_and_overflow_return_errors() {
        let rows = lowpass_sections();
        let mut cascade = Cascade::new(&rows, 1).unwrap();
        let mut data = vec![1.0, f64::NAN, 3.0];
        assert!(matches!(
            cascade.process(&mut data, false),
            Err(DspError::NonFinite("filter input"))
        ));
        let mut cascade = Cascade::new(&rows, 1).unwrap();
        let mut data = vec![f64::MAX, f64::MAX, f64::MAX, f64::MAX];
        // A finite input can overflow in the filter. Any error is `NonFinite`.
        if let Err(error) = cascade.process(&mut data, false) {
            assert!(matches!(error, DspError::NonFinite(_)));
        }
    }

    #[test]
    fn all_finite_matches_the_per_value_predicate() {
        let cases: [&[f64]; 5] = [
            &[],
            &[0.0, -0.0, 1.0],
            &[1.0, f64::INFINITY],
            &[f64::NEG_INFINITY],
            &[1.0, 2.0, f64::NAN, 4.0],
        ];
        for case in cases {
            assert_eq!(all_finite(case), case.iter().all(|value| value.is_finite()));
        }
    }
}
