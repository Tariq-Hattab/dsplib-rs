// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Application of finite impulse response (FIR) filters: one filter, a chain of filters and a
//! long segment in blocks.

pub(crate) mod chain;
pub(crate) mod passes;
pub(crate) mod phase;
pub(crate) mod recipe;
pub(crate) mod stream;

pub use chain::{ChainFilter, FirChain, FirChainLayout, FirMerge};
pub use passes::fir_passes;
pub use phase::{
    MinimumPhaseMethod, PhaseMode, apply_fir, fir_delay_samples, minimum_phase, minimum_phase_half,
    minimum_phase_with,
};
pub use recipe::{
    BandRecipe, BandRequest, FilterLength, FirDesignMethod, LengthTarget, ResolvedStopBand,
    StopAttenuation, StopBand, fir_filter_length, length_factor,
};
pub use stream::{
    FirApplyOptions, FirFftLength, FirPadding, StreamFir, fir_segment, fir_segment_with,
    fir_stream, next_fast_len,
};
