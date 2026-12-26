// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Designs of infinite impulse response (IIR) filters: analog prototypes through band and
//! bilinear transforms, and fits of an impulse response.

pub(crate) mod iir_design;
pub(crate) mod iirfilter;
pub(crate) mod prototype;
pub(crate) mod rational_fit;
pub(crate) mod transform;
mod yulewalk;

pub use iir_design::{Band, Family, IirDesign};
pub use iirfilter::{BandType, Domain, IirCoefficients, IirOutput, iirfilter};
pub use rational_fit::{
    RationalFit, SteiglitzMcBrideOptions, SteiglitzMcBrideStart, prony, steiglitz_mcbride,
};
pub use transform::{
    bilinear, bilinear_zpk, lp2bp, lp2bp_zpk, lp2bs, lp2bs_zpk, lp2hp, lp2hp_zpk, lp2lp, lp2lp_zpk,
};
pub use yulewalk::yulewalk;
