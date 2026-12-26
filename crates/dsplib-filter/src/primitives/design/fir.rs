// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Designs of finite impulse response (FIR) filters: window, equiripple, least squares and
//! frequency sampling.

pub(crate) mod cosine_squared;
pub(crate) mod equiripple;
pub(crate) mod frequency_sampling;
pub(crate) mod least_squares;
pub(crate) mod multiband;
pub(crate) mod window;
pub(crate) mod windowed_sinc;

pub use cosine_squared::cosine_squared_fir;
pub use equiripple::{
    EquirippleDesign, EquirippleKind, RippleBand, equiripple_length, equiripple_length_at_least,
    weights_for,
};
pub use frequency_sampling::FrequencySamplingDesign;
pub use least_squares::LeastSquaresFir;
pub use multiband::MultibandWindowedSinc;
#[doc(hidden)]
pub use window::default_fir_tap_limit;
pub use window::{
    DEFAULT_FIR_TAP_LIMIT, FirBand, FirDesign, MultiEdgeFirDesign, kaiser_atten, kaiser_length,
    kaiser_length_at_least, kaiserord,
};
pub use windowed_sinc::{
    CutoffScaledSincRecipe, CutoffScaledSincRequest, WindowedSincRecipe, WindowedSincRequest,
    WindowedSincTaper,
};
