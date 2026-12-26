// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Designs of infinite impulse response (IIR) filters, their conversions and responses.
//!
//! [`IirDesign`] takes hertz and returns second-order sections `[b0, b1, b2, 1, a1, a2]`.
//! The functions with SciPy's names match `scipy.signal`.

#[doc(inline)]
pub use dsplib_filter::bessel::{BesselNorm, bessel, bessel_prototype};
#[doc(inline)]
pub use dsplib_filter::butterworth::{butter, butterworth_prototype};
#[doc(inline)]
pub use dsplib_filter::chebyshev::{cheby1, cheby2, chebyshev_i_prototype, chebyshev_ii_prototype};
#[doc(inline)]
pub use dsplib_filter::comb::{CombKind, comb, iircomb};
#[doc(inline)]
pub use dsplib_filter::elliptic::{ellip, elliptic_prototype};
#[doc(inline)]
pub use dsplib_filter::notch::notch;
#[doc(inline)]
pub use dsplib_filter::peak::peak;
#[doc(inline)]
pub use dsplib_filter::primitives::design::iir::{
    Band, BandType, Domain, Family, IirCoefficients, IirDesign, IirOutput, bilinear, bilinear_zpk,
    iirfilter, lp2bp, lp2bp_zpk, lp2bs, lp2bs_zpk, lp2hp, lp2hp_zpk, lp2lp, lp2lp_zpk,
};
#[doc(inline)]
pub use dsplib_filter::primitives::design::order;
#[doc(inline)]
pub use dsplib_filter::primitives::design::order::{
    FamilyKind, OrderEstimate, SelectOptions, Selection, Specification, estimate_order,
    estimate_order_analog, iirdesign, select, select_with,
};
#[doc(inline)]
pub use dsplib_filter::primitives::design::representation::{
    Pairing, Zpk, sos2tf, sos2zpk, tf2sos, tf2zpk, zpk2sos, zpk2tf,
};
#[doc(inline)]
pub use dsplib_filter::primitives::design::response::{
    FrequencyGrid, FrequencyResponse, GroupDelay, freqs, freqs_zpk, freqz, freqz_zpk, group_delay,
    group_delay_samples, magnitude_db, magnitude_response, sosfreqz,
};
