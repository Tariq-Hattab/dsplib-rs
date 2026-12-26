// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! A catalog of filters and smoothers with frequencies in hertz and levels in decibels.
//!
//! [`FILTER_METHODS`] and [`SMOOTH_METHODS`] pair each [`CatalogMethod`] with its [`MethodFacts`].
//! [`FilterDefaults`] fills omitted settings.
#![cfg_attr(
    feature = "schemars",
    doc = "\n[`catalog_entries`] includes the JSON schema for each method's settings. [`filter_types`] lists the filter types, defaults and request schemas."
)]

mod facts;
mod methods;
mod request;
#[cfg(feature = "schemars")]
mod schemas;
mod tables;

pub use facts::{
    Cascade, Check, Fact, ImpulseResponse, ImpulseResponseLength, Issue, Level, MethodFacts,
    Reference, Step, Structure,
};
pub use methods::{
    BesselMethod, ButterworthMethod, Chebyshev1Method, Chebyshev2Method, CoefficientsMethod,
    EllipticMethod, EquirippleMethod, FrequencySamplingMethod, LeastSquaresMethod, MedianMethod,
    MovingAverageMethod, SavitzkyGolayMethod, WindowBasedMethod,
};
pub use request::{
    BandFilter, EdgeFilter, Filter, FilterDefaults, FilterLength, FilterMethod, FilterType,
    MultibandFilter, Padding, Phase,
};
#[cfg(feature = "schemars")]
pub use schemas::{CatalogEntry, FilterTypeEntry, catalog_entries, filter_types};
pub use tables::{CatalogMethod, Described, Entry, FILTER_METHODS, SMOOTH_METHODS, entry};
