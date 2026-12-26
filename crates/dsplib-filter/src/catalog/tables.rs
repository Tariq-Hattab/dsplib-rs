// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The tables of the methods of each step, and the trait that gives a method its entry.

use serde::de::DeserializeOwned;

use super::MethodFacts;
use super::methods::{
    BesselMethod, ButterworthMethod, Chebyshev1Method, Chebyshev2Method, CoefficientsMethod,
    EllipticMethod, EquirippleMethod, FrequencySamplingMethod, LeastSquaresMethod, MedianMethod,
    MovingAverageMethod, SavitzkyGolayMethod, WindowBasedMethod,
};

/// With the `schemars` feature, each settings type must implement `schemars::JsonSchema`.
#[cfg(feature = "schemars")]
pub trait Described: schemars::JsonSchema {}
#[cfg(feature = "schemars")]
impl<T: schemars::JsonSchema> Described for T {}

/// Without the `schemars` feature, the catalog accepts any settings type.
#[cfg(not(feature = "schemars"))]
pub trait Described {}
#[cfg(not(feature = "schemars"))]
impl<T> Described for T {}

/// A method of a step: the type is the method's settings, and [`Self::FACTS`]
/// fills its catalog entry.
pub trait CatalogMethod: DeserializeOwned + Described {
    /// What the method can do.
    const FACTS: MethodFacts;
}

/// One method in a catalog table. [`entry`] makes it.
#[derive(Clone, Copy)]
pub struct Entry {
    pub(super) facts: MethodFacts,
    /// The JSON Schema of the method's settings.
    #[cfg(feature = "schemars")]
    pub(super) schema: fn(&mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema,
}

impl Entry {
    /// What the method can do.
    #[must_use]
    pub const fn facts(&self) -> &MethodFacts {
        &self.facts
    }
}

/// Makes the catalog table entry of the method `T`.
#[must_use]
pub const fn entry<T: CatalogMethod>() -> Entry {
    Entry {
        facts: T::FACTS,
        #[cfg(feature = "schemars")]
        schema: T::json_schema,
    }
}

/// The methods of the `filter` step, in catalog order.
pub const FILTER_METHODS: &[Entry] = &[
    entry::<WindowBasedMethod>(),
    entry::<FrequencySamplingMethod>(),
    entry::<EquirippleMethod>(),
    entry::<LeastSquaresMethod>(),
    entry::<ButterworthMethod>(),
    entry::<Chebyshev1Method>(),
    entry::<Chebyshev2Method>(),
    entry::<EllipticMethod>(),
    entry::<BesselMethod>(),
    entry::<CoefficientsMethod>(),
];

/// The methods of the `smooth` step, in catalog order.
pub const SMOOTH_METHODS: &[Entry] = &[
    entry::<MovingAverageMethod>(),
    entry::<SavitzkyGolayMethod>(),
    entry::<MedianMethod>(),
];
