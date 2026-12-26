// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-FileCopyrightText: 2003 SciPy Developers
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause

//! The coefficients of the windows that are sums of cosines.

use std::f64::consts::PI;

use dsplib_core::invalid;

use crate::{Result, Window};

/// The coefficients of [`Window::GeneralCosine`]: one to
/// [`CosineTerms::CAPACITY`] finite values. It serializes as a list.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosineTerms {
    count: usize,
    terms: [f64; CosineTerms::CAPACITY],
}

impl CosineTerms {
    /// Maximum number of coefficients in a [`Window::GeneralCosine`] window.
    pub const CAPACITY: usize = 16;

    /// Stores the coefficients `terms`, `a_0` first.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when `terms` is
    /// empty, longer than [`CosineTerms::CAPACITY`], or holds a value that is
    /// not finite.
    pub fn new(terms: &[f64]) -> Result<Self> {
        if terms.is_empty() || terms.len() > Self::CAPACITY {
            return Err(invalid(format!(
                "a general cosine window takes 1 to {} coefficients, not {}",
                Self::CAPACITY,
                terms.len()
            )));
        }
        if !terms.iter().all(|term| term.is_finite()) {
            return Err(invalid("every cosine coefficient must be finite"));
        }
        let mut stored = [0.0; Self::CAPACITY];
        stored[..terms.len()].copy_from_slice(terms);
        Ok(Self {
            count: terms.len(),
            terms: stored,
        })
    }

    /// Returns the coefficients, `a_0` first.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.terms[..self.count]
    }
}

impl serde::Serialize for CosineTerms {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serde::Serialize::serialize(self.as_slice(), serializer)
    }
}

impl<'de> serde::Deserialize<'de> for CosineTerms {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let terms = Vec::<f64>::deserialize(deserializer)?;
        Self::new(&terms).map_err(serde::de::Error::custom)
    }
}

/// The schema of the serialized form: the coefficients as a list.
#[cfg(feature = "schemars")]
impl schemars::JsonSchema for CosineTerms {
    fn schema_name() -> String {
        "CosineTerms".to_owned()
    }

    fn json_schema(generator: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
        Vec::<f64>::json_schema(generator)
    }
}

/// Cosine-sum coefficients, `a0 - a1 cos(x) + a2 cos(2x) - a3 cos(3x) + a4 cos(4x)`.
pub(crate) const fn cosine_terms(window: &Window) -> Option<[f64; 5]> {
    Some(match window {
        Window::Hann | Window::HannWithoutZeroEnds => [0.5, 0.5, 0.0, 0.0, 0.0],
        Window::Hamming => [0.54, 0.46, 0.0, 0.0, 0.0],
        Window::GeneralHamming { alpha } => [*alpha, 1.0 - *alpha, 0.0, 0.0, 0.0],
        Window::Blackman => [0.42, 0.5, 0.08, 0.0, 0.0],
        Window::BlackmanHarris => [0.35875, 0.48829, 0.14128, 0.01168, 0.0],
        Window::Nuttall => [0.3635819, 0.4891775, 0.1365995, 0.0106411, 0.0],
        Window::FlatTop => [
            0.21557895,
            0.41663158,
            0.277263158,
            0.083578947,
            0.006947368,
        ],
        _ => return None,
    })
}

/// The value at `position` of `span` of a window with fixed coefficients.
pub(crate) fn cosine_sum(window: &Window, position: f64, span: f64) -> f64 {
    let terms = cosine_terms(window).unwrap_or([1.0, 0.0, 0.0, 0.0, 0.0]);
    let phase = 2.0 * PI * position / span;
    terms[0] - terms[1] * phase.cos() + terms[2] * (2.0 * phase).cos()
        - terms[3] * (3.0 * phase).cos()
        + terms[4] * (4.0 * phase).cos()
}

/// The window of length `m` with the coefficients `terms`.
pub(crate) fn general_cosine(m: usize, terms: &CosineTerms) -> Vec<f64> {
    let size = m as f64;
    // Place `m` equally spaced points from -pi through pi. Set the last point to pi exactly.
    let step = 2.0 * PI / (size - 1.0);
    (0..m)
        .map(|k| {
            let x = if k == m - 1 { PI } else { k as f64 * step - PI };
            terms
                .as_slice()
                .iter()
                .enumerate()
                .map(|(order, a)| a * (order as f64 * x).cos())
                .sum()
        })
        .collect()
}
