// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The families of discrete wavelets, their filter banks and the deepest level each supports.

use serde::{Deserialize, Serialize};

use super::{biorthogonal, coiflet, daubechies, meyer, symlet};
use crate::Result;
use dsplib_core::invalid;

/// A discrete wavelet with compact support.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DwtWavelet {
    /// Daubechies `dbN`, N from 1 to 38. `db1` is the Haar wavelet.
    Daubechies(usize),
    /// Symlet `symN`, N from 2 to 20.
    Symlet(usize),
    /// Coiflet `coifN`, N from 1 to 17.
    Coiflet(usize),
    /// Biorthogonal spline `biorNr.Nd`, with reconstruction order Nr and
    /// decomposition order Nd. The pairs are 1.1, 1.3, 1.5, 2.2, 2.4, 2.6, 2.8,
    /// 3.1, 3.3, 3.5, 3.7, 3.9, 4.4, 5.5 and 6.8.
    Biorthogonal(usize, usize),
    /// Reverse biorthogonal `rbioNr.Nd`: `biorNr.Nd` with the decomposition
    /// and reconstruction filters swapped. The same pairs.
    ReverseBiorthogonal(usize, usize),
    /// The discrete Meyer wavelet `dmey`, a 62-tap approximation.
    DiscreteMeyer,
}

/// The filters stored for a wavelet.
enum Stored {
    /// The decomposition low-pass of an orthogonal wavelet.
    Low(&'static [f64]),
    /// Low-pass and high-pass filters for decomposition, then the pair for reconstruction.
    Bank([&'static [f64]; 4]),
}

/// The bank of `orders` in a biorthogonal table.
fn stored_bank(
    table: &'static [biorthogonal::BiorthogonalBank],
    orders: (usize, usize),
) -> Result<Stored> {
    table
        .iter()
        .find(|(stored, _)| *stored == orders)
        .map(|(_, bank)| Stored::Bank(*bank))
        .ok_or_else(|| invalid("no biorthogonal wavelet has these orders"))
}

impl DwtWavelet {
    fn stored(self) -> Result<Stored> {
        let (table, first, order): (&[&[f64]], usize, usize) = match self {
            Self::Daubechies(order) => (&daubechies::DAUBECHIES, 1, order),
            Self::Symlet(order) => (&symlet::SYMLETS, 2, order),
            Self::Coiflet(order) => (&coiflet::COIFLETS, 1, order),
            Self::Biorthogonal(reconstruction, decomposition) => {
                return stored_bank(&biorthogonal::BIORTHOGONAL, (reconstruction, decomposition));
            }
            Self::ReverseBiorthogonal(reconstruction, decomposition) => {
                return stored_bank(
                    &biorthogonal::REVERSE_BIORTHOGONAL,
                    (reconstruction, decomposition),
                );
            }
            Self::DiscreteMeyer => return Ok(Stored::Bank(meyer::DISCRETE_MEYER)),
        };
        order
            .checked_sub(first)
            .and_then(|index| table.get(index))
            .copied()
            .map(Stored::Low)
            .ok_or_else(|| invalid("the wavelet order is outside its family's range"))
    }

    /// The decomposition low-pass filter.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when the order is outside the
    /// family's range.
    pub fn decomposition_low(self) -> Result<&'static [f64]> {
        Ok(match self.stored()? {
            Stored::Low(low) => low,
            Stored::Bank(bank) => bank[0],
        })
    }

    /// Returns the low-pass and high-pass filters for decomposition, then
    /// the low-pass and high-pass filters for reconstruction.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when the order is outside the
    /// family's range.
    ///
    /// # Examples
    ///
    /// Use the decomposition pair to separate approximations and details.
    /// Keep the reconstruction pair for the inverse transform.
    ///
    /// ```
    /// use dsplib_wavelets::DwtWavelet;
    ///
    /// let wavelet = DwtWavelet::Daubechies(2);
    /// let [low, high, inverse_low, inverse_high] = wavelet.filter_bank()?;
    /// assert_eq!(low.as_slice(), wavelet.decomposition_low()?);
    /// assert!(high.iter().sum::<f64>().abs() < 1e-12);
    /// assert_eq!(inverse_low.len(), 4);
    /// assert_eq!(inverse_high.len(), 4);
    /// # Ok::<(), dsplib_wavelets::DspError>(())
    /// ```
    pub fn filter_bank(self) -> Result<[Vec<f64>; 4]> {
        let low = match self.stored()? {
            Stored::Bank(bank) => return Ok(bank.map(<[f64]>::to_vec)),
            Stored::Low(low) => low,
        };
        let alternate = |(index, &value): (usize, &f64)| {
            if index % 2 == 0 { value } else { -value }
        };
        let decomposition_high = low.iter().enumerate().rev().map(alternate).collect();
        let reconstruction_low = low.iter().rev().copied().collect();
        let reconstruction_high = low.iter().enumerate().map(alternate).collect();
        Ok([
            low.to_vec(),
            decomposition_high,
            reconstruction_low,
            reconstruction_high,
        ])
    }

    /// The deepest level a signal of `samples` supports: the largest `level`
    /// with `samples / (filter length - 1) >= 2^level`. Returns zero if no level fits.
    ///
    /// Matches PyWavelets' `dwt_max_level`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::DspError::Invalid`] when the order is outside the
    /// family's range.
    pub fn max_level(self, samples: usize) -> Result<usize> {
        let mut reach = self.decomposition_low()?.len() - 1;
        let mut level = 0;
        while let Some(next) = reach.checked_mul(2).filter(|next| *next <= samples) {
            reach = next;
            level += 1;
        }
        Ok(level)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orders_outside_a_family_are_rejected() {
        for wavelet in [
            DwtWavelet::Daubechies(0),
            DwtWavelet::Daubechies(39),
            DwtWavelet::Symlet(1),
            DwtWavelet::Symlet(21),
            DwtWavelet::Coiflet(18),
        ] {
            assert!(wavelet.decomposition_low().is_err(), "{wavelet:?}");
        }
    }
}
