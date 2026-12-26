// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The multilevel transform of a signal and its inverse.

use serde::{Deserialize, Serialize};

use super::single_level::{analyze, synthesize_in};
use super::{DwtMode, DwtWavelet};
use crate::Result;
use dsplib_core::invalid;

/// The coefficients of a multilevel transform.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct WaveletCoefficients {
    /// The approximation at the deepest level.
    pub approximation: Vec<f64>,
    /// The detail at each level, deepest first.
    pub details: Vec<Vec<f64>>,
}

/// Computes the multilevel transform of `signal` down to `level`.
///
/// `None` takes [`DwtWavelet::max_level`]. Level zero returns the signal as the
/// approximation. An explicit level may exceed the maximum.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the wavelet order is outside its
/// family's range, when `signal` is empty, or when a level of the reflect or
/// antireflect mode has one sample.
pub fn wavedec(
    signal: &[f64],
    wavelet: DwtWavelet,
    level: Option<usize>,
    mode: DwtMode,
) -> Result<WaveletCoefficients> {
    if signal.is_empty() {
        return Err(invalid("a wavelet transform needs at least one sample"));
    }
    let level = match level {
        Some(level) => level,
        None => wavelet.max_level(signal.len())?,
    };
    let [low, high, _, _] = wavelet.filter_bank()?;
    let mut approximation = signal.to_vec();
    let mut details = Vec::with_capacity(level);
    for _ in 0..level {
        let (next, detail) = analyze(&approximation, &low, &high, mode)?;
        approximation = next;
        details.push(detail);
    }
    details.reverse();
    Ok(WaveletCoefficients {
        approximation,
        details,
    })
}

/// Rebuilds the signal that a multilevel transform came from.
///
/// The result holds one sample more than an original signal of odd length.
/// With no detail levels the approximation is returned.
///
/// # Errors
///
/// Returns [`crate::DspError::Invalid`] when the wavelet order is outside its
/// family's range, or when the coefficient lengths do not form a transform of
/// this wavelet.
pub fn waverec(
    coefficients: &WaveletCoefficients,
    wavelet: DwtWavelet,
    mode: DwtMode,
) -> Result<Vec<f64>> {
    let [_, _, low, high] = wavelet.filter_bank()?;
    let mut signal = coefficients.approximation.clone();
    for detail in &coefficients.details {
        if signal.len() == detail.len() + 1 {
            signal.pop();
        }
        signal = synthesize_in(&signal, detail, &low, &high, mode)?;
    }
    Ok(signal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_zero_and_past_the_maximum_match_the_reference() {
        // The values are those of PyWavelets' `wavedec(x, "db4", level=3)`. The
        // maximum level of 20 samples is 1.
        let signal: Vec<f64> = (0..20)
            .map(|i| (i as f64 * 0.37).sin() + 0.01 * i as f64)
            .collect();
        let wavelet = DwtWavelet::Daubechies(4);
        assert_eq!(wavelet.max_level(20).unwrap(), 1);
        let deep = wavedec(&signal, wavelet, Some(3), DwtMode::Symmetric).unwrap();
        let expected: [&[f64]; 4] = [
            &[
                1.640931649650216,
                1.8066293882738302,
                1.744459997933747,
                1.9182336052844209,
                1.695486631895983,
                1.443856955357209,
                -1.2664312280639105,
                2.5726029956185514,
            ],
            &[
                0.39865576884376036,
                1.2810717834434013,
                -0.26055825293877105,
                -0.9112438047503773,
                1.576437175234344,
                -0.4536853452918118,
                -1.2617721761413259,
                1.5509266878825512,
            ],
            &[
                -0.16954375461257992,
                -0.47948337286556925,
                0.440190378808656,
                -0.25636905015121336,
                -0.06088312856968477,
                0.15566785157458718,
                0.1874446444550504,
                -0.3777089857003714,
                0.07082253900658082,
                0.175774805128514,
            ],
            &[
                0.01761491275452373,
                0.027424719552105712,
                -0.030346926909763462,
                -0.009192830116577844,
                -0.0067459456849103,
                -0.0007705074578296025,
                0.005607954621162854,
                0.009053103790851481,
                0.00776291039575618,
                0.002412226712150531,
                -0.01648119847795027,
                -0.02290166754143481,
                0.015356205980477416,
            ],
        ];
        let got: Vec<&[f64]> = std::iter::once(deep.approximation.as_slice())
            .chain(deep.details.iter().map(Vec::as_slice))
            .collect();
        for (level, (g, e)) in got.iter().zip(expected).enumerate() {
            assert_eq!(g.len(), e.len(), "level {level}");
            for (a, b) in g.iter().zip(e) {
                assert!((a - b).abs() < 1e-12, "level {level}: {a} vs {b}");
            }
        }
        let restored = waverec(&deep, wavelet, DwtMode::Symmetric).unwrap();
        assert_eq!(restored.len(), 20);
        assert!(
            restored
                .iter()
                .zip(&signal)
                .all(|(a, b)| (a - b).abs() < 1e-12)
        );
        let none = wavedec(&signal, wavelet, Some(0), DwtMode::Symmetric).unwrap();
        assert!(none.details.is_empty());
        assert_eq!(none.approximation, signal);
        assert_eq!(waverec(&none, wavelet, DwtMode::Symmetric).unwrap(), signal);
        assert!(wavedec(&[], wavelet, Some(1), DwtMode::Symmetric).is_err());
    }

    #[test]
    fn every_wavelet_reconstructs_its_signal() {
        let signal: Vec<f64> = (0..301)
            .map(|index| (index as f64 * 0.37).sin() + 0.01 * index as f64)
            .collect();
        for wavelet in (1..=38)
            .map(DwtWavelet::Daubechies)
            .chain((2..=20).map(DwtWavelet::Symlet))
            .chain((1..=17).map(DwtWavelet::Coiflet))
        {
            let level = wavelet.max_level(signal.len()).unwrap();
            if level == 0 {
                continue;
            }
            let coefficients = wavedec(&signal, wavelet, Some(level), DwtMode::Symmetric).unwrap();
            let restored = waverec(&coefficients, wavelet, DwtMode::Symmetric).unwrap();
            let worst = signal
                .iter()
                .zip(&restored)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(worst < 1e-9, "{wavelet:?} lost {worst}");
        }
    }
}
