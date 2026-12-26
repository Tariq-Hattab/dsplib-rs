// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Direct comparisons with YASA 0.6.5 on a spectrum with gaps between bands.

use dsplib_spectrum::{FrequencyBand, band_power};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    frequencies: Vec<f64>,
    power: Vec<f64>,
    bands: Vec<FrequencyBand>,
    absolute: Vec<f64>,
    relative: Vec<f64>,
    total: f64,
    resolution_hz: f64,
}

fn reference() -> Reference {
    serde_json::from_str(include_str!("data/band_power_reference.json")).unwrap()
}

#[test]
fn powers_and_total_match_yasa() {
    let r = reference();
    for (relative, expected) in [(false, r.absolute), (true, r.relative)] {
        let result = band_power(&r.frequencies, &r.power, &r.bands, relative).unwrap();
        assert_eq!(result.total.to_bits(), r.total.to_bits());
        assert_eq!(result.resolution_hz.to_bits(), r.resolution_hz.to_bits());
        assert_eq!(result.bands, expected);
    }
}

#[test]
fn a_flat_zero_spectrum_has_no_relative_power() {
    let mut r = reference();
    r.power.fill(0.0);
    let result = band_power(&r.frequencies, &r.power, &r.bands, true).unwrap();
    assert!(result.bands.iter().all(|value| value.is_nan()));
}

#[test]
fn invalid_bands_and_frequency_grids_are_rejected() {
    let r = reference();
    let check = |f: &[f64], bands: &[FrequencyBand]| band_power(f, &r.power, bands, false);
    assert!(check(&r.frequencies, &[]).is_err());
    assert!(check(&r.frequencies[1..], &r.bands).is_err());
    assert!(check(&r.frequencies, &r.bands[3..]).is_err());
    for value in [f64::NAN, f64::INFINITY, 0.5, 0.4, 1.1] {
        let mut frequencies = r.frequencies.clone();
        frequencies[2] = value;
        assert!(check(&frequencies, &r.bands).is_err());
    }
    for value in [f64::NAN, 6.5, 5.75] {
        let mut bands = r.bands.clone();
        bands[0].low_hz = value;
        assert!(check(&r.frequencies, &bands).is_err());
    }
}
