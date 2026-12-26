// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of `decomposition::ica` that use only the public API.

use dsplib_decomposition::{
    FastIcaApproach, FastIcaContrast, FastIcaWhitening, IcaFit, IcaMethod, IcaOptions,
    PicardDensity, Planar, PlanarBuf, ica,
};
use dsplib_utils::random::SeededRng;

/// Amari distance between `unmixing · mixing` and a scaled permutation (0 when perfect).
fn amari(product: &[f64], k: usize) -> f64 {
    let a: Vec<f64> = product.iter().map(|v| v.abs()).collect();
    let mut total = 0.0;
    for r in 0..k {
        let row = &a[r * k..(r + 1) * k];
        total += row.iter().sum::<f64>() / row.iter().copied().fold(0.0, f64::max) - 1.0;
    }
    for c in 0..k {
        let column: Vec<f64> = (0..k).map(|r| a[r * k + c]).collect();
        total += column.iter().sum::<f64>() / column.iter().copied().fold(0.0, f64::max) - 1.0;
    }
    total / (2.0 * k as f64 * (k as f64 - 1.0))
}

fn mixture() -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut rng = SeededRng::new(17);
    let length = 20_000;
    let sources: Vec<Vec<f64>> = vec![
        (0..length)
            .map(|t| (t as f64 * 0.013).sin().signum())
            .collect(), // sub-Gaussian square wave
        (0..length)
            .map(|_| {
                let u = rng.uniform();
                (u / (1.0 - u)).ln()
            })
            .collect(), // logistic, super-Gaussian
        (0..length).map(|_| rng.uniform() * 2.0 - 1.0).collect(), // uniform, sub-Gaussian
        (0..length)
            .map(|_| {
                let g = rng.gaussian();
                g * g * g
            })
            .collect(), // heavy tailed
    ];
    let mixing = vec![
        1.0, 0.5, -0.3, 0.2, //
        0.4, 1.0, 0.6, -0.5, //
        -0.2, 0.3, 1.0, 0.7, //
        0.6, -0.4, 0.1, 1.0,
    ];
    let channels = (0..4)
        .map(|c| {
            (0..length)
                .map(|t| (0..4).map(|s| mixing[c * 4 + s] * sources[s][t]).sum())
                .collect()
        })
        .collect();
    (channels, mixing)
}

fn check(method: IcaMethod, bound: f64) {
    let (channels, mixing) = mixture();
    let input = PlanarBuf::from_rows(&channels).unwrap();
    let fit = ica(
        input.view(),
        &IcaOptions {
            seed: 3,
            ..IcaOptions::new(method)
        },
    )
    .unwrap();
    let product: Vec<f64> = (0..4)
        .flat_map(|r| (0..4).map(move |c| (r, c)))
        .map(|(r, c)| {
            (0..4)
                .map(|j| fit.unmixing[r * 4 + j] * mixing[j * 4 + c])
                .sum()
        })
        .collect();
    let distance = amari(&product, 4);
    assert!(distance < bound, "{method:?}: Amari {distance}");
    // Removing nothing returns the channels. Removing everything leaves the mean.
    let kept = fit.remove(input.view(), &[]).unwrap();
    assert!((kept.channel(1)[100] - channels[1][100]).abs() < 1e-9);
    let emptied = fit.remove(input.view(), &[0, 1, 2, 3]).unwrap();
    assert!((emptied.channel(2)[100] - fit.mean[2]).abs() < 1e-8);
}

#[test]
fn a_wrong_channel_count_and_a_malformed_fit_are_rejected() {
    let fit = IcaFit {
        channels: 2,
        components: 2,
        unmixing: vec![1.0, 0.0, 0.0, 1.0],
        mixing: vec![1.0, 0.0, 0.0, 1.0],
        mean: vec![0.0, 0.0],
        iterations: 0,
        converged: true,
        signs: None,
    };
    let samples = vec![1.0; 8];
    let (one, two) = (
        Planar::new(&samples, 1).unwrap(),
        Planar::new(&samples, 2).unwrap(),
    );
    assert!(fit.sources(one).is_err());
    assert!(fit.remove(one, &[0]).is_err());
    assert!(fit.sources(two).is_ok());
    let truncated = IcaFit {
        unmixing: vec![1.0, 0.0, 0.0],
        ..fit
    };
    assert!(truncated.sources(two).is_err());
}

#[test]
fn extended_infomax_separates_mixed_sub_and_super_gaussian_sources() {
    check(IcaMethod::Infomax { extended: true }, 0.03);
}

#[test]
fn picard_separates_mixed_sources_in_every_variant() {
    check(
        IcaMethod::Picard {
            density: PicardDensity::Tanh,
            ortho: true,
            extended: true,
        },
        0.03,
    );
    check(
        IcaMethod::Picard {
            density: PicardDensity::Tanh,
            ortho: false,
            extended: true,
        },
        0.03,
    );
}

#[test]
fn fastica_separates_mixed_sources_with_both_approaches() {
    check(
        IcaMethod::FastIca {
            contrast: FastIcaContrast::LogCosh,
            approach: FastIcaApproach::Parallel,
            whitening: FastIcaWhitening::Pca,
        },
        0.03,
    );
    check(
        IcaMethod::FastIca {
            contrast: FastIcaContrast::Cube,
            approach: FastIcaApproach::Deflation,
            whitening: FastIcaWhitening::Pca,
        },
        0.03,
    );
}
