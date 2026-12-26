// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The options and the fit of an independent component analysis (ICA).

use faer::Mat;
use serde::{Deserialize, Serialize};

use super::fastica::fastica;
use super::infomax::infomax;
use super::orthogonalization::all_finite;
use super::picard::{Density, picard};
use super::whitening::{pca_whitening, prepare};
use super::{
    FastIcaSettings, FastIcaWhitening, IcaDecomposition, IcaFit, IcaMethod, InfomaxConvention,
    InfomaxSettings, PicardSettings, WhitenSolver,
};
use crate::{DspError, Planar, Result};
use dsplib_core::invalid;
use dsplib_utils::random::SeededRng;

/// Where the iterative methods start.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum IcaStart {
    /// A random rotation from the seed for FastICA and Picard. Infomax starts from
    /// the identity.
    Random,
    /// The identity, so the first sources are the whitened data.
    Identity,
    /// A `components × components` row-major start on the whitened data.
    Unmixing(Vec<f64>),
}

/// Which sign the PCA whitening of FastICA and Picard gives each principal
/// direction. An SVD leaves the sign open. The sign sets the start of the
/// iteration, so it changes the fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum WhiteningSign {
    /// The first channel's entry is positive. This is the default for FastICA.
    FirstChannel,
    /// The entry of largest magnitude in each whitening row is positive, read on
    /// the channels. This is the default for Picard.
    LargestEntry,
}

/// Settings for [`ica`]. A `None` field takes the method's default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct IcaOptions {
    /// The algorithm.
    pub method: IcaMethod,
    /// The components kept after PCA. `None` keeps one per channel.
    pub components: Option<usize>,
    /// The most passes through the data for Infomax, or iterations for the other
    /// methods. `None` takes 512 for [`InfomaxConvention::Sphered`], 200 for
    /// [`InfomaxConvention::Unsphered`], 200 for FastICA and 500 for Picard.
    pub max_iterations: Option<usize>,
    /// The stopping tolerance. `None` takes 1e-4 for FastICA and 1e-7 for Picard. It
    /// takes 1e-12 for [`InfomaxConvention::Unsphered`]. For
    /// [`InfomaxConvention::Sphered`] it takes 1e-6, or 1e-7 above 32 components.
    pub tolerance: Option<f64>,
    /// Where the iterative methods start.
    pub start: IcaStart,
    /// The seed for the random start and the random sample order. The same seed
    /// gives the same fit.
    pub seed: u64,
    /// The sign of each principal direction in the PCA whitening. `None` takes
    /// [`WhiteningSign::FirstChannel`] for FastICA and
    /// [`WhiteningSign::LargestEntry`] for Picard.
    #[serde(default)]
    pub whitening_sign: Option<WhiteningSign>,
    /// Settings only FastICA reads.
    #[serde(default)]
    pub fastica: FastIcaSettings,
    /// Settings only Picard reads.
    #[serde(default)]
    pub picard: PicardSettings,
    /// Settings only Infomax reads.
    #[serde(default)]
    pub infomax: InfomaxSettings,
}

impl IcaOptions {
    /// Keeps every component and uses the method's iteration limit and tolerance. With seed 0,
    /// FastICA and Picard start from a random rotation. Infomax starts from the identity.
    pub fn new(method: IcaMethod) -> Self {
        Self {
            method,
            components: None,
            max_iterations: None,
            tolerance: None,
            start: IcaStart::Random,
            seed: 0,
            whitening_sign: None,
            fastica: FastIcaSettings::default(),
            picard: PicardSettings::default(),
            infomax: InfomaxSettings::default(),
        }
    }
}

/// The weights, the iteration count, whether the fit converged and the signs.
pub(super) type Trained = (Mat<f64>, usize, bool, Option<Vec<f64>>);

/// Fits an ICA decomposition.
///
/// Components are sorted by the variance of their back-projection, largest
/// first. Use [`ica_with_picard_density`] for a custom Picard density.
///
/// # Errors
///
/// Returns the errors of [`ica_decomposition`].
pub fn ica(block: Planar<'_>, options: &IcaOptions) -> Result<IcaFit> {
    Ok(ica_decomposition(block, options)?.fit)
}

/// Fits an ICA decomposition and returns Picard's whitening with it.
///
/// Use [`ica_decomposition_with_picard_density`] for a custom Picard density.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] when:
///
/// - the block has fewer than two channels
/// - the block has no more frames than channels
/// - `options.components` is zero or above the channel count
/// - `options.components` differs from the channel count without whitening
/// - the reduced data are rank deficient
/// - the start matrix has the wrong size or a non-finite value
/// - a method setting is out of range
/// - an Infomax block has fewer than two samples or more samples than the data
///
/// Returns [`DspError::NonFinite`] for a NaN or infinity in the data, Gram matrix,
/// eigendecomposition, whitening singular values, Picard iteration or unmixing matrix.
///
/// Returns [`DspError::Kernel`] if a matrix decomposition fails or Infomax cannot restart
/// with a lower learning rate above its minimum.
pub fn ica_decomposition(block: Planar<'_>, options: &IcaOptions) -> Result<IcaDecomposition> {
    decompose(block, options, None)
}

/// A scalar source density for [`ica_with_picard_density`].
///
/// Picard uses `L = -ln(p)` for the line search, `L'` for the gradient
/// and `L''` for curvature. The FastICA start also uses both derivatives.
///
/// # Limits
///
/// All components share one density. Calls can run in parallel and in any
/// order. Return finite, deterministic values even for trial steps.
///
/// The solver checks finiteness. The derivatives must agree with the
/// supplied loss. Extended Picard can use either sign of the score.
pub trait PicardSourceDensity: Sync {
    /// Returns `L(sample)` up to an additive constant.
    fn negative_log_density(&self, sample: f64) -> f64;

    /// Returns `(L'(sample), L''(sample))`, like python-picard's `score_and_der`.
    fn score(&self, sample: f64) -> (f64, f64);
}

/// Fits Picard with a user-supplied density.
///
/// Choose [`IcaMethod::Picard`] to set `ortho` and `extended`. The supplied
/// density replaces the built-in choice for this call.
///
/// # Limits
///
/// Keep density parameters on the density itself. Serializing [`IcaOptions`]
/// saves only the built-in choice. Pass the custom density again when refitting.
///
/// When extended Picard changes signs on the first step, the custom line
/// search recomputes the initial loss with those signs. Built-in densities
/// keep the initial loss from python-picard 0.8.2.
///
/// # Errors
///
/// Returns the errors of [`ica_decomposition_with_picard_density`].
///
/// # Examples
///
/// A smooth approximation to the absolute value has a bounded score.
///
/// ```
/// use dsplib_decomposition::{
///     IcaMethod, IcaOptions, IcaStart, PicardDensity, PicardSourceDensity,
///     Planar, ica_with_picard_density,
/// };
///
/// struct Smooth;
/// impl PicardSourceDensity for Smooth {
///     fn negative_log_density(&self, x: f64) -> f64 {
///         x.hypot(1.0)
///     }
///     fn score(&self, x: f64) -> (f64, f64) {
///         let h = x.hypot(1.0);
///         (x / h, h.recip().powi(3))
///     }
/// }
///
/// let samples = [1., -1., 3., 2., 4., -2., 8., 0., 1., -2., -1., -3.,
///                4., 2., 0., -3., 4., 1., -1., 3., 0., -1., 1., 2.];
/// let mut options = IcaOptions::new(IcaMethod::picard(PicardDensity::Tanh, false));
/// options.start = IcaStart::Identity;
/// let fit = ica_with_picard_density(Planar::new(&samples, 2)?, &options, &Smooth)?;
/// assert!(fit.converged);
/// assert_eq!(fit.components, 2);
/// # Ok::<(), dsplib_decomposition::DspError>(())
/// ```
pub fn ica_with_picard_density(
    block: Planar<'_>,
    options: &IcaOptions,
    density: &dyn PicardSourceDensity,
) -> Result<IcaFit> {
    Ok(ica_decomposition_with_picard_density(block, options, density)?.fit)
}

/// Fits [`ica_with_picard_density`] and returns the PCA whitening matrix
/// alongside the fit. Without whitening the matrix is `None`.
///
/// # Errors
///
/// Returns [`DspError::Invalid`] for methods other than Picard or if
/// `options.picard.alpha` is set, and [`DspError::NonFinite`] for a
/// non-finite density result. Also returns the errors of [`ica_decomposition`].
pub fn ica_decomposition_with_picard_density(
    block: Planar<'_>,
    options: &IcaOptions,
    density: &dyn PicardSourceDensity,
) -> Result<IcaDecomposition> {
    if !matches!(options.method, IcaMethod::Picard { .. }) {
        return Err(invalid(
            "a custom Picard density requires the Picard method",
        ));
    }
    if options.picard.alpha.is_some() {
        return Err(invalid(
            "set alpha on the custom density instead of Picard settings",
        ));
    }
    decompose(block, options, Some(density))
}

fn decompose(
    block: Planar<'_>,
    options: &IcaOptions,
    custom: Option<&dyn PicardSourceDensity>,
) -> Result<IcaDecomposition> {
    let rows: Vec<&[f64]> = block.rows().collect();
    let channels = rows.as_slice();
    let count = channels.len();
    let (center, whitened) = match options.method {
        IcaMethod::Infomax { .. } => (
            options.infomax.convention == InfomaxConvention::Sphered,
            true,
        ),
        IcaMethod::FastIca { whitening, .. } => {
            let whitened = whitening != FastIcaWhitening::Prewhitened;
            (whitened, whitened)
        }
        IcaMethod::Picard { .. } => (options.picard.centering, options.picard.whiten),
    };
    if !whitened && options.components.is_some_and(|k| k != count) {
        return Err(invalid(
            "without whitening every channel is a component. Leave components unset",
        ));
    }
    let prepared = prepare(channels, options.components, center)?;
    let k = prepared.data.nrows();
    if let IcaStart::Unmixing(start) = &options.start
        && (start.len() != k * k || start.iter().any(|v| !v.is_finite()))
    {
        return Err(invalid(
            "the start unmixing must hold components × components finite values",
        ));
    }
    let mut rng = SeededRng::new(options.seed);
    let mut picard_whitening = None;
    let (weights, iterations, converged, signs) = match options.method {
        IcaMethod::Infomax { extended } => infomax(&prepared.data, extended, options, &mut rng)?,
        IcaMethod::FastIca {
            contrast,
            approach,
            whitening,
        } => {
            let (w, i, c) = fastica(
                &prepared.data,
                &prepared.projection,
                contrast,
                approach,
                whitening,
                options,
                &mut rng,
            )?;
            (w, i, c, None)
        }
        IcaMethod::Picard {
            density,
            ortho,
            extended,
        } => {
            let whitening = if whitened {
                let sign = options
                    .whitening_sign
                    .unwrap_or(WhiteningSign::LargestEntry);
                Some(pca_whitening(
                    &prepared.data,
                    &prepared.projection,
                    sign,
                    center,
                    WhitenSolver::Eigh,
                )?)
            } else {
                None
            };
            let density = match custom {
                Some(custom) => Density::Custom(custom),
                None => Density::new(density, options.picard.alpha)?,
            };
            let trained = picard(
                &prepared.data,
                whitening.as_ref(),
                density,
                ortho,
                extended,
                options,
                &mut rng,
            )?;
            picard_whitening = whitening.map(|w| {
                let on_channels = &w * &prepared.projection;
                (0..k)
                    .flat_map(|r| (0..count).map(move |c| (r, c)))
                    .map(|(r, c)| on_channels[(r, c)])
                    .collect()
            });
            trained
        }
    };
    let unmixing = &weights * &prepared.projection;
    if !all_finite(&unmixing) {
        return Err(DspError::NonFinite("ICA unmixing matrix"));
    }
    let mixing = unmixing
        .thin_svd()
        .map_err(|error| DspError::Kernel(format!("ICA mixing SVD failed: {error:?}")))?
        .pseudoinverse();
    // Order components by the variance of their back-projection, largest first.
    let length = channels[0].len();
    // A component's power is `uᵀ G u`, with its unmixing row `u` and the Gram matrix `G`.
    let powers = &unmixing * &prepared.gram;
    let variance: Vec<f64> = (0..k)
        .map(|j| {
            let map: f64 = (0..count).map(|c| mixing[(c, j)].powi(2)).sum();
            let power: f64 = (0..count).map(|c| powers[(j, c)] * unmixing[(j, c)]).sum();
            map * power / ((count * length) as f64 - 1.0)
        })
        .collect();
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| variance[b].total_cmp(&variance[a]));
    let fit = IcaFit {
        channels: count,
        components: k,
        unmixing: order
            .iter()
            .flat_map(|&j| (0..count).map(move |c| (j, c)))
            .map(|(j, c)| unmixing[(j, c)])
            .collect(),
        mixing: (0..count)
            .flat_map(|c| order.iter().map(move |&j| (c, j)))
            .map(|(c, j)| mixing[(c, j)])
            .collect(),
        mean: prepared.mean,
        iterations,
        converged,
        signs: signs.map(|s| order.iter().map(|&j| s[j]).collect()),
    };
    Ok(IcaDecomposition {
        fit,
        whitening: picard_whitening,
    })
}
