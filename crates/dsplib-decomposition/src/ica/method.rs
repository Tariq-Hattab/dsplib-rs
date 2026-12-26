// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The methods of independent component analysis (ICA) and the settings that
//! each of them reads.

use serde::{Deserialize, Serialize};

/// The ICA algorithm and its settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case", from = "IcaMethodJson")]
#[non_exhaustive]
pub enum IcaMethod {
    /// Infomax, trained block by block. [`InfomaxConvention`] selects the details of
    /// EEGLAB's `runica` or MNE's `infomax`.
    Infomax {
        /// Whether to adapt each component to sub- or super-Gaussian sources.
        extended: bool,
    },
    /// FastICA (Hyvärinen 1999). Matches scikit-learn's `FastICA`.
    FastIca {
        /// The contrast function.
        contrast: FastIcaContrast,
        /// Parallel or deflation estimation.
        approach: FastIcaApproach,
        /// How the data are whitened first.
        #[serde(default)]
        whitening: FastIcaWhitening,
    },
    /// Picard, which maximizes the Infomax likelihood with L-BFGS steps. Matches
    /// python-picard's `picard`.
    Picard {
        /// The source density.
        density: PicardDensity,
        /// Whether to constrain the unmixing to rotations of the whitened data
        /// (Picard-O).
        ortho: bool,
        /// Whether to adapt each component to sub- or super-Gaussian sources. A
        /// missing JSON key takes the value of `ortho`.
        extended: bool,
    },
}

impl IcaMethod {
    /// Builds [`IcaMethod::Picard`] with `extended` equal to `ortho`.
    pub fn picard(density: PicardDensity, ortho: bool) -> Self {
        Self::Picard {
            density,
            ortho,
            extended: ortho,
        }
    }
}

/// [`IcaMethod`] as JSON gives it, where Picard's `extended` may be missing.
#[derive(Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
enum IcaMethodJson {
    Infomax {
        extended: bool,
    },
    FastIca {
        contrast: FastIcaContrast,
        approach: FastIcaApproach,
        #[serde(default)]
        whitening: FastIcaWhitening,
    },
    Picard {
        density: PicardDensity,
        ortho: bool,
        #[serde(default)]
        extended: Option<bool>,
    },
}

impl From<IcaMethodJson> for IcaMethod {
    fn from(json: IcaMethodJson) -> Self {
        match json {
            IcaMethodJson::Infomax { extended } => Self::Infomax { extended },
            IcaMethodJson::FastIca {
                contrast,
                approach,
                whitening,
            } => Self::FastIca {
                contrast,
                approach,
                whitening,
            },
            IcaMethodJson::Picard {
                density,
                ortho,
                extended,
            } => Self::Picard {
                density,
                ortho,
                extended: extended.unwrap_or(ortho),
            },
        }
    }
}

/// The FastICA contrast function `G`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FastIcaContrast {
    /// `G(u) = log cosh(α u) / α`, with [`FastIcaSettings::alpha`] as `α`.
    LogCosh,
    /// `G(u) = -exp(-u²/2)`.
    Gaussian,
    /// `G(u) = u⁴/4`.
    Cube,
}

/// How FastICA estimates the components.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FastIcaApproach {
    /// All components at once, with symmetric decorrelation after each
    /// iteration.
    Parallel,
    /// One component at a time, each kept orthogonal to the ones before it.
    Deflation,
}

/// How FastICA whitens the data before it rotates them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FastIcaWhitening {
    /// Whitening by principal component analysis (PCA). Each component is then
    /// scaled to unit variance.
    #[default]
    Pca,
    /// The symmetric whitening `C^{-1/2}`, with the covariance `C` over `n - 1`.
    Symmetric,
    /// PCA whitening without the unit-variance scaling.
    ArbitraryVariance,
    /// The data are taken as white. They are neither centered nor whitened.
    Prewhitened,
}

/// How the PCA whitening of FastICA finds the principal directions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum WhitenSolver {
    /// The eigendecomposition of the scatter matrix.
    #[default]
    Eigh,
    /// The singular value decomposition of the centered data.
    Svd,
}

/// FastICA settings beyond the method's contrast, approach and whitening.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FastIcaSettings {
    /// The scale `α` of [`FastIcaContrast::LogCosh`], from 1 to 2. The default is 1.
    #[serde(default = "one")]
    pub alpha: f64,
    /// How the PCA whitening finds the principal directions.
    #[serde(default)]
    pub whiten_solver: WhitenSolver,
}

impl Default for FastIcaSettings {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            whiten_solver: WhitenSolver::Eigh,
        }
    }
}

/// Picard's built-in source densities.
///
/// To supply a different density, implement [`crate::PicardSourceDensity`]
/// and pass it to [`crate::ica_with_picard_density`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PicardDensity {
    /// `|y| + log(1 + exp(-2α|y|))/α`. The default `α` is 1.
    Tanh,
    /// `-exp(-α y²/2)/α`. The default `α` is 0.1.
    Exp,
    /// `y⁴/4`.
    Cube,
}

/// Picard settings beyond the method's density, `ortho` and `extended`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PicardSettings {
    /// The density's `alpha`. `None` takes 1 for tanh and 0.1 for exp. Cube
    /// has none.
    #[serde(default)]
    pub alpha: Option<f64>,
    /// Whether to whiten by PCA first. Without whitening, the data must be white.
    #[serde(default = "yes")]
    pub whiten: bool,
    /// Whether to subtract each channel's mean first.
    #[serde(default = "yes")]
    pub centering: bool,
    /// The number of past steps that the limited-memory
    /// Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) update keeps. The default is 7.
    #[serde(default = "picard_memory")]
    pub memory: usize,
    /// Maximum number of steps in the backtracking line search. The default is 10.
    #[serde(default = "picard_line_search_tries")]
    pub line_search_tries: usize,
    /// Lower bound on the eigenvalues of the Hessian approximation. The default is 0.01.
    #[serde(default = "picard_lambda_min")]
    pub lambda_min: f64,
    /// The FastICA iterations run before Picard. `None` runs none.
    #[serde(default)]
    pub fastica_iterations: Option<usize>,
    /// Maximum number of steps along the gradient when the L-BFGS line search fails. The default
    /// is 10.
    #[serde(default = "picard_line_search_tries")]
    pub fallback_line_search_tries: usize,
    /// The matrix exponential of Picard with `ortho` halves its argument until the
    /// largest absolute row sum is at most this value. The default is 0.5.
    #[serde(default = "picard_expm_norm")]
    pub expm_norm: f64,
    /// The Taylor terms of that matrix exponential. The default is 20.
    #[serde(default = "picard_expm_terms")]
    pub expm_terms: usize,
}

impl Default for PicardSettings {
    fn default() -> Self {
        Self {
            alpha: None,
            whiten: true,
            centering: true,
            memory: picard_memory(),
            line_search_tries: picard_line_search_tries(),
            lambda_min: picard_lambda_min(),
            fastica_iterations: None,
            fallback_line_search_tries: picard_line_search_tries(),
            expm_norm: picard_expm_norm(),
            expm_terms: picard_expm_terms(),
        }
    }
}

/// The preset of Infomax defaults and details.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InfomaxConvention {
    /// Centers and spheres the data and takes the kurtosis from raw moments.
    /// The defaults and details follow EEGLAB's `runica`.
    #[default]
    Sphered,
    /// Takes the data as given and the kurtosis from central moments. The
    /// defaults and details follow MNE's `infomax`.
    Unsphered,
}

/// Infomax settings. A `None` field takes the default of the convention.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct InfomaxSettings {
    /// The preset of defaults and details.
    #[serde(default)]
    pub convention: InfomaxConvention,
    /// The learning rate. For `k` components, `None` takes `0.00065 / ln(k)` for
    /// [`InfomaxConvention::Sphered`] and `0.01 / ln(k²)` for
    /// [`InfomaxConvention::Unsphered`].
    #[serde(default)]
    pub learning_rate: Option<f64>,
    /// The samples per training block. For `n` samples, `None` takes the smaller of
    /// `5 ln(n)` and `0.3 n`, rounded up, for [`InfomaxConvention::Sphered`]. It takes
    /// `√(n / 3)`, rounded down, for [`InfomaxConvention::Unsphered`].
    #[serde(default)]
    pub block: Option<usize>,
    /// The angle in degrees above which the learning rate anneals. The default is 60.
    #[serde(default = "infomax_anneal_degrees")]
    pub anneal_degrees: f64,
    /// Multiplier for the learning rate at each annealing step. `None` uses 0.98 for extended
    /// Infomax with [`InfomaxConvention::Sphered`] and 0.9 otherwise.
    #[serde(default)]
    pub anneal_step: Option<f64>,
    /// Extended Infomax: the number of components that start sub-Gaussian. The
    /// default is 1.
    #[serde(default = "one_count")]
    pub subgaussian: usize,
    /// Extended Infomax: the samples of each kurtosis estimate. The default is 6000.
    #[serde(default = "infomax_kurtosis_size")]
    pub kurtosis_size: usize,
    /// Extended Infomax: the blocks between kurtosis estimates. The default is 1.
    /// Zero or below keeps the starting signs.
    #[serde(default = "one_blocks")]
    pub ext_blocks: i64,
    /// The squared weight change of a pass above which the learning rate is cut.
    /// `None` takes 1e9 for [`InfomaxConvention::Sphered`] and 1e4 for
    /// [`InfomaxConvention::Unsphered`].
    #[serde(default)]
    pub blowup: Option<f64>,
    /// The factor of that cut. `None` takes 0.8 for [`InfomaxConvention::Sphered`]
    /// and 0.5 for [`InfomaxConvention::Unsphered`].
    #[serde(default)]
    pub blowup_factor: Option<f64>,
    /// The fit stops after more than this many passes in a row at or below `anneal_degrees`.
    /// `None` takes 20 for [`InfomaxConvention::Unsphered`] and no limit for
    /// [`InfomaxConvention::Sphered`]. A limit at or above the pass limit has no effect.
    #[serde(default)]
    pub small_angle_limit: Option<usize>,
    /// Whether to train a bias for each component.
    #[serde(default = "yes")]
    pub bias: bool,
    /// Whether to draw from [`MersenneTwister`](crate::MersenneTwister), the generator
    /// of NumPy's `RandomState`. The sample order of each pass then comes from sorted
    /// uniform draws, as in MNE's `infomax`. The seed must fit in 32 bits.
    #[serde(default)]
    pub mersenne_twister: bool,
    /// The largest weight magnitude before the fit restarts with a lower
    /// learning rate. The default is 1e8.
    #[serde(default = "infomax_max_weight")]
    pub max_weight: f64,
    /// The factor of the learning rate at each restart. The default is 0.9.
    #[serde(default = "infomax_restart_factor")]
    pub restart_factor: f64,
    /// The learning rate at or below which a restart returns an error. `None`
    /// takes 1e-6 for [`InfomaxConvention::Sphered`] and 1e-10 for
    /// [`InfomaxConvention::Unsphered`].
    #[serde(default)]
    pub min_learning_rate: Option<f64>,
    /// Extended Infomax: the value added to the kurtosis before its sign is taken.
    /// The default is 0.02.
    #[serde(default = "infomax_sign_bias")]
    pub sign_bias: f64,
    /// Extended Infomax: the weight of the previous kurtosis estimate. The default
    /// is 0.5.
    #[serde(default = "infomax_ext_momentum")]
    pub ext_momentum: f64,
    /// Extended Infomax increases `ext_blocks` after this many consecutive sign estimates agree
    /// with the preceding estimate. The default is 25.
    #[serde(default = "infomax_sign_count_threshold")]
    pub sign_count_threshold: usize,
    /// Extended Infomax multiplies `ext_blocks` by this factor. The default is 2.
    #[serde(default = "infomax_sign_count_step")]
    pub sign_count_step: f64,
}

impl Default for InfomaxSettings {
    fn default() -> Self {
        Self {
            convention: InfomaxConvention::Sphered,
            learning_rate: None,
            block: None,
            anneal_degrees: infomax_anneal_degrees(),
            anneal_step: None,
            subgaussian: one_count(),
            kurtosis_size: infomax_kurtosis_size(),
            ext_blocks: one_blocks(),
            blowup: None,
            blowup_factor: None,
            small_angle_limit: None,
            bias: true,
            mersenne_twister: false,
            max_weight: infomax_max_weight(),
            restart_factor: infomax_restart_factor(),
            min_learning_rate: None,
            sign_bias: infomax_sign_bias(),
            ext_momentum: infomax_ext_momentum(),
            sign_count_threshold: infomax_sign_count_threshold(),
            sign_count_step: infomax_sign_count_step(),
        }
    }
}

fn picard_expm_norm() -> f64 {
    0.5
}

fn picard_expm_terms() -> usize {
    20
}

fn infomax_max_weight() -> f64 {
    1e8
}

fn infomax_restart_factor() -> f64 {
    0.9
}

fn infomax_sign_bias() -> f64 {
    0.02
}

fn infomax_ext_momentum() -> f64 {
    0.5
}

fn infomax_sign_count_threshold() -> usize {
    25
}

fn infomax_sign_count_step() -> f64 {
    2.0
}

fn one() -> f64 {
    1.0
}

fn yes() -> bool {
    true
}

fn picard_memory() -> usize {
    7
}

fn picard_line_search_tries() -> usize {
    10
}

fn picard_lambda_min() -> f64 {
    0.01
}

fn infomax_anneal_degrees() -> f64 {
    60.0
}

fn one_count() -> usize {
    1
}

fn infomax_kurtosis_size() -> usize {
    6000
}

fn one_blocks() -> i64 {
    1
}
