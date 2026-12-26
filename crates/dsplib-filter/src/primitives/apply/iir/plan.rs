// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! What an infinite impulse response (IIR) filter run needs: the segment, the
//! second-order sections (SOS), the padding, the passes and the limits.
//! [`FilterPlan`] checks them before the run.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::Result;
use dsplib_core::invalid;
use dsplib_core::stream::SampleSource;

/// One continuous, uniformly sampled segment of one channel.
///
/// The caller must split a recording at its gaps and keep the channel's timing
/// and units. Output sample zero maps to `start_sample`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ContinuousSegment {
    /// Channel index in the source.
    pub channel: usize,
    /// Index of the segment's first sample in the source channel.
    pub start_sample: usize,
    /// Number of samples in the segment. It must be positive.
    pub sample_count: usize,
}

/// How a segment is extended at each end before filtering.
///
/// # Equivalent functions
///
/// `ReflectLimited` matches MNE's `reflect_limited`. `Symmetric`, `Zeros`,
/// `LinearRamp`, `Wrap`, `Mean`, `Median`, `Minimum` and `Maximum` match the
/// modes of NumPy's `pad`, where `Zeros` is `constant`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Padding {
    /// Point reflection about the endpoint: each mirrored sample `x` becomes
    /// `2 * endpoint - x`.
    Odd,
    /// Mirror reflection of the samples next to the endpoint.
    Even,
    /// Repeats the endpoint value.
    Constant,
    /// Point reflection about the endpoint for at most `sample_count - 1`
    /// samples, then zeros. It is the only padding that may be longer than the
    /// segment.
    ReflectLimited,
    /// Mirror reflection that repeats the endpoint.
    Symmetric,
    /// Zeros.
    Zeros,
    /// A straight line from zero at the far end of the padding to the endpoint.
    LinearRamp,
    /// The samples at the other end of the segment.
    Wrap,
    /// The mean of the whole segment.
    Mean,
    /// The median of the whole segment.
    Median,
    /// The minimum of the whole segment.
    Minimum,
    /// The maximum of the whole segment.
    Maximum,
}

impl Padding {
    /// Returns whether the padding reads samples away from its own end.
    ///
    /// A filter fed in pieces cannot build such a padding, so
    /// [`IirStream`](crate::IirStream) rejects it.
    #[must_use]
    pub fn reads_whole_segment(self) -> bool {
        matches!(
            self,
            Self::Wrap | Self::Mean | Self::Median | Self::Minimum | Self::Maximum
        )
    }
}

/// Returns the default pad length of SciPy's `sosfiltfilt` for these sections.
///
/// It is `3 * (2 * n + 1 - z)` for `n` sections. `z` is the smaller of two counts:
/// the sections with `b2 = 0` and the sections with `a2 = 0`.
#[must_use]
pub fn sosfiltfilt_pad_samples(sections: &[[f64; 6]]) -> usize {
    let zero_numerator = sections.iter().filter(|row| row[2] == 0.0).count();
    let zero_denominator = sections.iter().filter(|row| row[5] == 0.0).count();
    3 * (2 * sections.len() + 1 - zero_numerator.min(zero_denominator))
}

/// The filter state at the start of each pass.
///
/// # Equivalent functions
///
/// `SteadyState` matches SciPy's `sosfiltfilt` and MATLAB's `filtfilt`. `Rest`
/// matches SciPy's `sosfilt` and MATLAB's `filter` with no initial state.
/// `Gustafsson` matches SciPy's `filtfilt` with `method="gust"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum InitialConditions {
    /// The steady state for a constant input, scaled by the first value of
    /// the pass.
    #[default]
    SteadyState,
    /// Zero state.
    Rest,
    /// Gustafsson's states, chosen by least squares so that forward-backward
    /// equals backward-forward. They need [`Direction::ForwardBackward`] and no
    /// padding.
    Gustafsson {
        /// The number of samples at each end that set the states.
        ///
        /// It applies when the segment is longer than twice this count. `None`
        /// uses the whole segment.
        impulse_samples: Option<usize>,
    },
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2010 Stefan Klanke
// SPDX-License-Identifier: GPL-3.0-or-later
/// The order and time direction of the passes.
///
/// FieldTrip names them, in this order, `onepass`, `onepass-reverse`,
/// `twopass`, `twopass-reverse` and `twopass-average`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Direction {
    /// One causal pass forward in time.
    Forward,
    /// One pass backward in time.
    Reverse,
    /// Forward, then backward: zero phase and the magnitude squared.
    #[default]
    ForwardBackward,
    /// Backward, then forward.
    BackwardForward,
    /// The mean of forward-backward and backward-forward.
    AverageOfBothOrders,
}

impl Direction {
    /// Returns whether the filter runs once in each time direction.
    #[must_use]
    pub fn is_two_pass(self) -> bool {
        !matches!(self, Self::Forward | Self::Reverse)
    }
}
// SPDX-SnippetEnd

/// Where the intermediate and the completed output are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum StoragePolicy {
    /// Holds the intermediate and the output in memory.
    Memory,
    /// Holds them in temporary files in [`ExecutionOptions::scratch_directory`].
    ///
    /// Windows uses exclusive delete-on-close files, and Linux uses unnamed
    /// files (`O_TMPFILE`). Other platforms return an unsupported I/O error.
    Disk,
}

/// The sections of a filter and how they are applied.
///
/// Each row has `a0` exactly one and stable poles. `pad_samples = 0` disables
/// the extension and keeps the initial conditions.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FilterSpec {
    /// The cascade, one normalized `[b0, b1, b2, a0, a1, a2]` row per section.
    pub sections: Vec<[f64; 6]>,
    /// How the segment is extended at each end before filtering.
    pub padding: Padding,
    /// Number of extension samples at each end. It must be smaller than the
    /// segment length, except with [`Padding::ReflectLimited`].
    pub pad_samples: usize,
    /// Trend removed from the segment before the cascade runs. Defaults to
    /// no detrending.
    #[serde(default)]
    pub detrend: crate::Detrend,
    /// The state each pass starts from. Defaults to the steady state.
    #[serde(default)]
    pub initial_conditions: InitialConditions,
    /// The passes and their time direction. Defaults to forward-backward.
    #[serde(default)]
    pub direction: Direction,
}

/// The storage, block size and limits of one filtering run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ExecutionOptions {
    /// Where the intermediate and the output are held.
    pub storage: StoragePolicy,
    /// Samples per processing block. It must be positive.
    pub block_samples: usize,
    /// The most sections a [`FilterSpec`] may have. It must be positive.
    pub max_sections: usize,
    /// The maximum byte length of one numeric block or allocation. Each is
    /// checked alone, and sizes are never summed.
    pub max_block_bytes: u64,
    /// The directory for temporary files, which must exist for
    /// [`StoragePolicy::Disk`]. Memory storage never falls back to disk.
    pub scratch_directory: PathBuf,
    /// Limits how many matching segments share a cascade. `None` allows the widest group the
    /// processor supports.
    #[serde(default)]
    pub max_lanes: Option<usize>,
}

/// The validated geometry and storage of one filtering run.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct FilterPlan {
    /// The segment this plan filters.
    pub segment: ContinuousSegment,
    /// Samples per processing block, at most `extended_samples`.
    pub block_samples: usize,
    /// The source's window alignment, in samples.
    pub source_alignment_samples: usize,
    /// The source can add up to `source_alignment_samples - 1` samples at each end of a block to
    /// align the read. This is the maximum length after both additions.
    pub max_source_window_samples: usize,
    /// The segment length plus `pad_samples` at each end.
    pub extended_samples: usize,
    /// Where the intermediate and the output are held.
    pub storage: StoragePolicy,
}

/// Checks that every row is finite, has `a0` exactly one, and has a
/// strictly stable denominator.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when a row is not
/// finite, when its `a0` is not one, or when its denominator has a pole on
/// or outside the unit circle.
pub fn validate_sections(sections: &[[f64; 6]]) -> Result<()> {
    for row in sections {
        if !row.iter().all(|value| value.is_finite()) || row[3] != 1.0 {
            return Err(invalid("SOS coefficients must be finite with a0 = 1"));
        }
        // Jury stability conditions for `z^2 + a1 z + a2`: both roots lie
        // strictly inside the unit circle. They also exclude a pole at one,
        // which has no steady state.
        if row[5].abs() >= 1.0 || 1.0 + row[4] + row[5] <= 0.0 || 1.0 - row[4] + row[5] <= 0.0 {
            return Err(invalid("SOS denominator is not strictly stable"));
        }
    }
    Ok(())
}

/// Checks the byte length of one `f64` block and returns its value count.
#[doc(hidden)]
pub fn checked_block_values(
    samples: usize,
    channels: usize,
    max_block_bytes: u64,
    name: &str,
) -> Result<usize> {
    let values = samples
        .checked_mul(channels)
        .ok_or_else(|| invalid(format!("{name} dimensions overflow")))?;
    let bytes = values
        .checked_mul(std::mem::size_of::<f64>())
        .filter(|bytes| *bytes <= isize::MAX as usize)
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| invalid(format!("{name} byte length overflows")))?;
    if bytes > max_block_bytes {
        return Err(invalid(format!("{name} exceeds max_block_bytes")));
    }
    Ok(values)
}

impl FilterPlan {
    /// Validates the segment, the source alignment, the sections and the limits.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
    ///
    /// * `block_samples` or `max_sections` is zero, or `max_lanes` is `Some(0)`.
    /// * The segment is empty, its channel is outside the source, or its end
    ///   overflows or lies past the channel's end.
    /// * `pad_samples` is not smaller than the segment and the padding is not
    ///   [`Padding::ReflectLimited`].
    /// * `spec` has no sections or more than `max_sections`.
    /// * [`validate_sections`] rejects a section.
    /// * The source alignment is zero.
    /// * A size computation overflows, or a block is larger than
    ///   `max_block_bytes`.
    /// * [`InitialConditions::Gustafsson`] comes with padding, with a direction
    ///   other than [`Direction::ForwardBackward`], or with `impulse_samples` of
    ///   zero.
    /// * The storage is [`StoragePolicy::Disk`] and `scratch_directory` is not
    ///   an existing directory.
    ///
    /// Returns the error of the source when it cannot report the channel's
    /// sample count.
    pub fn new<S: SampleSource + ?Sized>(
        source: &S,
        segment: ContinuousSegment,
        spec: &FilterSpec,
        options: &ExecutionOptions,
    ) -> Result<Self> {
        if options.block_samples == 0 || options.max_sections == 0 {
            return Err(invalid("block_samples and max_sections must be positive"));
        }
        // A lane limit of zero would silently become one, so it is an error.
        if options.max_lanes == Some(0) {
            return Err(invalid("max_lanes must be positive when it is set"));
        }
        if segment.sample_count == 0 || segment.channel >= source.channel_count() {
            return Err(invalid("empty segment or channel outside source"));
        }
        let end = segment
            .start_sample
            .checked_add(segment.sample_count)
            .ok_or_else(|| invalid("segment end overflows"))?;
        if end > source.channel_sample_count(segment.channel)? {
            return Err(invalid("segment extends beyond channel"));
        }
        if spec.pad_samples >= segment.sample_count
            && !matches!(spec.padding, Padding::ReflectLimited)
        {
            return Err(invalid("pad_samples must be smaller than segment length"));
        }
        if spec.sections.is_empty() || spec.sections.len() > options.max_sections {
            return Err(invalid("section count is empty or exceeds max_sections"));
        }
        validate_sections(&spec.sections)?;
        let extended_samples = spec
            .pad_samples
            .checked_mul(2)
            .and_then(|pad| segment.sample_count.checked_add(pad))
            .ok_or_else(|| invalid("padded segment length overflows"))?;
        let block_samples = options.block_samples.min(extended_samples);
        let alignment = source.window_alignment();
        if alignment == 0 {
            return Err(invalid("source alignment must be positive"));
        }
        let max_source_window_samples = alignment
            .checked_sub(1)
            .and_then(|extra| extra.checked_mul(2))
            .and_then(|extra| block_samples.checked_add(extra))
            .ok_or_else(|| invalid("aligned window bound overflows"))?;
        checked_block_values(
            spec.sections.len(),
            6,
            options.max_block_bytes,
            "SOS coefficients",
        )?;
        if let InitialConditions::Gustafsson { impulse_samples } = spec.initial_conditions {
            if spec.direction != Direction::ForwardBackward || spec.pad_samples != 0 {
                return Err(invalid(
                    "Gustafsson initial conditions need forward-backward filtering and no padding",
                ));
            }
            if impulse_samples == Some(0) {
                return Err(invalid("impulse_samples must be positive when it is set"));
            }
            let rows = correction_rows(segment.sample_count, impulse_samples);
            checked_block_values(
                rows,
                4 * spec.sections.len(),
                options.max_block_bytes,
                "Gustafsson matrix",
            )?;
        }
        let plan = Self {
            segment,
            block_samples,
            source_alignment_samples: alignment,
            max_source_window_samples,
            extended_samples,
            storage: options.storage,
        };
        plan.validate_blocks(1, spec, options)?;
        Ok(plan)
    }

    /// Checks the size of each block that a bundle of `lanes` segments shares.
    pub(crate) fn validate_blocks(
        &self,
        lanes: usize,
        spec: &FilterSpec,
        options: &ExecutionOptions,
    ) -> Result<()> {
        checked_block_values(
            self.max_source_window_samples,
            lanes,
            options.max_block_bytes,
            "decoded source window",
        )?;
        checked_block_values(
            self.block_samples,
            lanes,
            options.max_block_bytes,
            "processing block",
        )?;
        let states = spec
            .sections
            .len()
            .checked_mul(2)
            .ok_or_else(|| invalid("SOS state dimensions overflow"))?;
        checked_block_values(states, lanes, options.max_block_bytes, "SOS state")?;
        // The file length must fit too, for either storage.
        u64::try_from(self.extended_samples)
            .ok()
            .and_then(|values| values.checked_mul(8))
            .ok_or_else(|| invalid("intermediate extent byte length overflows"))?;
        match self.storage {
            StoragePolicy::Memory => {
                // Each channel's padded intermediate becomes its result in place.
                checked_block_values(
                    self.extended_samples,
                    1,
                    options.max_block_bytes,
                    "memory intermediate",
                )?;
            }
            StoragePolicy::Disk if !options.scratch_directory.is_dir() => {
                return Err(invalid(
                    "disk storage requires an existing scratch directory",
                ));
            }
            StoragePolicy::Disk => {}
        }
        Ok(())
    }
}

/// Returns the length of Gustafsson's correction at each end. It is
/// `impulse_samples` when the segment is longer than twice that count, and the
/// whole segment otherwise.
pub(crate) fn correction_rows(samples: usize, impulse_samples: Option<usize>) -> usize {
    match impulse_samples {
        Some(rows) if samples > rows.saturating_mul(2) => rows,
        _ => samples,
    }
}
