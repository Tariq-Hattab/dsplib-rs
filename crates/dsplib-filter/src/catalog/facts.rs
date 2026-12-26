// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The facts a catalog entry states about a method: its step, structure, impulse
//! response, filter types, phases and signal checks.

use serde::Serialize;

use super::request::{FilterType, Phase};

/// The step a method belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum Step {
    /// General band shaping: the filter types.
    Filter,
    /// Removes power line noise and other noise at fixed frequencies.
    LineNoise,
    /// Smoothing.
    Smooth,
}

/// Whether a method's impulse response ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum ImpulseResponse {
    /// It ends: a finite impulse response (FIR) filter.
    Finite,
    /// It decays without end: an infinite impulse response (IIR) filter.
    Infinite,
    /// The method isn't a linear time-invariant filter and has none.
    None,
}

/// How a method's filter is computed, in the terms of Oppenheim and Schafer,
/// "Structures for Discrete-Time Systems".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum Structure {
    /// The taps, convolved with the signal.
    DirectForm,
    /// Second-order sections in series.
    CascadeForm,
    /// No filter structure, such as a running median.
    None,
}

/// Describes how to combine two consecutive filters of the same kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum Cascade {
    /// Convolve the two sets of taps to get one filter.
    ConvolveCoefficients,
    /// Append the second filter's sections to the first filter's sections.
    AppendSections,
    /// Apply each filter separately.
    None,
}

/// How many extra samples a method needs at each boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum ImpulseResponseLength {
    /// The filter order equals the number of taps minus one.
    FilterOrder,
    /// The effective length of the impulse response of a stable infinite filter, to
    /// a tolerance of 5e-5. MATLAB's `impzlength` defines it.
    Effective,
    /// Half the window, such as the window of a running median.
    HalfLength,
    /// The method reads the whole signal at once.
    WholeSignal,
}

/// One catalog fact: its value, or a reference to the same fact of a method
/// in the settings, such as the design method of a notch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(untagged)]
pub enum Fact<T> {
    /// The value itself.
    Value(T),
    /// The value of the referenced method's entry.
    Reference(Reference),
}

impl<T> Fact<T> {
    /// The fact that `pointer` refers to.
    #[must_use]
    pub const fn reference(pointer: &'static str) -> Self {
        Self::Reference(Reference { pointer })
    }
}

/// A JSON Schema `$ref`: a JSON Pointer (RFC 6901) into the method's
/// settings, such as `#/method/impulseResponse`. The key at the pointer
/// selects a method, and that method's catalog entry holds the fact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct Reference {
    /// The JSON Pointer.
    #[serde(rename = "$ref")]
    pub pointer: &'static str,
}

/// The level of a failed check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum Level {
    /// The method must not run.
    Error,
    /// The method can run, with a warning.
    Warning,
}

/// What a failed check reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct Issue {
    /// A short code that identifies the check.
    pub code: &'static str,
    /// The text that describes the failed check.
    pub message: &'static str,
    /// Whether a failure is an error or a warning.
    pub level: Level,
}

/// A condition the signal must meet before a method runs.
///
/// The expressions follow `rules.checks` in the Brain Imaging Data Structure (BIDS) schema.
/// They test signal properties such as `samplingFrequency` or `passband.lowerEdge`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct Check {
    /// The expressions that must all be true.
    pub checks: &'static [&'static str],
    /// What a failure reports.
    pub issue: Issue,
    /// The published source of the check.
    pub citation: &'static str,
}

/// Lists a method's capabilities and the checks it needs before it runs.
///
/// Some capabilities depend on the method selected in the settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "camelCase")]
pub struct MethodFacts {
    /// The step the method belongs to.
    pub step: Step,
    /// The method's key under `method`.
    pub method: &'static str,
    /// What the method does.
    pub summary: &'static str,
    /// The published sources and toolbox functions the method follows.
    pub citation: &'static str,
    /// Whether the impulse response ends.
    pub impulse_response: Fact<ImpulseResponse>,
    /// How the filter is computed.
    pub structure: Fact<Structure>,
    /// How two of these filters in a row combine into one.
    pub cascade: Fact<Cascade>,
    /// How many extra samples the method needs at each boundary.
    pub impulse_response_length: Fact<ImpulseResponseLength>,
    /// Whether the output scales and adds with the input.
    pub linear: bool,
    /// Whether a delayed input gives the same output delayed.
    pub time_invariant: bool,
    /// The filter types the method designs. Empty for a step without filter
    /// types.
    pub filter_types: &'static [FilterType],
    /// The phases the method runs with. Empty for a method without a phase.
    pub phases: &'static [Phase],
    /// Whether the method can run on a signal in pieces.
    pub streams: bool,
    /// The conditions the signal must meet before the method runs.
    pub checks: &'static [Check],
}
