// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The lowest filter order that meets a passband and stopband specification.
//!
//! [`select`] measures the response of designed cascades, order by order.
//! [`estimate_order`] and [`iirdesign`] use closed-form equations.

use std::f64::consts::{LN_10, PI};

use serde::{Deserialize, Serialize};
use spec_math::cephes64::ellpk;

use crate::Result;
use crate::bessel::BesselNorm;
use crate::primitives::design::iir::iir_design::{Band, Family, IirDesign};
use crate::primitives::design::response::magnitude_db;
use dsplib_core::invalid;

/// The limits of the search in [`select_with`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
pub struct SelectOptions {
    /// Sets the order limit for a Bessel design. For other families, a higher closed-form
    /// estimate raises the limit. The default is 24.
    pub order_ceiling: usize,
    /// Sets the number of intervals in the first sweep at each order. The default of 48 intervals
    /// gives 49 cutoff scales.
    pub sweep_steps: usize,
    /// The sweep runs from one over this scale to this scale. 16 by default.
    pub sweep_span: f64,
    /// The number of steps between the neighbors of the best scale of the
    /// sweep. 24 by default.
    pub refine_steps: usize,
    /// The most bisections of the interval that holds the passband limit. 64 by
    /// default, which reaches adjacent floating-point values.
    pub bisections: usize,
}

impl Default for SelectOptions {
    fn default() -> Self {
        Self {
            order_ceiling: 24,
            sweep_steps: 48,
            sweep_span: 16.0,
            refine_steps: 24,
            bisections: 64,
        }
    }
}

/// Which approximation family to select an order for.
///
/// This is [`Family`] without its ripple and attenuation. Those come from the
/// [`Specification`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum FamilyKind {
    /// Selects a [`Family::Butterworth`] design.
    Butterworth,
    /// Selects a [`Family::ChebyshevI`] design with `pass_ripple_db` as its ripple.
    ChebyshevI,
    /// Selects a [`Family::ChebyshevII`] design with `stop_attenuation_db` as its floor.
    #[serde(rename = "chebyshev_ii")]
    ChebyshevII,
    /// Selects a [`Family::Elliptic`] design with both decibel figures.
    Elliptic,
    /// Selects a [`Family::Bessel`] design with [`BesselNorm::Magnitude`].
    Bessel,
}

/// A passband and stopband requirement, in hertz, at any sampling rate.
///
/// # Band shape
///
/// With one edge each, the filter is a low-pass when the stopband edge is above
/// the passband edge, and a high-pass when it is below. With two edges each, it
/// is a band-pass when the stopband edges surround the passband, and a band-stop
/// when they lie inside it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Specification {
    /// The passband edge, or the two edges for a band-pass or band-stop.
    pub pass_hz: (f64, Option<f64>),
    /// The stopband edge, or the two edges for a band-pass or band-stop.
    pub stop_hz: (f64, Option<f64>),
    /// The most the passband may lose, in decibels. It must be positive.
    pub pass_ripple_db: f64,
    /// The least the stopband must lose, in decibels. It must be above
    /// `pass_ripple_db`.
    pub stop_attenuation_db: f64,
}

/// The order and the design that meet a specification.
#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    /// The lowest prototype order that meets the specification.
    pub order: usize,
    /// The design at that order, with the cutoff that the search found.
    pub design: IirDesign,
    /// The lowest response of the design at the passband edges, in decibels. A
    /// loss is negative.
    pub achieved_pass_db: f64,
    /// The highest response of the design at the stopband edges, in decibels.
    pub achieved_stop_db: f64,
}

/// The band shape that a specification describes.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Shape {
    Lowpass,
    Highpass,
    Bandpass,
    Bandstop,
}

impl Specification {
    /// Checks the specification at `sample_rate_hz` and returns its band shape.
    /// Without a rate, as for an analog filter, no edge has a Nyquist limit.
    fn validate(&self, sample_rate_hz: Option<f64>) -> Result<Shape> {
        if let Some(rate) = sample_rate_hz
            && !(rate.is_finite() && rate > 0.0)
        {
            return Err(invalid("sampling rate must be a positive frequency"));
        }
        if !(self.pass_ripple_db.is_finite() && self.pass_ripple_db > 0.0) {
            return Err(invalid("the passband allowance must be positive decibels"));
        }
        if !(self.stop_attenuation_db.is_finite() && self.stop_attenuation_db > self.pass_ripple_db)
        {
            return Err(invalid(
                "the stopband requirement must exceed the passband allowance",
            ));
        }
        let nyquist = sample_rate_hz.map_or(f64::INFINITY, |rate| rate / 2.0);
        for edge in self.edges() {
            if !(edge.is_finite() && edge > 0.0 && edge < nyquist) {
                return Err(invalid(
                    "every band edge must be finite and lie strictly between zero and the Nyquist frequency",
                ));
            }
        }
        match (self.pass_hz, self.stop_hz) {
            ((pass, None), (stop, None)) => {
                if stop > pass {
                    Ok(Shape::Lowpass)
                } else if stop < pass {
                    Ok(Shape::Highpass)
                } else {
                    Err(invalid("the passband and stopband edges must differ"))
                }
            }
            ((pass_low, Some(pass_high)), (stop_low, Some(stop_high))) => {
                if pass_low >= pass_high || stop_low >= stop_high {
                    return Err(invalid("each band's lower edge must be below its upper"));
                }
                if stop_low < pass_low && stop_high > pass_high {
                    Ok(Shape::Bandpass)
                } else if stop_low > pass_low && stop_high < pass_high {
                    Ok(Shape::Bandstop)
                } else {
                    Err(invalid(
                        "the stopband must lie either wholly inside or wholly outside the passband",
                    ))
                }
            }
            _ => Err(invalid(
                "the passband and stopband must both be single-edged or both be band-shaped",
            )),
        }
    }

    fn edges(&self) -> Vec<f64> {
        let mut edges = vec![self.pass_hz.0, self.stop_hz.0];
        edges.extend(self.pass_hz.1);
        edges.extend(self.stop_hz.1);
        edges
    }

    fn pass_edges(&self) -> Vec<f64> {
        let mut edges = vec![self.pass_hz.0];
        edges.extend(self.pass_hz.1);
        edges
    }

    fn stop_edges(&self) -> Vec<f64> {
        let mut edges = vec![self.stop_hz.0];
        edges.extend(self.stop_hz.1);
        edges
    }
}

/// Returns the band of a trial design for a shape and a frequency scale.
///
/// A scale above one widens the passband. A band-pass and a band-stop keep their
/// geometric center.
fn band_at(
    spec: &Specification,
    nyquist: f64,
    shape: Shape,
    kind: FamilyKind,
    scale: f64,
) -> Result<Band> {
    // The design frequencies of Chebyshev II are its stopband edges, so its
    // scale starts from the stopband.
    let anchored_on_stopband = kind == FamilyKind::ChebyshevII;
    let guard = |frequency: f64| -> Result<f64> {
        if !(frequency.is_finite() && frequency > 0.0 && frequency < nyquist) {
            return Err(invalid(
                "a trial band edge lies outside zero to the Nyquist frequency",
            ));
        }
        Ok(frequency)
    };
    let (low, high) = if anchored_on_stopband {
        let edges = spec.stop_edges();
        (edges[0], edges.get(1).copied())
    } else {
        let edges = spec.pass_edges();
        (edges[0], edges.get(1).copied())
    };
    // The scale moves the edges outward from their start. `place` searches scales
    // above and below one.
    let out = scale;
    Ok(match shape {
        Shape::Lowpass => Band::Lowpass {
            cutoff_hz: guard(low * out)?,
        },
        Shape::Highpass => Band::Highpass {
            cutoff_hz: guard(low / out)?,
        },
        Shape::Bandpass => {
            let high = high.ok_or_else(|| invalid("a band-pass needs two edges"))?;
            let center = (low * high).sqrt();
            Band::Bandpass {
                low_hz: guard(center / ((high / low).sqrt() * out))?,
                high_hz: guard(center * (high / low).sqrt() * out)?,
            }
        }
        Shape::Bandstop => {
            let high = high.ok_or_else(|| invalid("a band-stop needs two edges"))?;
            let center = (low * high).sqrt();
            Band::Bandstop {
                low_hz: guard(center / ((high / low).sqrt() / out))?,
                high_hz: guard(center * (high / low).sqrt() / out)?,
            }
        }
    })
}

fn family_at(kind: FamilyKind, spec: &Specification) -> Family {
    match kind {
        FamilyKind::Butterworth => Family::Butterworth,
        FamilyKind::ChebyshevI => Family::ChebyshevI {
            ripple_db: spec.pass_ripple_db,
        },
        FamilyKind::ChebyshevII => Family::ChebyshevII {
            stop_db: spec.stop_attenuation_db,
        },
        FamilyKind::Elliptic => Family::Elliptic {
            ripple_db: spec.pass_ripple_db,
            stop_db: spec.stop_attenuation_db,
        },
        FamilyKind::Bessel => Family::Bessel {
            norm: BesselNorm::Magnitude,
        },
    }
}

/// Returns the lowest response over a set of frequencies, in decibels.
fn worst(sections: &[[f64; 6]], frequencies: &[f64], rate: f64) -> Result<f64> {
    Ok(magnitude_db(sections, frequencies, rate)?
        .into_iter()
        .fold(f64::INFINITY, f64::min))
}

/// Returns the highest response over a set of frequencies, in decibels.
fn best(sections: &[[f64; 6]], frequencies: &[f64], rate: f64) -> Result<f64> {
    Ok(magnitude_db(sections, frequencies, rate)?
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max))
}

/// Designs one trial filter at `rate`. Returns the design, its sections, its
/// lowest passband response and its highest stopband response, in decibels.
fn trial(
    spec: &Specification,
    rate: f64,
    shape: Shape,
    kind: FamilyKind,
    order: usize,
    scale: f64,
) -> Option<(IirDesign, Vec<[f64; 6]>, f64, f64)> {
    let band = band_at(spec, rate / 2.0, shape, kind, scale).ok()?;
    let design = IirDesign {
        family: family_at(kind, spec),
        band,
        order,
    };
    let sections = design.sections(rate).ok()?;
    let pass = worst(&sections, &spec.pass_edges(), rate).ok()?;
    let stop = best(&sections, &spec.stop_edges(), rate).ok()?;
    Some((design, sections, pass, stop))
}

/// Finds the scale that meets the passband allowance with the deepest stopband.
/// Returns `None` when no scale meets the allowance.
///
/// It takes the best of a geometric sweep and refines it between its two neighbors.
fn place(
    spec: &Specification,
    rate: f64,
    shape: Shape,
    kind: FamilyKind,
    order: usize,
    allowance: f64,
    options: &SelectOptions,
) -> Option<f64> {
    let SelectOptions {
        sweep_steps: sweep,
        sweep_span: span,
        refine_steps: refine,
        bisections,
        ..
    } = *options;
    let at = |scale: f64| -> Option<(f64, f64)> {
        trial(spec, rate, shape, kind, order, scale)
            .filter(|result| result.2 >= allowance)
            .map(|result| (result.2, result.3))
    };
    let scale_of = |index: usize| -> f64 { span.powf(2.0 * index as f64 / sweep as f64 - 1.0) };
    let mut best: Option<(f64, f64, usize)> = None;
    for index in 0..=sweep {
        let scale = scale_of(index);
        if let Some((_, stop)) = at(scale)
            && best.is_none_or(|(_, previous, _)| stop < previous)
        {
            best = Some((scale, stop, index));
        }
    }
    let (mut scale, mut stop, index) = best?;
    // The stopband improves steadily towards the limit of the scales that meet
    // the allowance. Geometric steps between the neighbors of the best scale
    // come close to that limit.
    let low = scale_of(index.saturating_sub(1));
    let high = scale_of((index + 1).min(sweep));
    for step in 0..=refine {
        let probe = low * (high / low).powf(step as f64 / refine as f64);
        if let Some((_, candidate)) = at(probe)
            && candidate < stop
        {
            stop = candidate;
            scale = probe;
        }
    }
    // One step can still cost decibels of stopband at a high order. Bisect
    // towards each neighbor that misses the allowance until the two ends agree
    // to the last bits.
    let step = (high / low).powf(1.0 / refine as f64);
    for neighbor in [scale * step, scale / step] {
        if at(neighbor).is_some() {
            continue;
        }
        let (mut holding, mut losing) = (scale, neighbor);
        for _ in 0..bisections {
            let middle = (holding * losing).sqrt();
            if middle == holding || middle == losing {
                break;
            }
            match at(middle) {
                Some((_, candidate)) => {
                    holding = middle;
                    if candidate < stop {
                        stop = candidate;
                        scale = middle;
                    }
                }
                None => losing = middle,
            }
        }
    }
    Some(scale)
}

/// Selects the lowest order of `kind` that meets `spec` at `sample_rate_hz`, and
/// the cutoff with the deepest stopband at that order.
///
/// The search measures the response at the band edges only.
///
/// # Errors
///
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) when:
///
/// * The sampling rate or `pass_ripple_db` is not positive and finite.
/// * `stop_attenuation_db` is not finite or not above `pass_ripple_db`.
/// * An edge is not finite or not strictly between zero and Nyquist.
/// * The passband and stopband edges are equal, or a band's lower edge is not
///   below its upper one.
/// * The stopband is neither wholly inside nor wholly outside the passband.
/// * One band has one edge and the other has two.
/// * No order up to 24 meets the specification. The limit is the order of
///   [`estimate_order`] when that is larger.
/// * Every Butterworth order that could meet the specification overflows the
///   gain of the bilinear map.
pub fn select(kind: FamilyKind, spec: &Specification, sample_rate_hz: f64) -> Result<Selection> {
    select_with(kind, spec, sample_rate_hz, &SelectOptions::default())
}

/// Runs [`select`] with the limits of its search in `options`.
///
/// # Errors
///
/// Returns the errors of [`select`] with `options.order_ceiling` replacing the default of 24.
/// Returns [`DspError::Invalid`](crate::DspError::Invalid) if a count is zero or the span is
/// nonfinite or at most one.
pub fn select_with(
    kind: FamilyKind,
    spec: &Specification,
    sample_rate_hz: f64,
    options: &SelectOptions,
) -> Result<Selection> {
    let shape = spec.validate(Some(sample_rate_hz))?;
    if options.order_ceiling == 0
        || options.sweep_steps == 0
        || options.refine_steps == 0
        || options.bisections == 0
        || !(options.sweep_span.is_finite() && options.sweep_span > 1.0)
    {
        return Err(invalid(
            "the order search needs positive counts and a finite span above one",
        ));
    }
    let estimate = match kind {
        FamilyKind::Bessel => 1,
        _ => estimate_order(kind, spec, sample_rate_hz).map_or(1, |value| value.order),
    };
    let mut first = 1;
    let mut ceiling = options.order_ceiling.max(estimate);
    if kind == FamilyKind::Butterworth && matches!(shape, Shape::Lowpass | Shape::Highpass) {
        // The Butterworth edge ratio gives a lower bound. Include the adjacent
        // order to cover rounding at an integer boundary.
        first = estimate.saturating_sub(1).max(1);
        // At the normalized rate of two, each stable pole contributes a factor
        // `|4 - p| >= 4`. Beyond 512 poles their product overflows `f64`.
        ceiling = ceiling.min(f64::MAX_EXP as usize / 2);
        if first > ceiling {
            return Err(invalid(format!(
                "Butterworth order {estimate} exceeds the bilinear gain product range"
            )));
        }
    }
    let allowance = -spec.pass_ripple_db;
    let requirement = -spec.stop_attenuation_db;
    let mut reason = "no candidate order could be designed";
    for order in first..=ceiling {
        let Some(scale) = place(spec, sample_rate_hz, shape, kind, order, allowance, options)
        else {
            reason = "the passband allowance is unreachable at any usable cutoff frequency";
            continue;
        };
        let Some((design, _, pass, stop)) = trial(spec, sample_rate_hz, shape, kind, order, scale)
        else {
            reason = "the located design could not be built";
            continue;
        };
        if pass >= allowance && stop <= requirement {
            return Ok(Selection {
                order,
                design,
                achieved_pass_db: pass,
                achieved_stop_db: stop,
            });
        }
        reason = "the stopband requirement was not met at any order tried";
    }
    Err(invalid(format!(
        "no order up to {ceiling} meets this specification ({reason}). \
         Widen the transition, relax the requirement, or choose a sharper family"
    )))
}

/// The order and cutoff from the closed-form order equations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrderEstimate {
    /// The order, rounded up to a whole number.
    pub order: usize,
    /// The cutoff to design with: one edge, or the two rising edges of a band. It is the
    /// passband edge for Chebyshev I and elliptic, the half-power point for Butterworth,
    /// and the stopband edge for Chebyshev II. [`estimate_order`] gives hertz.
    pub cutoff_hz: (f64, Option<f64>),
}

/// Estimates the lowest digital filter order by the equations of SciPy's `buttord`,
/// `cheb1ord`, `cheb2ord` and `ellipord` on the pre-warped band edges.
///
/// For a band-stop, a bounded search first moves the passband edges to lower the order.
///
/// # Errors
///
/// Returns the errors of [`select`] for a malformed specification. Returns
/// [`DspError::Invalid`](crate::DspError::Invalid) for [`FamilyKind::Bessel`],
/// which has no closed-form order. It returns the same error when the
/// specification needs no filter, or when the order does not fit in a `usize`.
pub fn estimate_order(
    kind: FamilyKind,
    spec: &Specification,
    sample_rate_hz: f64,
) -> Result<OrderEstimate> {
    let shape = spec.validate(Some(sample_rate_hz))?;
    let rate = sample_rate_hz;
    // Normalize each edge to Nyquist, then pre-warp it.
    let warp = |hz: f64| (PI * (2.0 * hz / rate) / 2.0).tan();
    let unwarp = |w: f64| w.atan() * 2.0 / PI * rate / 2.0;
    let pass: Vec<f64> = spec.pass_edges().into_iter().map(warp).collect();
    let stop: Vec<f64> = spec.stop_edges().into_iter().map(warp).collect();
    let gains = (spec.pass_ripple_db, spec.stop_attenuation_db);
    closed_form_order(kind, shape, (pass, stop), gains, &unwarp)
}

/// Estimates the lowest analog filter order from closed-form equations.
///
/// `pass` and `stop` hold one edge, or the two edges of a band, in angular
/// frequency. The cutoff in [`OrderEstimate::cutoff_hz`] has the same unit.
///
/// # Errors
///
/// Returns the errors of [`estimate_order`]. The edges have no Nyquist limit.
pub fn estimate_order_analog(
    kind: FamilyKind,
    pass: (f64, Option<f64>),
    stop: (f64, Option<f64>),
    pass_ripple_db: f64,
    stop_attenuation_db: f64,
) -> Result<OrderEstimate> {
    let spec = Specification {
        pass_hz: pass,
        stop_hz: stop,
        pass_ripple_db,
        stop_attenuation_db,
    };
    let shape = spec.validate(None)?;
    let edges = (spec.pass_edges(), spec.stop_edges());
    let gains = (pass_ripple_db, stop_attenuation_db);
    closed_form_order(kind, shape, edges, gains, &|w| w)
}

/// Solves the order equations on the analog edges `(pass, stop)` for the ripple
/// and attenuation `(gpass, gstop)` in decibels. `unwarp` maps a cutoff back to
/// the caller's unit.
fn closed_form_order(
    kind: FamilyKind,
    shape: Shape,
    (mut pass, stop): (Vec<f64>, Vec<f64>),
    (gpass, gstop): (f64, f64),
    unwarp: &dyn Fn(f64) -> f64,
) -> Result<OrderEstimate> {
    let objective = match kind {
        FamilyKind::Butterworth => Objective::Butterworth,
        FamilyKind::ChebyshevI | FamilyKind::ChebyshevII => Objective::Chebyshev,
        FamilyKind::Elliptic => Objective::Elliptic,
        FamilyKind::Bessel => {
            return Err(invalid(
                "a Bessel filter has no closed-form order, so use `select`",
            ));
        }
    };
    let ratio =
        |pass: &[f64], stop: f64| stop * (pass[0] - pass[1]) / (stop * stop - pass[0] * pass[1]);
    let natural = match shape {
        Shape::Lowpass => stop[0] / pass[0],
        Shape::Highpass => pass[0] / stop[0],
        Shape::Bandpass => stop
            .iter()
            .map(|&edge| ((edge * edge - pass[0] * pass[1]) / (edge * (pass[0] - pass[1]))).abs())
            .fold(f64::INFINITY, f64::min),
        Shape::Bandstop => {
            let order_at = |edge: f64, index: usize| {
                let mut moved = pass.clone();
                moved[index] = edge;
                let natural = stop
                    .iter()
                    .map(|&s| ratio(&moved, s).abs())
                    .fold(f64::INFINITY, f64::min);
                objective.order(natural, gpass, gstop)
            };
            let low = bounded_minimum(|edge| order_at(edge, 0), pass[0], stop[0] - 1e-12);
            let high = bounded_minimum(|edge| order_at(edge, 1), stop[1] + 1e-12, pass[1]);
            pass = vec![low, high];
            stop.iter()
                .map(|&edge| ratio(&pass, edge).abs())
                .fold(f64::INFINITY, f64::min)
        }
    };
    let gain_stop = 10f64.powf(0.1 * gstop.abs());
    let gain_pass = 10f64.powf(0.1 * gpass.abs());
    let raw = match kind {
        FamilyKind::Butterworth => {
            ((gain_stop - 1.0) / (gain_pass - 1.0)).log10() / (2.0 * natural.log10())
        }
        FamilyKind::ChebyshevI | FamilyKind::ChebyshevII => {
            ((gain_stop - 1.0) / (gain_pass - 1.0)).sqrt().acosh() / natural.acosh()
        }
        _ => {
            let selectivity = (LN_10 * (0.1 * gpass)).exp_m1() / (LN_10 * (0.1 * gstop)).exp_m1();
            let modulus = (1.0 / natural).powi(2);
            ellpk(1.0 - modulus) * ellpk(selectivity) / (ellpk(modulus) * ellpk(1.0 - selectivity))
        }
    };
    let order = raw.ceil();
    if !order.is_finite() || order >= usize::MAX as f64 {
        return Err(invalid("filter order is outside the representable range"));
    }
    if order < 1.0 {
        return Err(invalid("the specification is met without a filter"));
    }
    let count = order as usize;
    let band = |low: f64, high: f64| (unwarp(low.min(high)), Some(unwarp(low.max(high))));
    let cutoff_hz = match kind {
        FamilyKind::Butterworth => {
            let w0 = (gain_pass - 1.0).powf(-1.0 / (2.0 * order));
            match shape {
                Shape::Lowpass => (unwarp(w0 * pass[0]), None),
                Shape::Highpass => (unwarp(pass[0] / w0), None),
                Shape::Bandstop => {
                    let width = pass[1] - pass[0];
                    let discriminant = (width * width + 4.0 * (w0 * w0) * pass[0] * pass[1]).sqrt();
                    band(
                        ((width + discriminant) / (2.0 * w0)).abs(),
                        ((width - discriminant) / (2.0 * w0)).abs(),
                    )
                }
                Shape::Bandpass => {
                    let width = pass[1] - pass[0];
                    let at = |w: f64| {
                        (-w * width / 2.0
                            + (w * w / 4.0 * (width * width) + pass[0] * pass[1]).sqrt())
                        .abs()
                    };
                    band(at(-w0), at(w0))
                }
            }
        }
        FamilyKind::ChebyshevII => {
            let v = ((gain_stop - 1.0) / (gain_pass - 1.0)).sqrt().acosh();
            let floor = 1.0 / (1.0 / order * v).cosh();
            match shape {
                Shape::Lowpass => (unwarp(pass[0] / floor), None),
                Shape::Highpass => (unwarp(pass[0] * floor), None),
                Shape::Bandstop => {
                    let first = floor / 2.0 * (pass[0] - pass[1])
                        + (floor * floor * (pass[1] - pass[0]).powi(2) / 4.0 + pass[1] * pass[0])
                            .sqrt();
                    band(first, pass[1] * pass[0] / first)
                }
                Shape::Bandpass => {
                    let first = 1.0 / (2.0 * floor) * (pass[0] - pass[1])
                        + ((pass[1] - pass[0]).powi(2) / (4.0 * (floor * floor))
                            + pass[1] * pass[0])
                            .sqrt();
                    band(first, pass[0] * pass[1] / first)
                }
            }
        }
        _ => match shape {
            Shape::Lowpass | Shape::Highpass => (unwarp(pass[0]), None),
            _ => band(pass[0], pass[1]),
        },
    };
    Ok(OrderEstimate {
        order: count,
        cutoff_hz,
    })
}

/// Builds the design of [`estimate_order`] with the ripple and attenuation of `spec`.
/// Matches SciPy's `iirdesign`, which MNE uses for `iir_params` with `gpass` and `gstop`.
///
/// Compute its sections at the same `sample_rate_hz`.
///
/// # Errors
///
/// Returns the errors of [`estimate_order`].
pub fn iirdesign(kind: FamilyKind, spec: &Specification, sample_rate_hz: f64) -> Result<IirDesign> {
    let shape = spec.validate(Some(sample_rate_hz))?;
    let estimate = estimate_order(kind, spec, sample_rate_hz)?;
    let (low, high) = estimate.cutoff_hz;
    let band = match shape {
        Shape::Lowpass => Band::Lowpass { cutoff_hz: low },
        Shape::Highpass => Band::Highpass { cutoff_hz: low },
        Shape::Bandpass | Shape::Bandstop => {
            let high = high.ok_or_else(|| invalid("a band needs two cutoff frequencies"))?;
            if shape == Shape::Bandpass {
                Band::Bandpass {
                    low_hz: low,
                    high_hz: high,
                }
            } else {
                Band::Bandstop {
                    low_hz: low,
                    high_hz: high,
                }
            }
        }
    };
    Ok(IirDesign {
        family: family_at(kind, spec),
        band,
        order: estimate.order,
    })
}

/// The order equation that the band-stop search minimizes.
#[derive(Debug, Clone, Copy)]
enum Objective {
    Butterworth,
    Chebyshev,
    Elliptic,
}

impl Objective {
    /// Computes the unrounded order at the frequency ratio `natural`.
    fn order(self, natural: f64, gpass: f64, gstop: f64) -> f64 {
        match self {
            Self::Butterworth | Self::Chebyshev => {
                let stop = 10f64.powf(0.1 * gstop.abs());
                let pass = 10f64.powf(0.1 * gpass.abs());
                let ratio = (stop - 1.0) / (pass - 1.0);
                if matches!(self, Self::Butterworth) {
                    ratio.log10() / (2.0 * natural.log10())
                } else {
                    ratio.sqrt().acosh() / natural.acosh()
                }
            }
            Self::Elliptic => {
                let stop = 10f64.powf(0.1 * gstop);
                let pass = 10f64.powf(0.1 * gpass);
                let selectivity = ((pass - 1.0) / (stop - 1.0)).sqrt().powi(2);
                let modulus = (1.0 / natural).powi(2);
                // `ellpk` takes the complementary parameter `1 - m`.
                ellpk(1.0 - modulus) * ellpk(1.0 - (1.0 - selectivity))
                    / (ellpk(1.0 - (1.0 - modulus)) * ellpk(1.0 - selectivity))
            }
        }
    }
}

// SPDX-SnippetBegin
// SPDX-SnippetCopyrightText: 2001-2002 Enthought, Inc.
// SPDX-SnippetCopyrightText: 2003 SciPy Developers
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause AND LicenseRef-SciPy-optimize
/*
******NOTICE***************
optimize.py module by Travis E. Oliphant

You may copy and use this module as you see fit with no
guarantee implied provided you keep this notice in all copies.
*****END NOTICE************
*/
/// Finds a minimum between `lower` and `upper` by Brent's method: golden
/// sections and parabolas. The code follows SciPy's `fminbound`.
///
/// The absolute tolerance is 1e-5 and the search stops after 500 evaluations.
fn bounded_minimum(function: impl Fn(f64) -> f64, lower: f64, upper: f64) -> f64 {
    const TOLERANCE: f64 = 1e-5;
    const EVALUATIONS: usize = 500;
    // The method uses 2.2e-16 here. `f64::EPSILON` would change the last bits.
    let sqrt_eps = 2.2e-16_f64.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0_f64.sqrt());
    let sign = |value: f64| if value < 0.0 { -1.0 } else { 1.0 };
    let (mut a, mut b) = (lower, upper);
    let mut fulc = a + golden_mean * (b - a);
    let (mut nfc, mut xf) = (fulc, fulc);
    let (mut rat, mut e) = (0.0_f64, 0.0_f64);
    let mut fx = function(xf);
    let mut count = 1;
    let (mut ffulc, mut fnfc) = (fx, fx);
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + TOLERANCE / 3.0;
    let mut tol2 = 2.0 * tol1;
    while (xf - xm).abs() > tol2 - 0.5 * (b - a) {
        let mut golden = true;
        if e.abs() > tol1 {
            golden = false;
            let r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let previous = e;
            e = rat;
            if p.abs() < (0.5 * q * previous).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = p / q;
                let x = xf + rat;
                if (x - a) < tol2 || (b - x) < tol2 {
                    rat = tol1 * sign(xm - xf);
                }
            } else {
                golden = true;
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }
        let x = xf + sign(rat) * rat.abs().max(tol1);
        let fu = function(x);
        count += 1;
        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            (fulc, ffulc) = (nfc, fnfc);
            (nfc, fnfc) = (xf, fx);
            (xf, fx) = (x, fu);
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fnfc || nfc == xf {
                (fulc, ffulc) = (nfc, fnfc);
                (nfc, fnfc) = (x, fu);
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                (fulc, ffulc) = (x, fu);
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + TOLERANCE / 3.0;
        tol2 = 2.0 * tol1;
        if count >= EVALUATIONS {
            break;
        }
    }
    xf
}
// SPDX-SnippetEnd

/// Selects the lowest Butterworth order and its cutoff that meet `spec`.
///
/// # Errors
///
/// Returns the errors of [`select`].
pub fn butterworth(spec: &Specification, sample_rate_hz: f64) -> Result<Selection> {
    select(FamilyKind::Butterworth, spec, sample_rate_hz)
}

/// Selects the lowest Chebyshev I order and its cutoff that meet `spec`.
///
/// # Errors
///
/// Returns the errors of [`select`].
pub fn chebyshev_i(spec: &Specification, sample_rate_hz: f64) -> Result<Selection> {
    select(FamilyKind::ChebyshevI, spec, sample_rate_hz)
}

/// Selects the lowest Chebyshev II order and its cutoff that meet `spec`.
///
/// # Errors
///
/// Returns the errors of [`select`].
pub fn chebyshev_ii(spec: &Specification, sample_rate_hz: f64) -> Result<Selection> {
    select(FamilyKind::ChebyshevII, spec, sample_rate_hz)
}

/// Selects the lowest elliptic order and its cutoff that meet `spec`.
///
/// # Errors
///
/// Returns the errors of [`select`].
pub fn elliptic(spec: &Specification, sample_rate_hz: f64) -> Result<Selection> {
    select(FamilyKind::Elliptic, spec, sample_rate_hz)
}

/// Selects the lowest Bessel order and its cutoff that meet `spec`.
///
/// # Errors
///
/// Returns the errors of [`select`].
pub fn bessel(spec: &Specification, sample_rate_hz: f64) -> Result<Selection> {
    select(FamilyKind::Bessel, spec, sample_rate_hz)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f64 = 1000.0;

    /// The four families whose order sets the width of the transition. A separate
    /// test covers Bessel filters, whose order sets the flatness of the delay.
    const SHARP: [FamilyKind; 4] = [
        FamilyKind::Butterworth,
        FamilyKind::ChebyshevI,
        FamilyKind::ChebyshevII,
        FamilyKind::Elliptic,
    ];

    fn lowpass_spec() -> Specification {
        Specification {
            pass_hz: (40.0, None),
            stop_hz: (80.0, None),
            pass_ripple_db: 1.0,
            stop_attenuation_db: 60.0,
        }
    }

    /// Checks the reported responses against those of the returned design.
    fn confirm(selection: &Selection, spec: &Specification) {
        let sections = selection.design.sections(RATE).unwrap();
        assert_eq!(selection.design.order, selection.order);
        let pass = worst(&sections, &spec.pass_edges(), RATE).unwrap();
        let stop = best(&sections, &spec.stop_edges(), RATE).unwrap();
        assert!(
            pass >= -spec.pass_ripple_db - 1e-6,
            "{:?} order {}: passband lost {pass} dB against an allowance of {}",
            selection.design.family,
            selection.order,
            -spec.pass_ripple_db
        );
        assert!(
            stop <= -spec.stop_attenuation_db + 1e-6,
            "{:?} order {}: stopband reached only {stop} dB against a requirement of {}",
            selection.design.family,
            selection.order,
            -spec.stop_attenuation_db
        );
        assert!((pass - selection.achieved_pass_db).abs() < 1e-9);
        assert!((stop - selection.achieved_stop_db).abs() < 1e-9);
    }

    fn highpass_spec() -> Specification {
        Specification {
            pass_hz: (40.0, None),
            stop_hz: (10.0, None),
            pass_ripple_db: 1.0,
            stop_attenuation_db: 40.0,
        }
    }

    fn bandpass_spec() -> Specification {
        Specification {
            pass_hz: (10.0, Some(40.0)),
            stop_hz: (2.0, Some(100.0)),
            pass_ripple_db: 1.0,
            stop_attenuation_db: 40.0,
        }
    }

    fn bandstop_spec() -> Specification {
        Specification {
            pass_hz: (20.0, Some(120.0)),
            stop_hz: (45.0, Some(55.0)),
            pass_ripple_db: 1.0,
            stop_attenuation_db: 30.0,
        }
    }

    #[test]
    fn every_sharp_family_meets_every_band_shape() {
        let cases: [(&str, Specification); 4] = [
            ("lowpass", lowpass_spec()),
            ("highpass", highpass_spec()),
            ("bandpass", bandpass_spec()),
            ("bandstop", bandstop_spec()),
        ];
        for (name, spec) in cases {
            let expected = spec.validate(Some(RATE)).unwrap();
            for kind in SHARP {
                let selection = select(kind, &spec, RATE)
                    .unwrap_or_else(|error| panic!("{name} {kind:?}: {error}"));
                let chosen = match selection.design.band {
                    Band::Lowpass { .. } => Shape::Lowpass,
                    Band::Highpass { .. } => Shape::Highpass,
                    Band::Bandpass { .. } => Shape::Bandpass,
                    Band::Bandstop { .. } => Shape::Bandstop,
                };
                assert_eq!(chosen, expected, "{name} {kind:?} chose the wrong shape");
                confirm(&selection, &spec);
            }
        }
    }

    #[test]
    fn bessel_meets_a_specification_with_a_wide_transition() {
        // Bessel needs a much wider transition than the others, so it cannot meet
        // the specification of the other tests.
        assert!(select(FamilyKind::Bessel, &lowpass_spec(), RATE).is_err());
        let gentle = Specification {
            stop_hz: (300.0, None),
            stop_attenuation_db: 40.0,
            ..lowpass_spec()
        };
        confirm(&select(FamilyKind::Bessel, &gentle, RATE).unwrap(), &gentle);
    }

    #[test]
    fn the_returned_order_is_the_lowest_that_meets_the_specification() {
        let spec = lowpass_spec();
        let shape = spec.validate(Some(RATE)).unwrap();
        for kind in SHARP {
            let selection = select(kind, &spec, RATE).unwrap();
            if selection.order == 1 {
                continue;
            }
            // Sweep the cutoffs one order lower. None may meet the specification.
            let lower = selection.order - 1;
            let met = (0..=600).any(|step| {
                let scale = 16.0_f64.powf(2.0 * step as f64 / 600.0 - 1.0);
                trial(&spec, RATE, shape, kind, lower, scale).is_some_and(|(_, _, pass, stop)| {
                    pass >= -spec.pass_ripple_db - 1e-9 && stop <= -spec.stop_attenuation_db + 1e-9
                })
            });
            assert!(
                !met,
                "{kind:?}: order {lower} also meets the specification, so {} is not the lowest",
                selection.order
            );
        }
    }

    #[test]
    fn a_narrow_transition_meets_the_specification_or_returns_an_error() {
        // A 0.5 Hz transition with 120 dB of rejection. Bessel must fail and
        // elliptic must pass. The other families must either meet the
        // specification or return an error.
        let narrow_transition = Specification {
            stop_hz: (40.5, None),
            stop_attenuation_db: 120.0,
            ..lowpass_spec()
        };
        assert!(
            select(FamilyKind::Bessel, &narrow_transition, RATE).is_err(),
            "Bessel claimed to meet a specification it cannot"
        );
        for kind in [
            FamilyKind::Butterworth,
            FamilyKind::ChebyshevI,
            FamilyKind::ChebyshevII,
        ] {
            if let Ok(selection) = select(kind, &narrow_transition, RATE) {
                confirm(&selection, &narrow_transition);
            }
        }
        let selection = select(FamilyKind::Elliptic, &narrow_transition, RATE).unwrap();
        confirm(&selection, &narrow_transition);
    }
}
