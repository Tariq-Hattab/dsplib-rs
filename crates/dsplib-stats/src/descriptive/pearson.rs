// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Pearson's correlation of two series.

/// Centers the samples and scales them to unit Euclidean norm.
/// The dot product of two normalized vectors gives their Pearson correlation.
///
/// # Errors
///
/// Returns an error and leaves the input unchanged for an empty or constant series,
/// or if the centered norm is zero or nonfinite.
pub fn center_unit_norm(values: &mut [f64]) -> crate::Result<()> {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let length = values
        .iter()
        .map(|v| (v - mean) * (v - mean))
        .sum::<f64>()
        .sqrt();
    if !(length.is_finite() && length > 0.0) || values.iter().all(|&v| v == values[0]) {
        return Err(crate::DspError::Invalid(
            "Expected finite samples with nonzero variation".into(),
        ));
    }
    for value in values {
        *value = (*value - mean) / length;
    }
    Ok(())
}

/// Returns Pearson's correlation. A finite constant series gives zero.
///
/// Returns NaN for empty or unequal lengths or any nonfinite sample.
#[must_use]
pub fn pearson(a: &[f64], b: &[f64]) -> f64 {
    correlation(a, b, None, None)
}

/// Returns the correlation of `a` and `b` about the centers `ma` and `mb`. The result is
/// zero when either series has no spread about its center.
///
/// Returns NaN for empty or unequal lengths or any nonfinite sample or center.
#[must_use]
pub fn correlation_about(a: &[f64], b: &[f64], ma: f64, mb: f64) -> f64 {
    correlation(a, b, Some(ma), Some(mb))
}

// Subtract an origin before scaling so even adjacent large samples remain
// distinct. If a difference overflows, halve both operands before subtracting.
// The scale cancels in the correlation and bounds each square and product.
fn deviations(values: &[f64], center: Option<f64>) -> impl Iterator<Item = f64> + '_ {
    let origin = center.unwrap_or(values[0]);
    let scale = values
        .iter()
        .map(|&x| (x - origin).abs())
        .fold(0.0, f64::max);
    let scaled = values.iter().map(move |&x| {
        if scale.is_infinite() {
            (0.5 * x - 0.5 * origin) / f64::MAX
        } else if scale == 0.0 {
            0.0
        } else {
            (x - origin) / scale
        }
    });
    let mean = if center.is_some() {
        0.0
    } else {
        scaled.clone().sum::<f64>() / values.len() as f64
    };
    scaled.map(move |x| x - mean)
}

fn correlation(a: &[f64], b: &[f64], ma: Option<f64>, mb: Option<f64>) -> f64 {
    if a.is_empty()
        || a.len() != b.len()
        || ma.is_some_and(|x| !x.is_finite())
        || mb.is_some_and(|x| !x.is_finite())
        || a.iter().chain(b).any(|x| !x.is_finite())
    {
        return f64::NAN;
    }
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in deviations(a, ma).zip(deviations(b, mb)) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 {
        0.0
    } else {
        (ab / (aa * bb).sqrt()).clamp(-1.0, 1.0)
    }
}
