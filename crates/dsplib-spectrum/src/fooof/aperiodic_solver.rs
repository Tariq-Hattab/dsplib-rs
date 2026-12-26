// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 2017 Voytek Lab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND Apache-2.0

//! The Levenberg-Marquardt fit of the background.
//! Follows Donoghue et al. (2020), Nature Neuroscience 23, 1655. Ported to Rust
//! and modified from FOOOF 1.1.1, Copyright 2017 Voytek Lab (Apache-2.0).

use rmpfit::{MPConfig, MPError, MPFitter, MPMaxFev, MPResult, MPSuccess};

use crate::fooof::model::aperiodic_at;
use crate::fooof::options::AperiodicMode;
use crate::{DspError, Result};

/// The relative cost and step tolerance of the Levenberg-Marquardt fit,
/// `sqrt(machine epsilon)`.
const LM_TOLERANCE: f64 = 1.490_116_119_384_765_6e-8;

pub(crate) fn lm_config(max_evaluations: usize) -> MPConfig {
    MPConfig {
        ftol: LM_TOLERANCE,
        xtol: LM_TOLERANCE,
        // Use the smallest positive normal value to minimize the effect of the
        // gradient stopping test. `rmpfit` rejects zero.
        gtol: f64::MIN_POSITIVE,
        max_iter: max_evaluations,
        max_fev: MPMaxFev::Limited(max_evaluations),
        ..MPConfig::new()
    }
}

/// Accepts the four statuses that mean convergence. The evaluation cap and
/// tolerances too small to improve are failures.
pub(crate) fn converged(success: &MPSuccess) -> Result<()> {
    match success {
        MPSuccess::Chi | MPSuccess::Par | MPSuccess::Both | MPSuccess::Dir => Ok(()),
        other => Err(DspError::Kernel(format!(
            "spectral parameterization failed in the aperiodic fit: {other}"
        ))),
    }
}

pub(crate) fn kernel_error(error: MPError, stage: &str) -> DspError {
    let reason = match error {
        MPError::Input => "invalid input",
        MPError::Nan => "the model produced a non-finite value",
        MPError::Empty => "no data",
        MPError::NoFree => "no free parameter",
        MPError::InitBounds => "a starting value lies outside its bounds",
        MPError::Bounds => "inconsistent bounds",
        MPError::DoF => "too few points for the parameters",
        MPError::Eval => "evaluation failed",
    };
    DspError::Kernel(format!(
        "spectral parameterization failed in the {stage}: {reason}"
    ))
}

/// Least squares of an aperiodic model against `data`.
pub(crate) struct AperiodicProblem<'a> {
    pub frequencies: &'a [f64],
    pub data: &'a [f64],
    pub mode: AperiodicMode,
    pub config: MPConfig,
}

impl MPFitter for AperiodicProblem<'_> {
    fn eval(&mut self, params: &[f64], deviates: &mut [f64]) -> MPResult<()> {
        for ((deviate, &frequency), &value) in
            deviates.iter_mut().zip(self.frequencies).zip(self.data)
        {
            *deviate = value - aperiodic_at(frequency, params, self.mode);
        }
        Ok(())
    }

    fn number_of_points(&self) -> usize {
        self.frequencies.len()
    }

    fn config(&self) -> &MPConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_convergence_statuses_are_accepted() {
        for success in [
            MPSuccess::Chi,
            MPSuccess::Par,
            MPSuccess::Both,
            MPSuccess::Dir,
        ] {
            assert!(converged(&success).is_ok());
        }
        for success in [
            MPSuccess::NotDone,
            MPSuccess::MaxIter,
            MPSuccess::Ftol,
            MPSuccess::Xtol,
            MPSuccess::Gtol,
        ] {
            assert!(converged(&success).is_err());
        }
    }
}
