// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Host arrays of a GPU transform: the padded input, the wavelet responses and the output rows.

use std::sync::atomic::AtomicBool;

use num_complex::Complex;

use crate::cwt::gpu::geometry::{GpuBatch, GpuGeometry};
use crate::cwt::plan::fill_padded_signal;
use crate::{CwtBoundary, CwtPlan, DspError, Result, TimeFrequencySink};
use dsplib_core::execution::cancelled;
use dsplib_core::invalid;

pub(crate) struct GpuHostScratch {
    padded: Vec<Complex<f64>>,
    omegas: Vec<f64>,
    extended: Vec<f64>,
}
impl GpuHostScratch {
    pub fn new(plan: &CwtPlan, geometry: GpuGeometry) -> Self {
        let extended = if matches!(plan.options.boundary, CwtBoundary::OddReflect { .. }) {
            plan.samples + 2 * geometry.pad
        } else {
            0
        };
        Self {
            padded: vec![Complex::new(0.0, 0.0); geometry.n],
            omegas: vec![0.0; geometry.n],
            extended: Vec::with_capacity(extended),
        }
    }
    pub fn channels(
        &mut self,
        plan: &CwtPlan,
        data: &[f64],
        geometry: GpuGeometry,
        target: &mut [Complex<f64>],
    ) -> Result<()> {
        target.fill(Complex::new(0.0, 0.0));
        for (source, destination) in data
            .chunks_exact(plan.samples)
            .zip(target.chunks_exact_mut(geometry.n))
        {
            fill_padded_signal(
                source,
                plan.options.boundary,
                destination,
                &mut self.extended,
            )?;
        }
        Ok(())
    }
    pub fn responses(
        &mut self,
        plan: &CwtPlan,
        first: usize,
        count: usize,
        geometry: GpuGeometry,
        target: &mut [Complex<f64>],
    ) -> Result<()> {
        target.fill(Complex::new(0.0, 0.0));
        for (index, row) in target.chunks_exact_mut(geometry.n).take(count).enumerate() {
            plan.response_into(first + index, &mut self.omegas, &mut self.padded)?;
            row.copy_from_slice(&self.padded);
        }
        Ok(())
    }
}

pub(crate) fn emit_batch(
    plan: &CwtPlan,
    geometry: GpuGeometry,
    batch: GpuBatch,
    values: &[Complex<f64>],
    sink: &mut dyn TimeFrequencySink,
    cancel: &AtomicBool,
) -> Result<()> {
    if values.len() != geometry.output_values {
        return Err(invalid("GPU output batch geometry differs"));
    }
    for channel in 0..batch.channels {
        for frequency in 0..batch.frequencies {
            cancelled(cancel)?;
            let start = (channel * geometry.scales + frequency) * plan.samples;
            let row = &values[start..start + plan.samples];
            if row.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
                return Err(DspError::NonFinite("GPU CWT output"));
            }
            sink.write_row(batch.channel + channel, batch.frequency + frequency, 0, row)?;
        }
    }
    Ok(())
}
