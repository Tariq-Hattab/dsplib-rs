// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileCopyrightText: 1996 Scott Makeig et al, SCCN/INC/UCSD
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-2-Clause

//! Infomax, plain and extended, ported from EEGLAB's `runica`.
//! `InfomaxConvention::Unsphered` selects the defaults and details of MNE's `infomax`.

use faer::Mat;

use super::fit::Trained;
use super::orthogonalization::random_rotation;
use super::whitening::sphering;
use super::{IcaOptions, IcaStart, InfomaxConvention};
use crate::products::{centered_rows, left_product, row_means};
use crate::{DspError, Result};
use dsplib_core::execution::workers::{job_frames, map_parallel};
use dsplib_core::invalid;
use dsplib_utils::random::{MersenneTwister, SeededRng};
use dsplib_utils::tanh_in_place;

/// Runs Infomax with the settings in `options.infomax`. Returns weights on the PCA
/// data with the sphering folded in.
pub(super) fn infomax(
    data: &Mat<f64>,
    extended: bool,
    options: &IcaOptions,
    rng: &mut SeededRng,
) -> Result<Trained> {
    let settings = &options.infomax;
    let unsphered = settings.convention == InfomaxConvention::Unsphered;
    let (k, length) = (data.nrows(), data.ncols());
    let min_lrate = settings
        .min_learning_rate
        .unwrap_or(if unsphered { 1e-10 } else { 1e-6 });
    let (max_weight, restart_factor) = (settings.max_weight, settings.restart_factor);
    let (sign_bias, ext_momentum) = (settings.sign_bias, settings.ext_momentum);
    let sign_count_step = settings.sign_count_step;
    // Each restart must lower the learning rate so repeated failures reach the stopping limit.
    if !(max_weight > 0.0
        && restart_factor > 0.0
        && restart_factor < 1.0
        && min_lrate > 0.0
        && sign_bias.is_finite()
        && ext_momentum.is_finite()
        && sign_count_step.is_finite()
        && sign_count_step > 0.0)
    {
        return Err(invalid(
            "an Infomax setting is out of range: max_weight and min_learning_rate must be \
             positive, restart_factor inside 0 to 1 and sign_count_step positive",
        ));
    }
    let mut max_steps = options
        .max_iterations
        .unwrap_or(if unsphered { 200 } else { 512 });
    let stop = options.tolerance.unwrap_or(if unsphered {
        1e-12
    } else if k > 32 {
        1e-7
    } else {
        1e-6
    });
    let anneal_degrees = settings.anneal_degrees;
    let anneal_step =
        settings
            .anneal_step
            .unwrap_or(if extended && !unsphered { 0.98 } else { 0.9 });
    let blowup = settings.blowup.unwrap_or(if unsphered { 1e4 } else { 1e9 });
    let blowup_factor = settings
        .blowup_factor
        .unwrap_or(if unsphered { 0.5 } else { 0.8 });
    let small_angle_limit = settings.small_angle_limit.or(unsphered.then_some(20));
    let mut lrate = settings.learning_rate.unwrap_or(if unsphered {
        0.01 / (k as f64).powi(2).ln()
    } else {
        0.000_65 / (k as f64).ln().max(f64::MIN_POSITIVE)
    });
    let block = settings.block.unwrap_or(if unsphered {
        (length as f64 / 3.0).sqrt().floor() as usize
    } else {
        ((5.0 * (length as f64).ln()).min(0.3 * length as f64)).ceil() as usize
    });
    if block < 2 || block > length {
        return Err(invalid("too few samples for Infomax blocks"));
    }
    let positive = |value: f64| value.is_finite() && value > 0.0;
    if ![lrate, anneal_step, blowup, blowup_factor]
        .into_iter()
        .all(positive)
        || !anneal_degrees.is_finite()
        || settings.kurtosis_size == 0
        || (extended && settings.subgaussian > k)
    {
        return Err(invalid(
            "an Infomax setting is out of range. The learning rate, the annealing step, the \
             blowup and its factor must be positive. kurtosis_size must be above zero and \
             subgaussian at most the component count",
        ));
    }
    let kurtosis_size = settings.kurtosis_size;
    let mut twister = if settings.mersenne_twister {
        let seed = u32::try_from(options.seed)
            .map_err(|_| invalid("the seed must fit in 32 bits when mersenne_twister is set"))?;
        Some(MersenneTwister::new(seed))
    } else {
        None
    };
    let (sphere, sphered) = if unsphered {
        // `Unsphered` neither centers nor spheres the data.
        (None, data.clone())
    } else {
        let means = row_means(data.as_ref())?;
        let sphere = sphering(data, 2.0)?;
        let centered = centered_rows(data.as_ref(), &means)?;
        let sphered = left_product(sphere.as_ref(), centered.as_ref())?;
        (Some(sphere), sphered)
    };
    let starts: Vec<usize> = if unsphered {
        // Every whole block of the pass.
        (0..length / block).map(|i| i * block).collect()
    } else {
        // The last start is `(length / block - 1) * block`, rounded down after the
        // division in floating point.
        let last_start =
            ((length as f64 / block as f64 - 1.0) * block as f64 + 1.0).trunc() as usize - 1;
        (0..=last_start).step_by(block).collect()
    };
    let start_weights = match &options.start {
        IcaStart::Unmixing(_) => random_rotation(k, &options.start, rng)?,
        _ => Mat::<f64>::identity(k, k),
    };
    let identity_block = Mat::<f64>::identity(k, k) * faer::Scale(block as f64);
    let initial_signs = |signs: &mut Vec<f64>| {
        signs.iter_mut().enumerate().for_each(|(i, s)| {
            *s = if extended && i < settings.subgaussian {
                -1.0
            } else {
                1.0
            }
        });
    };
    let finish = |weights: Mat<f64>| match &sphere {
        Some(sphere) => &weights * sphere,
        None => weights,
    };
    // `Unsphered` keeps these across a restart. `Sphered` starts them again.
    let mut sign_count = 0usize;
    let mut old_kurtosis = vec![0.0; k];
    let mut small_angles = 0usize;
    let mut block_number = 1usize;
    'restart: loop {
        let initial_rate = lrate;
        let mut weights = start_weights.clone();
        let mut old_weights = weights.clone();
        let mut bias = vec![0.0; k];
        let mut signs = vec![1.0; k];
        initial_signs(&mut signs);
        let mut old_signs = vec![0.0; k];
        let mut ext_blocks = settings.ext_blocks;
        if !unsphered {
            sign_count = 0;
            old_kurtosis = vec![0.0; k];
            block_number = 1;
        }
        let mut step = 0usize;
        let mut old_delta: Vec<f64> = Vec::new();
        let mut old_change = 0.0;
        let mut order: Vec<usize> = (0..length).collect();
        while step < max_steps {
            if let Some(twister) = twister.as_mut() {
                // The order that sorts uniform draws.
                let draws: Vec<f64> = (0..length).map(|_| twister.random_sample()).collect();
                order = (0..length).collect();
                order.sort_by(|&a, &b| draws[a].total_cmp(&draws[b]));
            } else {
                for i in (1..length).rev() {
                    let j = ((rng.uniform() * (i + 1) as f64) as usize).min(i);
                    order.swap(i, j);
                }
            }
            let mut blew_up = false;
            for &start in &starts {
                let columns = &order[start..start + block];
                let x = Mat::from_fn(k, block, |r, c| sphered[(r, columns[c])]);
                let mut u = &weights * &x;
                for r in 0..k {
                    for c in 0..block {
                        u[(r, c)] += bias[r];
                    }
                }
                if extended {
                    let mut y = u.clone();
                    for c in 0..block {
                        tanh_in_place(y.col_as_slice_mut(c));
                    }
                    let sy = Mat::from_fn(k, block, |r, c| signs[r] * y[(r, c)]);
                    let gradient = &identity_block - &sy * u.transpose() - &u * u.transpose();
                    weights = &weights + (gradient * &weights) * faer::Scale(lrate);
                    if settings.bias {
                        for r in 0..k {
                            bias[r] += lrate * (0..block).map(|c| -2.0 * y[(r, c)]).sum::<f64>();
                        }
                    }
                } else {
                    let y = Mat::from_fn(k, block, |r, c| 1.0 - 2.0 / (1.0 + (-u[(r, c)]).exp()));
                    let gradient = &identity_block + &y * u.transpose();
                    weights = &weights + (gradient * &weights) * faer::Scale(lrate);
                    if settings.bias {
                        for r in 0..k {
                            bias[r] += lrate * (0..block).map(|c| y[(r, c)]).sum::<f64>();
                        }
                    }
                }
                if (0..k).any(|c| {
                    (0..k).any(|r| {
                        let weight = weights[(r, c)];
                        !weight.is_finite() || weight.abs() > max_weight
                    })
                }) {
                    blew_up = true;
                    break;
                }
                if extended && ext_blocks > 0 && (block_number as i64) % ext_blocks == 0 {
                    let picks: Vec<usize> = if kurtosis_size < length {
                        (0..kurtosis_size)
                            .map(|_| {
                                if let Some(twister) = twister.as_mut() {
                                    (twister.random_sample() * (length - 1) as f64).floor() as usize
                                } else if unsphered {
                                    (rng.uniform() * (length - 1) as f64).floor() as usize
                                } else {
                                    ((rng.uniform() * length as f64) as usize).min(length - 1)
                                }
                            })
                            .collect()
                    } else {
                        (0..length).collect()
                    };
                    let kurtosis = sample_kurtosis(&weights, &sphered, &picks, unsphered)?;
                    let mut new_signs = vec![0.0; k];
                    for r in 0..k {
                        let kurtosis =
                            ext_momentum * old_kurtosis[r] + (1.0 - ext_momentum) * kurtosis[r];
                        old_kurtosis[r] = kurtosis;
                        let value = kurtosis + sign_bias;
                        new_signs[r] = if value > 0.0 {
                            1.0
                        } else if value < 0.0 {
                            -1.0
                        } else {
                            0.0
                        };
                    }
                    signs = new_signs;
                    if signs == old_signs {
                        sign_count += 1;
                    } else {
                        sign_count = 0;
                    }
                    old_signs.clone_from(&signs);
                    if sign_count >= settings.sign_count_threshold {
                        ext_blocks = (ext_blocks as f64 * sign_count_step).trunc() as i64;
                        sign_count = 0;
                    }
                }
                block_number += 1;
            }
            let delta: Vec<f64> = (0..k)
                .flat_map(|c| (0..k).map(move |r| (r, c)))
                .map(|(r, c)| weights[(r, c)] - old_weights[(r, c)])
                .collect();
            let change: f64 = delta.iter().map(|d| d * d).sum();
            if blew_up || !change.is_finite() {
                lrate *= restart_factor;
                // A rate increase during the pass or rounding at a subnormal rate
                // can cancel the reduction and repeat the same failed fit forever.
                if !lrate.is_finite() || lrate >= initial_rate {
                    return Err(DspError::Kernel(
                        "Infomax cannot reduce the learning rate on restart".into(),
                    ));
                }
                if lrate <= min_lrate {
                    return Err(DspError::Kernel(
                        "Infomax weights diverged until the learning rate reached its minimum. \
                         The data may be rank deficient"
                            .into(),
                    ));
                }
                // `Unsphered` counts on from 2 after a restart. `Sphered` resets to 1.
                block_number = 2;
                continue 'restart;
            }
            step += 1;
            let mut angle = 0.0;
            if step > 2 {
                let dot: f64 = delta.iter().zip(&old_delta).map(|(a, b)| a * b).sum();
                angle = (dot / (change * old_change).sqrt())
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees();
            }
            old_weights = weights.clone();
            if angle > anneal_degrees {
                lrate *= anneal_step;
                old_delta.clone_from(&delta);
                old_change = change;
                small_angles = 0;
            } else {
                if step == 1 {
                    old_delta.clone_from(&delta);
                    old_change = change;
                }
                if let Some(limit) = small_angle_limit {
                    small_angles += 1;
                    if small_angles > limit {
                        max_steps = step;
                    }
                }
            }
            if step > 2 && change < stop {
                return Ok((finish(weights), step, true, extended.then_some(signs)));
            } else if change > blowup {
                lrate *= blowup_factor;
            }
        }
        return Ok((finish(weights), step, false, extended.then_some(signs)));
    }
}

/// Returns the excess kurtosis of each component over the picked samples. It comes
/// from central moments when `central` is set, else from raw moments.
fn sample_kurtosis(
    weights: &Mat<f64>,
    sphered: &Mat<f64>,
    picks: &[usize],
    central: bool,
) -> Result<Vec<f64>> {
    let k = weights.nrows();
    let n = picks.len() as f64;
    // The piece size does not depend on the worker count. The sums then have the same
    // bits on any worker count. Each piece keeps its product.
    let piece = job_frames(2 * k).min(picks.len().div_ceil(40)).max(64);
    let starts: Vec<usize> = (0..picks.len()).step_by(piece).collect();
    let parts = map_parallel(&starts, |&start| -> Result<(Mat<f64>, Vec<f64>)> {
        let length = piece.min(picks.len() - start);
        let x = Mat::from_fn(k, length, |r, c| sphered[(r, picks[start + c])]);
        let part = weights * &x;
        let sums = (0..k)
            .map(|r| (0..length).map(|c| part[(r, c)]).sum::<f64>())
            .collect();
        Ok((part, sums))
    })?;
    let add = |mut sums: Vec<f64>, more: &[f64]| {
        sums.iter_mut().zip(more).for_each(|(a, b)| *a += b);
        sums
    };
    let shift: Vec<f64> = if central {
        let sums = parts
            .iter()
            .fold(vec![0.0; k], |sums, (_, more)| add(sums, more));
        sums.iter().map(|sum| sum / n).collect()
    } else {
        vec![0.0; k]
    };
    // Each piece sums the second and fourth powers of `w x - shift`. This is too
    // little work to run in parallel.
    let powers = parts.iter().map(|(part, _)| {
        let mut second = vec![0.0; k];
        let mut fourth = vec![0.0; k];
        for c in 0..part.ncols() {
            for r in 0..k {
                let value = part[(r, c)] - shift[r];
                let square = value * value;
                second[r] += square;
                fourth[r] += square * square;
            }
        }
        (second, fourth)
    });
    let (second, fourth) = powers.fold(
        (vec![0.0; k], vec![0.0; k]),
        |(second, fourth), (other, more)| (add(second, &other), add(fourth, &more)),
    );
    Ok((0..k)
        .map(|r| {
            let m2 = second[r] / n;
            let m4 = fourth[r] / n;
            m4 / (m2 * m2) - 3.0
        })
        .collect())
}
