// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! PCA and whitening match a NumPy reference on a recording.

#![cfg(all(feature = "decomposition", feature = "time-frequency"))]

use std::sync::atomic::AtomicBool;

mod common;
#[path = "common/test_data.rs"]
mod test_data;

use dsplib::{
    DspError, PcaRequest, PcaScaling, PcaTransformRequest, Planar, pca, plan_pca,
    plan_pca_transform, transform_pca,
};
use dsplib::{SampleWindow, read_window_aligned};
use serde::Deserialize;

#[derive(Deserialize)]
struct ReferenceIdentity {
    pca: PcaReference,
}

#[derive(Deserialize)]
struct PcaReference {
    channels: Vec<usize>,
    frames: usize,
    means: Vec<f64>,
    eigenvalues: Vec<f64>,
    #[serde(rename = "loadings")]
    projection_weights: Vec<Vec<f64>>,
    score_frames: Vec<usize>,
    scores: Vec<Vec<f64>>,
}

fn sample_covariance(left: &[f64], right: &[f64]) -> f64 {
    let left_mean = left.iter().sum::<f64>() / left.len() as f64;
    let right_mean = right.iter().sum::<f64>() / right.len() as f64;
    left.iter()
        .zip(right)
        .map(|(left, right)| (left - left_mean) * (right - right_mean))
        .sum::<f64>()
        / (left.len() - 1) as f64
}

#[test]
fn pca_and_whitening_match_reference_on_a_recording() {
    let reference: ReferenceIdentity = test_data::json("decomposition/pca/reference.json");

    let channels = 3;
    let frames = 1_000;
    let mut source = test_data::open_samples().expect("open the decoded samples");
    let block = read_window_aligned(
        &mut source,
        &SampleWindow {
            channels: vec![0, 1, 2],
            start_sample: 0,
            sample_count: frames,
        },
    )
    .expect("read the recorded channels");
    assert_eq!(block.samples.len(), channels * frames);
    assert!(block.samples.iter().all(|sample| sample.is_finite()));
    let input = Planar::new(&block.samples, channels).unwrap();

    let max_block_bytes = u64::try_from(
        block
            .samples
            .len()
            .checked_mul(std::mem::size_of::<f64>())
            .unwrap(),
    )
    .unwrap();
    let request = PcaRequest {
        channels,
        frames,
        components: channels,
        scaling: PcaScaling::Scores,
        max_channels: channels,
        max_frames: frames,
        max_components: channels,
        max_block_bytes,
    };
    let plan = plan_pca(&request, &AtomicBool::new(false)).expect("plan exact-size PCA");
    let result = pca(input, &plan, &AtomicBool::new(false)).expect("fit PCA");
    let repeated = pca(input, &plan, &AtomicBool::new(false)).expect("fit PCA again");
    assert_eq!(result, repeated, "sequential PCA was not deterministic");
    assert_eq!(result.means().len(), channels);
    assert_eq!(result.eigenvalues().len(), channels);
    assert_eq!(result.projection_weights().len(), channels * channels);
    assert_eq!(result.scores().samples().len(), channels * frames);
    assert!(
        result
            .eigenvalues()
            .windows(2)
            .all(|pair| pair[0] >= pair[1])
    );
    assert!(result.eigenvalues().iter().all(|value| *value > 0.0));
    let input_scale = block
        .samples
        .iter()
        .fold(1.0_f64, |scale, sample| scale.max(sample.abs()));
    assert_eq!(reference.pca.channels, vec![0, 1, 2]);
    assert_eq!(reference.pca.frames, frames);
    assert_eq!(reference.pca.means.len(), channels);
    assert_eq!(reference.pca.eigenvalues.len(), channels);
    assert_eq!(reference.pca.projection_weights.len(), channels);
    assert_eq!(reference.pca.scores.len(), channels);
    for (&actual, &expected) in result.means().iter().zip(&reference.pca.means) {
        let tolerance = 32.0 * f64::EPSILON * frames as f64 * expected.abs().max(1.0);
        assert!((actual - expected).abs() <= tolerance);
    }
    for component in 0..channels {
        let eigenvalue_tolerance =
            4_096.0 * f64::EPSILON * reference.pca.eigenvalues[component].abs().max(1.0);
        assert!(
            (result.eigenvalues()[component] - reference.pca.eigenvalues[component]).abs()
                <= eigenvalue_tolerance
        );
        assert_eq!(reference.pca.projection_weights[component].len(), channels);
        let weights =
            &result.projection_weights()[component * channels..(component + 1) * channels];
        for (&actual, &expected) in weights
            .iter()
            .zip(&reference.pca.projection_weights[component])
        {
            assert!((actual - expected).abs() <= 4_096.0 * f64::EPSILON);
        }
        assert_eq!(
            reference.pca.scores[component].len(),
            reference.pca.score_frames.len()
        );
        for (slot, frame) in reference.pca.score_frames.iter().copied().enumerate() {
            let expected = reference.pca.scores[component][slot];
            let score_tolerance = 4_096.0 * f64::EPSILON * input_scale.max(expected.abs()).max(1.0);
            assert!(
                (result.scores().samples()[component * frames + frame] - expected).abs()
                    <= score_tolerance
            );
        }
    }

    let transform_request = PcaTransformRequest {
        frames,
        scaling: PcaScaling::Scores,
        max_frames: frames,
        max_block_bytes,
    };
    let transform_plan =
        plan_pca_transform(result.model(), &transform_request, &AtomicBool::new(false))
            .expect("plan PCA transform");
    let transformed = transform_pca(
        input,
        result.model(),
        &transform_plan,
        &AtomicBool::new(false),
    )
    .expect("apply fitted PCA model");
    assert_eq!(transformed.scores().samples(), result.scores().samples());
    let out_of_sample_frames = 137;
    let out_of_sample = (0..channels)
        .flat_map(|channel| {
            let start = channel * frames;
            block.samples[start..start + out_of_sample_frames]
                .iter()
                .copied()
        })
        .collect::<Vec<_>>();
    let out_of_sample_request = PcaTransformRequest {
        frames: out_of_sample_frames,
        scaling: PcaScaling::Scores,
        max_frames: out_of_sample_frames,
        max_block_bytes: u64::try_from(
            out_of_sample
                .len()
                .checked_mul(std::mem::size_of::<f64>())
                .unwrap(),
        )
        .unwrap(),
    };
    let out_of_sample_plan = plan_pca_transform(
        result.model(),
        &out_of_sample_request,
        &AtomicBool::new(false),
    )
    .expect("plan out-of-sample PCA transform");
    let out_of_sample_scores = transform_pca(
        Planar::new(&out_of_sample, channels).unwrap(),
        result.model(),
        &out_of_sample_plan,
        &AtomicBool::new(false),
    )
    .expect("apply PCA model to a differently sized block");
    assert_eq!(
        out_of_sample_scores.scores().samples().len(),
        channels * out_of_sample_frames
    );
    assert!(
        out_of_sample_scores
            .scores()
            .samples()
            .iter()
            .all(|score| score.is_finite())
    );
    for component in 0..channels {
        assert_eq!(
            &out_of_sample_scores.scores().samples()
                [component * out_of_sample_frames..(component + 1) * out_of_sample_frames],
            &result.scores().samples()
                [component * frames..component * frames + out_of_sample_frames],
            "differently sized transform changed component {component} scores"
        );
    }
    let model_limited = PcaTransformRequest {
        frames: 1,
        scaling: PcaScaling::Scores,
        max_frames: 1,
        max_block_bytes: u64::try_from(channels * std::mem::size_of::<f64>()).unwrap(),
    };
    assert!(matches!(
        plan_pca_transform(result.model(), &model_limited, &AtomicBool::new(false)),
        Err(DspError::Invalid(message)) if message.contains("PCA projection weights block")
    ));

    let mismatched_scaling = PcaTransformRequest {
        scaling: PcaScaling::Whiten,
        ..transform_request.clone()
    };
    assert!(matches!(
        plan_pca_transform(
            result.model(),
            &mismatched_scaling,
            &AtomicBool::new(false)
        ),
        Err(DspError::Invalid(message)) if message.contains("must match")
    ));
    let mut rejected_transform = transform_request.clone();
    rejected_transform.max_block_bytes = max_block_bytes - 1;
    assert!(matches!(
        plan_pca_transform(
            result.model(),
            &rejected_transform,
            &AtomicBool::new(false)
        ),
        Err(DspError::Invalid(message)) if message.contains("PCA transform input block")
    ));
    assert!(matches!(
        transform_pca(
            input,
            result.model(),
            &transform_plan,
            &AtomicBool::new(true)
        ),
        Err(DspError::Cancelled)
    ));

    let reconstruction_tolerance = 256.0 * f64::EPSILON * input_scale * channels as f64;
    for channel in 0..channels {
        for frame in 0..frames {
            let reconstructed = (0..channels)
                .map(|component| {
                    result.projection_weights()[component * channels + channel]
                        * result.scores().samples()[component * frames + frame]
                })
                .sum::<f64>();
            let expected = block.samples[channel * frames + frame] - result.means()[channel];
            assert!(
                (reconstructed - expected).abs() <= reconstruction_tolerance,
                "full-rank PCA did not reconstruct channel {channel}, frame {frame}"
            );
        }
    }

    for component in 0..channels {
        let row = &result.scores().samples()[component * frames..(component + 1) * frames];
        let variance = sample_covariance(row, row);
        let tolerance = 256.0 * f64::EPSILON * result.eigenvalues()[component].max(1.0);
        assert!((variance - result.eigenvalues()[component]).abs() <= tolerance);
        for other in 0..component {
            let other_row = &result.scores().samples()[other * frames..(other + 1) * frames];
            let cross = sample_covariance(row, other_row);
            let cross_scale =
                (result.eigenvalues()[component] * result.eigenvalues()[other]).sqrt();
            assert!(cross.abs() <= 512.0 * f64::EPSILON * cross_scale.max(1.0));
        }
    }

    let whiten_request = PcaRequest {
        scaling: PcaScaling::Whiten,
        ..request.clone()
    };
    let whiten_plan = plan_pca(&whiten_request, &AtomicBool::new(false)).expect("plan whitening");
    let whitened = pca(input, &whiten_plan, &AtomicBool::new(false)).expect("whiten");
    for component in 0..channels {
        let row = &whitened.scores().samples()[component * frames..(component + 1) * frames];
        assert!((sample_covariance(row, row) - 1.0).abs() <= 512.0 * f64::EPSILON);
        for other in 0..component {
            let other_row = &whitened.scores().samples()[other * frames..(other + 1) * frames];
            assert!(sample_covariance(row, other_row).abs() <= 512.0 * f64::EPSILON);
        }
    }

    let impossible_rank = PcaRequest {
        frames: 2,
        components: 2,
        scaling: PcaScaling::Whiten,
        max_frames: 2,
        ..request.clone()
    };
    assert!(matches!(
        plan_pca(&impossible_rank, &AtomicBool::new(false)),
        Err(DspError::Invalid(message)) if message.contains("centered-data rank")
    ));
    let impossible_ordinary_rank = PcaRequest {
        scaling: PcaScaling::Scores,
        ..impossible_rank
    };
    assert!(matches!(
        plan_pca(&impossible_ordinary_rank, &AtomicBool::new(false)),
        Err(DspError::Invalid(message)) if message.contains("centered-data rank")
    ));
    let mut rejected = request.clone();
    rejected.max_block_bytes = max_block_bytes - 1;
    assert!(matches!(
        plan_pca(&rejected, &AtomicBool::new(false)),
        Err(DspError::Invalid(message)) if message.contains("PCA samples block")
    ));
    assert!(matches!(
        pca(input, &plan, &AtomicBool::new(true)),
        Err(DspError::Cancelled)
    ));
}
