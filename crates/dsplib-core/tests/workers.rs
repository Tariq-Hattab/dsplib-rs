// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of `execution::workers` that use only the public API.

use dsplib_core::execution::workers::{keep_samples, streams_past_caches};
use dsplib_core::{DspError, Planar, job_frames, map_parallel, set_job_bytes, split_reduce};

#[test]
fn job_sizes_cover_fractional_samples_and_large_limits() {
    let input = Planar::new(&[1.0, 2.0], 1).unwrap();
    set_job_bytes(1);
    let copy = input.to_buf();
    set_job_bytes(usize::MAX);
    let streams = streams_past_caches(1);
    let frames = job_frames(usize::MAX);
    set_job_bytes(0);
    assert_eq!(copy.samples(), input.samples());
    assert!(!streams);
    assert_eq!(frames, 64);
    let count = split_reduce(0..usize::MAX, usize::MAX / 2 + 1, |r| r.len(), |a, b| a + b);
    assert_eq!(count.unwrap(), usize::MAX);
}

#[test]
fn sampling_rejects_zero_stride_before_writing() {
    let input = Planar::new(&[1.0, 2.0, 3.0], 1).unwrap();
    let mut output = vec![4.0];
    assert!(keep_samples(input, (0, 0), &mut output).is_err());
    assert_eq!(output, [4.0]);
    assert_eq!(keep_samples(input, (2, 0), &mut output).unwrap(), 2);
    assert_eq!(output, [1.0, 3.0]);
}

#[test]
fn order_is_kept_and_errors_are_returned() {
    let items: Vec<usize> = (0..100).collect();
    let doubled = map_parallel(&items, |v| Ok::<_, DspError>(v * 2)).unwrap();
    assert_eq!(doubled, (0..100).map(|v| v * 2).collect::<Vec<_>>());
    let failing = map_parallel(&items, |v| {
        if *v == 37 {
            Err(dsplib_core::DspError::Invalid("37".into()))
        } else {
            Ok(*v)
        }
    });
    assert!(failing.is_err());
}
