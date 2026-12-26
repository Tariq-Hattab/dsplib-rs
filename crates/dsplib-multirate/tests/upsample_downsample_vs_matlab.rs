// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of `upsample` and `downsample` against MATLAB R2026a.

use dsplib_multirate::{DspError, Planar, downsample, upsample};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    channels: usize,
    signal: Vec<f64>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    factor: usize,
    phase: usize,
    upsample: Vec<f64>,
    downsample: Vec<f64>,
}

#[test]
fn both_match_matlab() {
    let reference: Reference = serde_json::from_str(include_str!(
        "data/upsample_downsample_reference_matlab.json"
    ))
    .expect("read the reference");
    assert_eq!(reference.cases.len(), 9);
    let input = Planar::new(&reference.signal, reference.channels).expect("two channels");
    for case in &reference.cases {
        let label = format!("factor {} phase {}", case.factor, case.phase);
        let up = upsample(input, case.factor, case.phase).expect("a valid factor");
        assert_eq!(up.channels(), reference.channels);
        assert_eq!(up.samples(), case.upsample, "{label}");
        let down = downsample(input, case.factor, case.phase);
        if case.downsample.is_empty() {
            assert!(matches!(down, Err(DspError::Invalid(_))), "{label}");
        } else {
            assert_eq!(
                down.expect("a valid factor").samples(),
                case.downsample,
                "{label}"
            );
        }
    }
}

#[test]
fn invalid_settings_are_errors() {
    let input = Planar::new(&[1.0, 2.0, 3.0], 1).expect("one channel");
    for (factor, phase) in [(0, 0), (1, 1), (3, 3)] {
        assert!(matches!(
            upsample(input, factor, phase),
            Err(DspError::Invalid(_))
        ));
        assert!(matches!(
            downsample(input, factor, phase),
            Err(DspError::Invalid(_))
        ));
    }
    assert!(matches!(
        upsample(input, usize::MAX, 0),
        Err(DspError::Invalid(_))
    ));
    let last = downsample(input, usize::MAX, 2).expect("the last sample");
    assert_eq!(last.samples(), [3.0]);
}
