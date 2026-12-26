// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Tests of `mem_layout` that use only the public API.

use dsplib_core::{Interleaved, Planar, PlanarBuf};

#[test]
fn aligned_reads_check_each_row_before_allocating_the_output() {
    use dsplib_core::{DspError, SampleBlock, SampleSource, SampleWindow, read_window_aligned};

    struct Source;
    impl SampleSource for Source {
        fn channel_count(&self) -> usize {
            2
        }
        fn sample_count(&self) -> usize {
            4
        }
        fn window_alignment(&self) -> usize {
            2
        }
        fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock, DspError> {
            let data = [1., 2., 3., 4., 5., 6., 7., 8.];
            Planar::new(&data, 2)?.read_window(window)
        }
    }

    let mut window = SampleWindow {
        channels: vec![0, 1],
        start_sample: 1,
        sample_count: 2,
    };
    let block = read_window_aligned(&mut Source, &window).unwrap();
    assert_eq!(block.samples, [2., 3., 6., 7.]);
    window.sample_count = usize::MAX / 2;
    assert!(read_window_aligned(&mut Source, &window).is_err());
}

#[test]
fn unaligned_reads_reject_a_different_channel_order() {
    use dsplib_core::{
        DspError, SampleBlock, SampleSource, SampleWindow, read_window_aligned,
        read_window_aligned_into,
    };
    struct Reversed;
    impl SampleSource for Reversed {
        fn channel_count(&self) -> usize {
            2
        }
        fn sample_count(&self) -> usize {
            1
        }
        fn read_window(&mut self, _: &SampleWindow) -> Result<SampleBlock, DspError> {
            SampleBlock::new(vec![1, 0], 0, 1, vec![9., 3.])
        }
    }
    let request = SampleWindow {
        channels: vec![0, 1],
        start_sample: 0,
        sample_count: 1,
    };
    let mut samples = vec![12.];
    assert!(read_window_aligned(&mut Reversed, &request).is_err());
    assert!(read_window_aligned_into(&mut Reversed, &request, &mut samples).is_err());
    assert_eq!(samples, [12.]);
}

#[test]
fn round_trips_through_interleaved_frames() {
    let interleaved = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
    let owned = Interleaved::new(&interleaved, 2).unwrap().to_planar();
    assert_eq!(owned.samples(), [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]);
    let block = owned.view();
    assert_eq!((block.channels(), block.frames()), (2, 3));
    assert_eq!(block.channel(1), [10.0, 20.0, 30.0]);
    assert_eq!(block.rows().len(), 2);
    assert_eq!(block.to_interleaved(), interleaved);
    assert_eq!(block.to_buf(), owned);
    assert!(Planar::new(owned.samples(), 4).is_err());
    assert!(Interleaved::new(&[], 2).is_err());
}

#[test]
fn rows_must_share_one_length() {
    let owned = PlanarBuf::from_rows([vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
    assert_eq!(owned.channel(1), [3.0, 4.0]);
    assert!(PlanarBuf::from_rows([vec![1.0], vec![2.0, 3.0]]).is_err());
    assert!(PlanarBuf::from_rows(Vec::<Vec<f64>>::new()).is_err());
}

#[test]
fn zero_buffer_checks_sample_and_byte_counts() {
    assert!(PlanarBuf::zeros(usize::MAX, 2).is_err());
    assert!(PlanarBuf::zeros(1, usize::MAX).is_err());
    let too_many = isize::MAX as usize / size_of::<f64>() + 1;
    assert!(PlanarBuf::zeros(1, too_many).is_err());
    assert_eq!(PlanarBuf::zeros(2, 3).unwrap().samples(), [0.0; 6]);
}

#[test]
fn deserializing_checks_the_shape() {
    let owned = PlanarBuf::from_rows([[1.0, 2.0], [3.0, 4.0]]).unwrap();
    let text = serde_json::to_string(&owned).unwrap();
    assert_eq!(text, r#"{"samples":[1.0,2.0,3.0,4.0],"channels":2}"#);
    assert_eq!(serde_json::from_str::<PlanarBuf>(&text).unwrap(), owned);
    assert!(serde_json::from_str::<PlanarBuf>(r#"{"samples":[1.0],"channels":2}"#).is_err());
}
