// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Windowed access to the EEG samples in `tests/data`.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use dsplib::{DspError, SampleBlock, SampleSource, SampleWindow};

const CHANNELS: usize = 32;
const SAMPLES: usize = 1000;

/// A headerless file of planar little-endian `f64` values.
#[derive(Debug)]
pub struct F64File {
    channels: usize,
    samples: usize,
    file: File,
}

impl SampleSource for F64File {
    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock, DspError> {
        let end = window
            .start_sample
            .checked_add(window.sample_count)
            .filter(|end| *end <= self.samples)
            .ok_or_else(|| DspError::Invalid("window exceeds the decoded samples".into()))?;
        let mut samples = Vec::with_capacity(window.channels.len() * window.sample_count);
        let mut bytes = vec![0_u8; (end - window.start_sample) * 8];
        for &channel in &window.channels {
            if channel >= self.channels {
                return Err(DspError::Invalid(format!(
                    "channel {channel} is out of range"
                )));
            }
            let offset = (channel * self.samples + window.start_sample) * 8;
            self.file.seek(SeekFrom::Start(offset as u64))?;
            self.file.read_exact(&mut bytes)?;
            samples.extend(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&word| f64::from_le_bytes(word)),
            );
        }
        SampleBlock::new(
            window.channels.clone(),
            window.start_sample,
            window.sample_count,
            samples,
        )
    }

    fn channel_count(&self) -> usize {
        self.channels
    }

    fn sample_count(&self) -> usize {
        self.samples
    }
}

/// Opens the first 1000 samples of the 32 channels of `DA00100E.EDF`, in the units of the file.
pub fn open_samples() -> Result<F64File, DspError> {
    let file = File::open(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/eeg_recording_samples.f64"
    ))?;
    Ok(F64File {
        channels: CHANNELS,
        samples: SAMPLES,
        file,
    })
}
