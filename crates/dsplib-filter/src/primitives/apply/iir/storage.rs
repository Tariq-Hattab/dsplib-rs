// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Storage for filter intermediates and results, in memory or in temporary files.
//!
//! Disk buffers use positioned reads and writes on one handle per channel, so readers
//! share no cursor. The system releases each file when its last handle closes.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::primitives::apply::iir::plan::checked_block_values;
use crate::primitives::apply::lanes::{deinterleave, extract_lane, insert_lane, interleave};
use crate::{DspError, Result};
use dsplib_core::execution::storage::read_at;
use dsplib_core::invalid;
use dsplib_core::stream::{SampleBlock, SampleSource, SampleWindow};

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;

/// The bytes of one little-endian f64 value.
const VALUE_BYTES: usize = 8;

// Windows opens a new file with sharing disabled and FILE_FLAG_DELETE_ON_CLOSE.
// The temporary name can be visible until the last handle closes.
#[cfg(windows)]
fn scratch_file(directory: &Path) -> std::io::Result<File> {
    tempfile::tempfile_in(directory)
}

// Request an unnamed inode directly. `tempfile_in` on Unix may fall back to
// creating a named file and unlinking it by path. O_EXCL also forbids linking
// this inode into a directory later.
#[cfg(target_os = "linux")]
fn scratch_file(directory: &Path) -> std::io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;

    File::options()
        .read(true)
        .write(true)
        .mode(0o600)
        .custom_flags(libc::O_TMPFILE | libc::O_EXCL)
        .open(directory)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn scratch_file(_directory: &Path) -> std::io::Result<File> {
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "IIR disk storage requires Windows or Linux with O_TMPFILE support",
    ))
}

fn encode(values: &[f64], bytes: &mut Vec<u8>) {
    bytes.clear();
    bytes.reserve(values.len() * VALUE_BYTES);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
}

fn decode(bytes: &[u8], values: &mut [f64]) {
    for (slot, &word) in values.iter_mut().zip(bytes.as_chunks::<VALUE_BYTES>().0) {
        *slot = f64::from_le_bytes(word);
    }
}

fn write_at(file: &File, offset: u64, mut bytes: &[u8]) -> std::io::Result<()> {
    let mut position = offset;
    while !bytes.is_empty() {
        #[cfg(windows)]
        let written = file.seek_write(bytes, position)?;
        #[cfg(unix)]
        let written = file.write_at(bytes, position)?;
        #[cfg(not(any(windows, unix)))]
        let written = {
            use std::io::{Seek, SeekFrom};
            let mut handle = file;
            handle.seek(SeekFrom::Start(position))?;
            handle.write(bytes)?
        };
        if written == 0 {
            return Err(std::io::Error::other("scratch write made no progress"));
        }
        bytes = &bytes[written..];
        position += written as u64;
    }
    Ok(())
}

/// A completed result of one channel, in memory or in a temporary file.
/// `offset` skips the padding before the samples.
#[derive(Debug)]
pub(crate) enum StoredSamples {
    Memory {
        values: Vec<f64>,
        offset: usize,
        count: usize,
    },
    Disk {
        file: File,
        offset: usize,
        count: usize,
    },
}

impl StoredSamples {
    pub(crate) fn sample_count(&self) -> usize {
        match self {
            Self::Memory { count, .. } | Self::Disk { count, .. } => *count,
        }
    }

    /// Borrows a reader. Several readers may exist at once.
    ///
    /// A result in memory is borrowed with no copy, and a disk result uses
    /// positioned reads. Neither needs a lock or a private cursor.
    pub(crate) fn open_source(&self, max_block_bytes: u64) -> Box<dyn SampleSource + '_> {
        Box::new(StoredReader {
            stored: self,
            max_block_bytes,
        })
    }

    /// Fills the buffer `into` with `into.len()` samples starting at `start`.
    pub(crate) fn read_into(
        &self,
        start: usize,
        into: &mut [f64],
        bytes: &mut Vec<u8>,
    ) -> Result<()> {
        match self {
            Self::Memory { values, offset, .. } => {
                into.copy_from_slice(&values[offset + start..offset + start + into.len()]);
                Ok(())
            }
            Self::Disk { file, offset, .. } => {
                bytes.clear();
                bytes.resize(into.len() * VALUE_BYTES, 0);
                read_at(file, ((offset + start) * VALUE_BYTES) as u64, bytes)?;
                decode(bytes, into);
                Ok(())
            }
        }
    }
}

struct StoredReader<'a> {
    stored: &'a StoredSamples,
    max_block_bytes: u64,
}

impl SampleSource for StoredReader<'_> {
    fn channel_count(&self) -> usize {
        1
    }

    fn sample_count(&self) -> usize {
        self.stored.sample_count()
    }

    fn read_window(&mut self, window: &SampleWindow) -> Result<SampleBlock> {
        let count = self.stored.sample_count();
        if window.channels != [0] {
            return Err(invalid("a filtered result exposes exactly channel 0"));
        }
        let fits = window
            .start_sample
            .checked_add(window.sample_count)
            .is_some_and(|end| end <= count);
        if !fits {
            return Err(invalid(format!(
                "window {}..+{} exceeds the {count} filtered samples",
                window.start_sample, window.sample_count
            )));
        }
        checked_block_values(
            window.sample_count,
            1,
            self.max_block_bytes,
            "filtered read window",
        )?;
        let mut samples = vec![0.0; window.sample_count];
        let mut bytes = Vec::new();
        self.stored
            .read_into(window.start_sample, &mut samples, &mut bytes)
            .map_err(|error| invalid(format!("filtered result could not be read: {error}")))?;
        SampleBlock::new(
            window.channels.clone(),
            window.start_sample,
            window.sample_count,
            samples,
        )
    }
}

/// One padded intermediate per lane, each of which becomes that lane's result.
pub(crate) enum LaneStore {
    Memory(Vec<Vec<f64>>),
    Disk {
        files: Vec<File>,
        bytes: Vec<u8>,
        values: Vec<f64>,
    },
}

impl std::fmt::Debug for LaneStore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Memory(lanes) => formatter
                .debug_struct("LaneStore::Memory")
                .field("lanes", &lanes.len())
                .finish(),
            Self::Disk { files, .. } => formatter
                .debug_struct("LaneStore::Disk")
                .field("lanes", &files.len())
                .finish(),
        }
    }
}

impl LaneStore {
    /// Creates `lanes` buffers of `samples` values each, in memory or in one file each.
    ///
    /// A file gets its full size at the start, so every later write lands inside it.
    pub(crate) fn new(
        lanes: usize,
        samples: usize,
        resident: bool,
        directory: &Path,
    ) -> Result<Self> {
        if resident {
            return Ok(Self::Memory(
                (0..lanes).map(|_| vec![0.0; samples]).collect(),
            ));
        }
        let length = u64::try_from(samples)
            .ok()
            .and_then(|n| n.checked_mul(VALUE_BYTES as u64))
            .ok_or_else(|| DspError::Invalid("scratch length overflows".into()))?;
        let files = (0..lanes)
            .map(|_| {
                let file = scratch_file(directory)?;
                file.set_len(length)?;
                Ok(file)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::Disk {
            files,
            bytes: Vec::new(),
            values: Vec::new(),
        })
    }

    fn lanes(&self) -> usize {
        match self {
            Self::Memory(lanes) => lanes.len(),
            Self::Disk { files, .. } => files.len(),
        }
    }

    /// Writes the interleaved `block` to every lane, from position `start`.
    pub(crate) fn scatter(&mut self, start: usize, block: &[f64]) -> Result<()> {
        let lanes = self.lanes();
        let take = block.len() / lanes;
        match self {
            Self::Memory(buffers) => {
                deinterleave(buffers, start, block);
                Ok(())
            }
            Self::Disk {
                files,
                bytes,
                values,
            } => {
                values.resize(take, 0.0);
                for (lane, file) in files.iter().enumerate() {
                    extract_lane(block, lanes, lane, values);
                    encode(values, bytes);
                    write_at(file, (start * VALUE_BYTES) as u64, bytes)?;
                }
                Ok(())
            }
        }
    }

    /// Reads every lane from position `start` into the interleaved `block`.
    pub(crate) fn gather(&mut self, start: usize, block: &mut [f64]) -> Result<()> {
        let lanes = self.lanes();
        let take = block.len() / lanes;
        match self {
            Self::Memory(buffers) => {
                interleave(buffers, start, block);
                Ok(())
            }
            Self::Disk {
                files,
                bytes,
                values,
            } => {
                values.resize(take, 0.0);
                bytes.resize(take * VALUE_BYTES, 0);
                for (lane, file) in files.iter().enumerate() {
                    read_at(file, (start * VALUE_BYTES) as u64, bytes)?;
                    decode(bytes, values);
                    insert_lane(block, lanes, lane, values);
                }
                Ok(())
            }
        }
    }

    /// Copies `into.len()` values of one lane from position `start`.
    pub(crate) fn read(&mut self, lane: usize, start: usize, into: &mut [f64]) -> Result<()> {
        match self {
            Self::Memory(buffers) => {
                into.copy_from_slice(&buffers[lane][start..start + into.len()]);
                Ok(())
            }
            Self::Disk { files, bytes, .. } => {
                bytes.resize(into.len() * VALUE_BYTES, 0);
                read_at(&files[lane], (start * VALUE_BYTES) as u64, bytes)?;
                decode(bytes, into);
                Ok(())
            }
        }
    }

    /// Overwrites one lane from position `start` with `values`.
    pub(crate) fn write(&mut self, lane: usize, start: usize, values: &[f64]) -> Result<()> {
        match self {
            Self::Memory(buffers) => {
                buffers[lane][start..start + values.len()].copy_from_slice(values);
                Ok(())
            }
            Self::Disk { files, bytes, .. } => {
                encode(values, bytes);
                write_at(&files[lane], (start * VALUE_BYTES) as u64, bytes)?;
                Ok(())
            }
        }
    }

    /// Turns every lane into a result of `count` samples from `offset`. Disk
    /// results are flushed to stable storage.
    pub(crate) fn finish(self, offset: usize, count: usize) -> Result<Vec<StoredSamples>> {
        match self {
            Self::Memory(buffers) => Ok(buffers
                .into_iter()
                .map(|values| StoredSamples::Memory {
                    values,
                    offset,
                    count,
                })
                .collect()),
            Self::Disk { files, .. } => files
                .into_iter()
                .map(|file| {
                    file.sync_all()?;
                    Ok(StoredSamples::Disk {
                        file,
                        offset,
                        count,
                    })
                })
                .collect(),
        }
    }
}

/// Writes a stored result as little-endian `f64`, one block per write call.
pub(crate) fn export_le<W: Write>(
    stored: &StoredSamples,
    writer: &mut W,
    block_samples: usize,
    max_block_bytes: u64,
) -> Result<()> {
    let count = stored.sample_count();
    let block_samples = block_samples.min(count).max(1);
    checked_block_values(block_samples, 1, max_block_bytes, "export block")?;
    let mut values = vec![0.0; block_samples];
    let mut bytes = Vec::with_capacity(block_samples * VALUE_BYTES);
    let mut scratch = Vec::new();
    let mut start = 0;
    while start < count {
        let take = block_samples.min(count - start);
        stored.read_into(start, &mut values[..take], &mut scratch)?;
        encode(&values[..take], &mut bytes);
        writer.write_all(&bytes)?;
        start += take;
    }
    Ok(())
}
