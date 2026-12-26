// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The Arrow sink: writes coefficient tiles to a new scratch file.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{Float64Array, RecordBatch};
use arrow_ipc::CompressionType;
use arrow_ipc::writer::{FileWriter, IpcWriteOptions};
use arrow_schema::{DataType, Field, Schema};
use rustfft::num_complex::Complex;

use crate::sink::arrow_file::scratch::{
    ScratchCompression, ScratchOptions, ScratchReceipt, Tile, arrow_error, coefficient_digest,
    receipt, scratch_path,
};
use crate::sink::arrow_file::store::{ArrowTimeFrequencyStore, CoefficientCacheOptions};
use crate::sink::coefficient_sink::{validate_complete, validate_row};
use crate::{Result, TimeFrequencyMetadata, TimeFrequencySink};
use dsplib_core::execution::check_array_bytes;
use dsplib_core::invalid;

struct LimitedFile {
    file: File,
    written: u64,
    limit: u64,
}
impl Write for LimitedFile {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if (bytes.len() as u64)
            .checked_add(self.written)
            .is_none_or(|n| n > self.limit)
        {
            return Err(std::io::Error::other("scratch disk budget exhausted"));
        }
        let n = self.file.write(bytes)?;
        self.written += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.file.flush()
    }
}

/// A [`TimeFrequencySink`] that writes coefficient tiles to a new local Arrow
/// IPC file. [`TimeFrequencySink::begin`] creates the file and fails when the
/// path exists.
pub struct ArrowTimeFrequencySink {
    options: ScratchOptions,
    key: String,
    path: PathBuf,
    writer: Option<FileWriter<LimitedFile>>,
    metadata: Option<TimeFrequencyMetadata>,
    next_times: Vec<usize>,
    tiles: Vec<Tile>,
    complete: bool,
    creation_receipt: Option<ScratchReceipt>,
    failed: bool,
}

impl ArrowTimeFrequencySink {
    /// Builds a sink for the file that `options` describes, tagged with `cache_key`.
    ///
    /// The file is created later, by [`TimeFrequencySink::begin`].
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `cache_key` is not 64 hexadecimal digits, when a field of `options`
    /// breaks its rule (see [`ScratchOptions`]), when the scratch directory
    /// and a protected root overlap, or when one tile exceeds
    /// `max_buffer_bytes`. Returns [`DspError::Io`](crate::DspError::Io)
    /// when the directory or a protected root cannot be read or resolved.
    pub fn new(options: ScratchOptions, cache_key: String) -> Result<Self> {
        if cache_key.len() != 64 || !cache_key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(invalid(
                "a cache key must be a SHA-256 digest of 64 hexadecimal digits",
            ));
        }
        let path = scratch_path(&options)?;
        check_array_bytes(
            options.tile_times,
            16,
            options.max_buffer_bytes,
            "Arrow coefficient tile",
        )?;
        Ok(Self {
            options,
            key: cache_key,
            path,
            writer: None,
            metadata: None,
            next_times: Vec::new(),
            tiles: Vec::new(),
            complete: false,
            creation_receipt: None,
            failed: false,
        })
    }

    /// The path of the scratch file.
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn append_tile(&mut self, tile: Tile, values: &[Complex<f64>]) -> Result<()> {
        check_array_bytes(
            self.tiles.len() + 1,
            384,
            self.options.max_metadata_bytes,
            "scratch tile index",
        )?;
        check_array_bytes(
            values.len(),
            16,
            self.options.max_buffer_bytes,
            "Arrow rectangular tile",
        )?;
        let real: Float64Array = values.iter().map(|v| v.re).collect();
        let imag: Float64Array = values.iter().map(|v| v.im).collect();
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| invalid("missing scratch writer"))?;
        let batch = RecordBatch::try_new(
            writer.schema().clone(),
            vec![Arc::new(real), Arc::new(imag)],
        )
        .map_err(arrow_error)?;
        if let Err(error) = writer.write(&batch) {
            self.failed = true;
            return Err(arrow_error(error));
        }
        self.tiles.push(tile);
        Ok(())
    }

    /// Returns a receipt for the scratch file.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// the file was not created. Returns
    /// [`DspError::Io`](crate::DspError::Io) when the file size or,
    /// on Windows, the file identity cannot be read.
    pub fn receipt(&self) -> Result<ScratchReceipt> {
        if let Some(writer) = &self.writer {
            receipt(&writer.get_ref().file, &self.path, self.complete)
        } else {
            self.creation_receipt
                .clone()
                .ok_or_else(|| invalid("scratch was not successfully created"))
        }
    }

    /// Returns a store that reads the finished file through the same file handle.
    /// The store keeps the handle open. Errors and dropping the sink leave the file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// the sink is not finished. Returns
    /// [`DspError::Kernel`](crate::DspError::Kernel) when the Arrow
    /// writer cannot release the file. Otherwise returns the file and cache
    /// checks of [`ArrowTimeFrequencyStore::open`].
    pub fn into_store(mut self, cache: CoefficientCacheOptions) -> Result<ArrowTimeFrequencyStore> {
        if !self.complete {
            return Err(invalid("scratch result is incomplete"));
        }
        let file = self
            .writer
            .take()
            .ok_or_else(|| invalid("missing scratch writer"))?
            .into_inner()
            .map_err(arrow_error)?
            .file;
        ArrowTimeFrequencyStore::from_file(file, self.path, &self.key, &self.options, cache)
    }
}

impl TimeFrequencySink for ArrowTimeFrequencySink {
    fn tile_times(&self) -> usize {
        self.options.tile_times
    }

    fn begin(&mut self, metadata: &TimeFrequencyMetadata) -> Result<()> {
        if self.writer.is_some() || self.metadata.is_some() {
            return Err(invalid("scratch sink has already begun"));
        }
        metadata.validate()?;
        let rows = metadata.channels * metadata.frequencies_hz.len();
        check_array_bytes(
            rows,
            std::mem::size_of::<usize>(),
            self.options.max_metadata_bytes,
            "scratch row cursors",
        )?;
        let meta = serde_json::to_string(metadata).map_err(arrow_error)?;
        if meta.len() as u64 > self.options.max_metadata_bytes {
            return Err(invalid("scratch axes exceed metadata budget"));
        }
        let schema = Arc::new(Schema::new_with_metadata(
            vec![
                Field::new("real", DataType::Float64, false),
                Field::new("imag", DataType::Float64, false),
            ],
            HashMap::from([
                ("dsplib.format".into(), "tf-scratch-v1".into()),
                ("dsplib.key".into(), self.key.clone()),
                ("dsplib.axes".into(), meta),
            ]),
        ));
        let compression = match self.options.compression {
            ScratchCompression::None => None,
            ScratchCompression::Lz4 => Some(CompressionType::LZ4_FRAME),
            ScratchCompression::Zstd => Some(CompressionType::ZSTD),
        };
        let ipc = IpcWriteOptions::default()
            .try_with_compression(compression)
            .map_err(arrow_error)?;
        let mut open = OpenOptions::new();
        open.read(true).write(true).create_new(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            open.share_mode(1);
        }
        let file = open.open(&self.path)?;
        self.creation_receipt = Some(receipt(&file, &self.path, false)?);
        // `create_new` never opens an existing file. A failure below leaves the new
        // file in place.
        let writer = FileWriter::try_new_with_options(
            LimitedFile {
                file,
                written: 0,
                limit: self.options.max_disk_bytes,
            },
            &schema,
            ipc,
        )
        .map_err(arrow_error)?;
        self.writer = Some(writer);
        self.metadata = Some(metadata.clone());
        self.next_times = vec![0; rows];
        Ok(())
    }

    fn write_row(
        &mut self,
        channel: usize,
        frequency: usize,
        start: usize,
        values: &[Complex<f64>],
    ) -> Result<()> {
        let m = self
            .metadata
            .as_ref()
            .ok_or_else(|| invalid("scratch sink has not begun"))?;
        let row = validate_row(
            m,
            &self.next_times,
            self.complete || self.failed,
            channel,
            frequency,
            start,
            values,
        )?;
        for (offset, part) in values.chunks(self.options.tile_times).enumerate() {
            let tile = Tile {
                channel,
                frequency,
                frequencies: 1,
                start: start + offset * self.options.tile_times,
                count: part.len(),
                sha256: coefficient_digest(part),
            };
            if let Err(error) = self.append_tile(tile, part) {
                self.failed = true;
                return Err(error);
            }
        }
        self.next_times[row] += values.len();
        Ok(())
    }

    fn write_tile(
        &mut self,
        channel: usize,
        frequency: usize,
        start: usize,
        count: usize,
        values: &[Complex<f64>],
    ) -> Result<()> {
        if count == 0
            || count > self.options.tile_times
            || values.is_empty()
            || !values.len().is_multiple_of(count)
        {
            return Err(invalid("invalid Arrow rectangular tile"));
        }
        let frequencies = values.len() / count;
        let m = self
            .metadata
            .as_ref()
            .ok_or_else(|| invalid("scratch sink has not begun"))?;
        for (offset, row) in values.chunks_exact(count).enumerate() {
            validate_row(
                m,
                &self.next_times,
                self.complete || self.failed,
                channel,
                frequency
                    .checked_add(offset)
                    .ok_or_else(|| invalid("tile frequencies overflow"))?,
                start,
                row,
            )?;
        }
        let first_row = channel * m.frequencies_hz.len() + frequency;
        let tile = Tile {
            channel,
            frequency,
            frequencies,
            start,
            count,
            sha256: coefficient_digest(values),
        };
        if let Err(error) = self.append_tile(tile, values) {
            self.failed = true;
            return Err(error);
        }
        for next in &mut self.next_times[first_row..first_row + frequencies] {
            *next += count;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        let m = self
            .metadata
            .as_ref()
            .ok_or_else(|| invalid("scratch sink has not begun"))?;
        validate_complete(m, &self.next_times, self.complete || self.failed)?;
        let index = serde_json::to_string(&self.tiles).map_err(arrow_error)?;
        if index.len() as u64 > self.options.max_metadata_bytes {
            return Err(invalid("scratch index exceeds metadata budget"));
        }
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| invalid("missing scratch writer"))?;
        writer.write_metadata("dsplib.tiles", index);
        if let Err(error) = writer.finish() {
            self.failed = true;
            return Err(arrow_error(error));
        }
        if let Err(error) = writer.get_mut().file.sync_all() {
            self.failed = true;
            return Err(error.into());
        }
        self.complete = true;
        Ok(())
    }
}
