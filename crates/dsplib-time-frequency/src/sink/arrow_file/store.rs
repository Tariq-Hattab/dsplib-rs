// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The Arrow store: reads a finished scratch file through a bounded tile cache.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::{Array, Float64Array};
use arrow_ipc::reader::{FileReader, read_footer_length};
use arrow_schema::DataType;
use rustfft::num_complex::Complex;

use crate::sink::arrow_file::scratch::{
    ScratchOptions, ScratchReceipt, Tile, arrow_error, coefficient_digest, receipt, scratch_path,
};
use crate::sink::coefficient_sink::validate_complete;
use crate::{Result, TimeFrequencyMetadata};
use dsplib_core::execution::check_array_bytes;
use dsplib_core::invalid;

/// Settings of the decoded-tile cache of an [`ArrowTimeFrequencyStore`].
#[derive(Debug, Clone, Copy)]
pub struct CoefficientCacheOptions {
    /// Largest number of cached tiles. Zero turns the cache off.
    pub max_entries: usize,
    /// Largest total size in bytes of the cached tiles. Zero turns the cache
    /// off.
    pub max_bytes: u64,
    /// How long a tile stays in the cache after its last read. Must be
    /// positive when the cache is on.
    pub ttl: Duration,
}

struct CachedTile {
    index: usize,
    values: Arc<[Complex<f64>]>,
    touched: Instant,
}

/// Read access to a finished Arrow scratch file, with a bounded cache of
/// decoded tiles.
pub struct ArrowTimeFrequencyStore {
    reader: FileReader<File>,
    path: PathBuf,
    metadata: TimeFrequencyMetadata,
    tiles: Vec<Tile>,
    blocks: Vec<arrow_ipc::Block>,
    row_tiles: Vec<Vec<usize>>,
    cache_options: CoefficientCacheOptions,
    cache: VecDeque<CachedTile>,
    retained_bytes: u64,
    max_buffer_bytes: u64,
    /// Tile reads served from the cache.
    pub cache_hits: u64,
    /// Tile reads decoded from the file.
    pub cache_misses: u64,
}

impl ArrowTimeFrequencyStore {
    /// Opens a finished scratch file. Checks again that the storage is local, that the
    /// directory is outside the source-data roots and that the cache key is `expected_key`.
    /// Each tile is checked against its SHA-256 digest when it is decoded.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) in these cases:
    ///
    /// - `options` fails the checks of
    ///   [`ArrowTimeFrequencySink::new`](crate::ArrowTimeFrequencySink::new).
    /// - The cache is on with a zero `ttl`.
    /// - The file size is below 10 bytes or above `max_disk_bytes`.
    /// - The footer or an index array exceeds `max_metadata_bytes` or the file.
    /// - The file holds dictionary batches or has no batch index.
    /// - The format tag or the schema is wrong, or the key differs from `expected_key`.
    /// - The axes or the tile index are missing or invalid.
    /// - The batch count differs from the index.
    /// - A tile has an invalid geometry or exceeds `max_buffer_bytes`.
    /// - The tiles leave a gap, a duplicate or an incomplete row.
    ///
    /// Returns [`DspError::Io`](crate::DspError::Io) when the file
    /// cannot be opened or read. Returns
    /// [`DspError::Kernel`](crate::DspError::Kernel) when Arrow or
    /// JSON decoding fails.
    pub fn open(
        options: &ScratchOptions,
        expected_key: &str,
        cache: CoefficientCacheOptions,
    ) -> Result<Self> {
        let path = scratch_path(options)?;
        let mut open = OpenOptions::new();
        open.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            open.share_mode(1);
        }
        Self::from_file(open.open(&path)?, path, expected_key, options, cache)
    }

    pub(super) fn from_file(
        mut file: File,
        path: PathBuf,
        expected_key: &str,
        options: &ScratchOptions,
        cache_options: CoefficientCacheOptions,
    ) -> Result<Self> {
        if cache_options.max_entries > 0
            && cache_options.max_bytes > 0
            && cache_options.ttl.is_zero()
        {
            return Err(invalid("a coefficient cache needs a positive `ttl`"));
        }
        let len = file.metadata()?.len();
        if len < 10 || len > options.max_disk_bytes {
            return Err(invalid("scratch file size is outside its budget"));
        }
        let mut tail = [0; 10];
        dsplib_core::execution::storage::read_at(&file, len - 10, &mut tail)?;
        let footer_len = read_footer_length(tail).map_err(arrow_error)?;
        check_array_bytes(footer_len, 1, options.max_metadata_bytes, "Arrow footer")?;
        if footer_len as u64 > len - 10 {
            return Err(invalid("Arrow footer extends beyond file"));
        }
        let mut footer_bytes = vec![0; footer_len];
        dsplib_core::execution::storage::read_at(
            &file,
            len - 10 - footer_len as u64,
            &mut footer_bytes,
        )?;
        let footer = arrow_ipc::root_as_footer(&footer_bytes).map_err(arrow_error)?;
        if footer.dictionaries().is_some_and(|d| !d.is_empty()) {
            return Err(invalid("scratch dictionary batches are forbidden"));
        }
        let blocks: Vec<arrow_ipc::Block> = footer
            .recordBatches()
            .ok_or_else(|| invalid("scratch footer has no batch index"))?
            .iter()
            .copied()
            .collect();
        check_array_bytes(
            blocks.len(),
            std::mem::size_of::<arrow_ipc::Block>(),
            options.max_metadata_bytes,
            "Arrow block index",
        )?;
        file.seek(SeekFrom::Start(0))?;
        let reader = FileReader::try_new(file, None).map_err(arrow_error)?;
        let schema = reader.schema();
        let metadata = schema.metadata();
        if metadata.get("dsplib.format").map(String::as_str) != Some("tf-scratch-v1")
            || metadata.get("dsplib.key").map(String::as_str) != Some(expected_key)
            || schema.fields().len() != 2
            || schema
                .fields()
                .iter()
                .any(|f| f.data_type() != &DataType::Float64 || f.is_nullable())
        {
            return Err(invalid("scratch schema or cache identity differs"));
        }
        let axes: TimeFrequencyMetadata = serde_json::from_str(
            metadata
                .get("dsplib.axes")
                .ok_or_else(|| invalid("missing scratch axes"))?,
        )
        .map_err(arrow_error)?;
        axes.validate()?;
        let tiles: Vec<Tile> = serde_json::from_str(
            reader
                .custom_metadata()
                .get("dsplib.tiles")
                .ok_or_else(|| invalid("missing complete scratch index"))?,
        )
        .map_err(arrow_error)?;
        if tiles.len() != reader.num_batches() {
            return Err(invalid("scratch batch/index count differs"));
        }
        check_array_bytes(
            tiles.len(),
            384,
            options.max_metadata_bytes,
            "scratch index",
        )?;
        let rows = axes
            .channels
            .checked_mul(axes.frequencies_hz.len())
            .ok_or_else(|| invalid("scratch rows overflow"))?;
        check_array_bytes(
            rows,
            std::mem::size_of::<Vec<usize>>(),
            options.max_metadata_bytes,
            "scratch row index",
        )?;
        let references = tiles.iter().try_fold(0usize, |sum, tile| {
            sum.checked_add(tile.frequencies)
                .ok_or_else(|| invalid("scratch index references overflow"))
        })?;
        check_array_bytes(
            references,
            std::mem::size_of::<usize>() * 2,
            options.max_metadata_bytes,
            "scratch row references",
        )?;
        check_array_bytes(
            cache_options.max_entries,
            std::mem::size_of::<CachedTile>(),
            options.max_metadata_bytes,
            "scratch cache entries",
        )?;
        let mut row_tiles = vec![Vec::new(); rows];
        let mut next = vec![0; rows];
        for (i, tile) in tiles.iter().enumerate() {
            if tile.channel >= axes.channels
                || tile.frequencies == 0
                || tile
                    .frequency
                    .checked_add(tile.frequencies)
                    .is_none_or(|end| end > axes.frequencies_hz.len())
                || tile.count == 0
                || tile.count > options.tile_times
                || tile
                    .start
                    .checked_add(tile.count)
                    .is_none_or(|end| end > axes.times.count)
            {
                return Err(invalid("invalid scratch tile geometry"));
            }
            let values = tile
                .count
                .checked_mul(tile.frequencies)
                .ok_or_else(|| invalid("scratch tile values overflow"))?;
            check_array_bytes(values, 16, options.max_buffer_bytes, "decoded scratch tile")?;
            for frequency in tile.frequency..tile.frequency + tile.frequencies {
                let row = tile.channel * axes.frequencies_hz.len() + frequency;
                if tile.start != next[row] {
                    return Err(invalid("scratch index has a gap or duplicate"));
                }
                next[row] += tile.count;
                row_tiles[row].push(i);
            }
        }
        validate_complete(&axes, &next, false)?;
        Ok(Self {
            reader,
            path,
            metadata: axes,
            tiles,
            blocks,
            row_tiles,
            cache_options,
            cache: VecDeque::new(),
            retained_bytes: 0,
            max_buffer_bytes: options.max_buffer_bytes,
            cache_hits: 0,
            cache_misses: 0,
        })
    }

    /// The axes of the stored output.
    pub fn metadata(&self) -> &TimeFrequencyMetadata {
        &self.metadata
    }
    /// Returns a receipt for the scratch file, marked complete.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Io`](crate::DspError::Io) when the file
    /// size or, on Windows, the file identity cannot be read.
    pub fn receipt(&self) -> Result<ScratchReceipt> {
        receipt(self.reader.get_ref(), &self.path, true)
    }
    /// Bytes of decoded tiles held in the cache.
    pub fn retained_cache_bytes(&self) -> u64 {
        self.retained_bytes
    }
    /// Removes every tile from the cache.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.retained_bytes = 0;
    }

    // Checks every stored length before Arrow decompresses the tile. A compressed buffer
    // starts with its uncompressed length. A corrupt length must not cause a large
    // allocation.
    fn preflight_tile(&self, index: usize) -> Result<()> {
        let block = &self.blocks[index];
        let tile = &self.tiles[index];
        let values = tile.count * tile.frequencies;
        let offset = u64::try_from(block.offset()).map_err(arrow_error)?;
        let meta_len = usize::try_from(block.metaDataLength()).map_err(arrow_error)?;
        let body_len = u64::try_from(block.bodyLength()).map_err(arrow_error)?;
        check_array_bytes(meta_len, 1, self.max_buffer_bytes, "Arrow batch message")?;
        if body_len > self.max_buffer_bytes {
            return Err(invalid("encoded Arrow tile exceeds buffer budget"));
        }
        let file = self.reader.get_ref();
        let body_start = offset
            .checked_add(meta_len as u64)
            .ok_or_else(|| invalid("Arrow block offset overflows"))?;
        if body_start
            .checked_add(body_len)
            .is_none_or(|end| end > file.metadata().map_or(0, |m| m.len()))
        {
            return Err(invalid("Arrow block extends beyond file"));
        }
        let mut message_bytes = vec![0; meta_len];
        dsplib_core::execution::storage::read_at(file, offset, &mut message_bytes)?;
        if message_bytes.len() < 8 || message_bytes[..4] != [255; 4] {
            return Err(invalid("unexpected Arrow message framing"));
        }
        let message_len = usize::try_from(i32::from_le_bytes(
            message_bytes[4..8].try_into().map_err(arrow_error)?,
        ))
        .map_err(arrow_error)?;
        let end = 8usize
            .checked_add(message_len)
            .ok_or_else(|| invalid("Arrow message size overflows"))?;
        let message = arrow_ipc::root_as_message(
            message_bytes
                .get(8..end)
                .ok_or_else(|| invalid("Arrow message length is invalid"))?,
        )
        .map_err(arrow_error)?;
        let batch = message
            .header_as_record_batch()
            .ok_or_else(|| invalid("scratch block is not a record batch"))?;
        if batch.length() != values as i64 {
            return Err(invalid("Arrow tile length differs from index"));
        }
        let nodes = batch
            .nodes()
            .ok_or_else(|| invalid("Arrow field nodes missing"))?;
        if nodes.len() != 2
            || nodes
                .iter()
                .any(|node| node.length() != values as i64 || node.null_count() != 0)
        {
            return Err(invalid("Arrow scratch field lengths or null counts differ"));
        }
        let buffers = batch
            .buffers()
            .ok_or_else(|| invalid("Arrow buffers missing"))?;
        if buffers.len() != 4 {
            return Err(invalid("Arrow scratch buffer count differs"));
        }
        for (i, buffer) in buffers.iter().enumerate() {
            // Arrow 58 writes a validity bitmap also for an array without nulls. The
            // same check covers the bitmap and the values.
            let expected = if i.is_multiple_of(2) {
                values.div_ceil(8) as u64
            } else {
                values as u64 * 8
            };
            let start = u64::try_from(buffer.offset()).map_err(arrow_error)?;
            let count = u64::try_from(buffer.length()).map_err(arrow_error)?;
            if start.checked_add(count).is_none_or(|end| end > body_len) {
                return Err(invalid("Arrow buffer extends beyond tile body"));
            }
            if i.is_multiple_of(2) && count == 0 {
                continue;
            }
            if batch.compression().is_some() {
                if count < 8 {
                    return Err(invalid("compressed Arrow buffer has no size prefix"));
                }
                let mut prefix = [0; 8];
                dsplib_core::execution::storage::read_at(file, body_start + start, &mut prefix)?;
                let uncompressed = i64::from_le_bytes(prefix);
                if uncompressed != expected as i64 && !(uncompressed == -1 && count - 8 == expected)
                {
                    return Err(invalid(
                        "compressed Arrow allocation length differs from tile",
                    ));
                }
            } else if count != expected {
                return Err(invalid("Arrow coefficient buffer length differs"));
            }
        }
        Ok(())
    }

    fn tile(&mut self, index: usize) -> Result<Arc<[Complex<f64>]>> {
        let now = Instant::now();
        // The least recently read tile comes first. Stop at the first unexpired tile.
        while let Some(oldest) = self.cache.front()
            && now.duration_since(oldest.touched) >= self.cache_options.ttl
        {
            self.retained_bytes -= oldest.values.len() as u64 * 16;
            self.cache.pop_front();
        }
        if let Some(position) = self.cache.iter().position(|entry| entry.index == index) {
            let mut entry = self
                .cache
                .remove(position)
                .ok_or_else(|| invalid("cache entry disappeared"))?;
            entry.touched = now;
            let values = entry.values.clone();
            self.cache.push_back(entry);
            self.cache_hits = self.cache_hits.saturating_add(1);
            return Ok(values);
        }
        self.cache_misses = self.cache_misses.saturating_add(1);
        self.preflight_tile(index)?;
        self.reader.set_index(index).map_err(arrow_error)?;
        let batch = self
            .reader
            .next()
            .ok_or_else(|| invalid("scratch batch is missing"))?
            .map_err(arrow_error)?;
        let tile = &self.tiles[index];
        if batch.num_rows() != tile.count * tile.frequencies
            || batch.num_columns() != 2
            || batch.columns().iter().any(|a| a.null_count() != 0)
        {
            return Err(invalid("scratch tile schema/length differs"));
        }
        let real = batch
            .column(0)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| invalid("scratch real column differs"))?;
        let imag = batch
            .column(1)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| invalid("scratch imag column differs"))?;
        let values: Arc<[Complex<f64>]> = real
            .values()
            .iter()
            .zip(imag.values().iter())
            .map(|(&re, &im)| Complex::new(re, im))
            .collect::<Vec<_>>()
            .into();
        if values
            .iter()
            .any(|value| !value.re.is_finite() || !value.im.is_finite())
        {
            return Err(invalid("scratch coefficients are not finite"));
        }
        if coefficient_digest(&values) != tile.sha256 {
            return Err(invalid("scratch coefficient checksum differs"));
        }
        let bytes = values.len() as u64 * 16;
        if self.cache_options.max_entries > 0 && bytes <= self.cache_options.max_bytes {
            while self.cache.len() >= self.cache_options.max_entries
                || self.retained_bytes > self.cache_options.max_bytes - bytes
            {
                if let Some(old) = self.cache.pop_front() {
                    self.retained_bytes -= old.values.len() as u64 * 16;
                } else {
                    break;
                }
            }
            self.cache.push_back(CachedTile {
                index,
                values: values.clone(),
                touched: now,
            });
            self.retained_bytes += bytes;
        }
        Ok(values)
    }

    /// Reads the coefficients of one row at `times` into `into`. It decodes only the tiles
    /// that overlap `times`.
    ///
    /// # Errors
    ///
    /// Returns [`DspError::Invalid`](crate::DspError::Invalid) when
    /// `channel` or `frequency` is out of range, when `times` is reversed or
    /// ends past the time count, when `into` differs in length from `times`,
    /// when the region exceeds `max_buffer_bytes`, or when a stored tile has
    /// an invalid layout, a non-finite value or a checksum that differs.
    /// Returns [`DspError::Io`](crate::DspError::Io) when a read
    /// fails. Returns [`DspError::Kernel`](crate::DspError::Kernel)
    /// when Arrow decoding fails.
    pub fn read_row_into(
        &mut self,
        channel: usize,
        frequency: usize,
        times: Range<usize>,
        into: &mut [Complex<f64>],
    ) -> Result<()> {
        if channel >= self.metadata.channels
            || frequency >= self.metadata.frequencies_hz.len()
            || times.start > times.end
            || times.end > self.metadata.times.count
            || times.len() != into.len()
        {
            return Err(invalid("invalid scratch result region"));
        }
        check_array_bytes(
            into.len(),
            16,
            self.max_buffer_bytes,
            "scratch result region",
        )?;
        let row = channel * self.metadata.frequencies_hz.len() + frequency;
        let first = self.row_tiles[row]
            .partition_point(|&i| self.tiles[i].start + self.tiles[i].count <= times.start);
        let last = self.row_tiles[row].partition_point(|&i| self.tiles[i].start < times.end);
        for position in first..last {
            let index = self.row_tiles[row][position];
            let tile_start = self.tiles[index].start;
            let start = tile_start.max(times.start);
            let end = (tile_start + self.tiles[index].count).min(times.end);
            let row_offset = (frequency - self.tiles[index].frequency) * self.tiles[index].count;
            let values = self.tile(index)?;
            into[start - times.start..end - times.start].copy_from_slice(
                &values[row_offset + start - tile_start..row_offset + end - tile_start],
            );
        }
        Ok(())
    }
}
