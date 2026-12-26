// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Scratch file options, location checks, receipts, the tile index and cache keys.

use std::fs::File;
use std::path::{Path, PathBuf};

use rustfft::num_complex::Complex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::Result;
use dsplib_core::invalid;

/// Compression of each tile in an Arrow scratch file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ScratchCompression {
    /// Tiles are stored uncompressed.
    None,
    /// Tiles are compressed with LZ4 frames.
    Lz4,
    /// Tiles are compressed with Zstandard.
    Zstd,
}

/// Location and limits of an Arrow scratch file.
///
/// Only local, caller-configured scratch directories are accepted. Protected
/// roots identify source-data locations, which may not contain scratch output.
#[derive(Debug, Clone)]
pub struct ScratchOptions {
    /// Absolute directory for the scratch file, with no symbolic link among its
    /// ancestors. On Windows it must be on a local fixed drive, without reparse
    /// points.
    pub directory: PathBuf,
    /// File name inside `directory`: 1 to 128 ASCII letters, digits, `-`, `_`
    /// or `.`, without a leading or trailing `.`, and not a reserved device
    /// name.
    pub file_name: String,
    /// Source-data roots. At least one is required. `directory` must not lie
    /// inside one or contain one.
    pub protected_roots: Vec<PathBuf>,
    /// Largest number of time points per stored tile. Must be positive.
    pub tile_times: usize,
    /// Largest scratch file size in bytes. Must be positive.
    pub max_disk_bytes: u64,
    /// Largest size in bytes of one tile buffer. Must be positive.
    pub max_buffer_bytes: u64,
    /// Largest size in bytes of the axes, the tile index and each index
    /// array. Must be positive.
    pub max_metadata_bytes: u64,
    /// Compression of each stored tile.
    pub compression: ScratchCompression,
}

/// A manifest entry for one scratch file.
///
/// Records the path, size, completion status and, on Windows, file identity.
/// The path may identify another file by the time the caller reads this entry.
#[derive(Debug, Clone, Serialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
pub struct ScratchReceipt {
    /// Path of the scratch file.
    pub path: PathBuf,
    /// File size in bytes when the receipt was made.
    pub bytes: u64,
    /// Whether the sink finished the file.
    pub complete: bool,
    /// Serial number of the volume that holds the file.
    #[cfg(windows)]
    pub volume_serial_number: Option<u64>,
    /// The 128-bit file identifier on that volume.
    #[cfg(windows)]
    pub file_id: Option<[u8; 16]>,
}

pub(super) fn receipt(file: &File, path: &Path, complete: bool) -> Result<ScratchReceipt> {
    let metadata = file.metadata()?;
    #[cfg(windows)]
    let identity = {
        use std::os::windows::io::AsRawHandle;

        use windows_sys::Win32::Storage::FileSystem::{
            FILE_ID_INFO, FileIdInfo, GetFileInformationByHandleEx,
        };
        let mut info = std::mem::MaybeUninit::<FILE_ID_INFO>::uninit();
        // SAFETY: The File holds this live handle. Win32 initializes the complete
        // information structure on success. No pathname is reopened.
        if unsafe {
            GetFileInformationByHandleEx(
                file.as_raw_handle() as _,
                FileIdInfo,
                info.as_mut_ptr().cast(),
                std::mem::size_of::<FILE_ID_INFO>() as u32,
            )
        } == 0
        {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: GetFileInformationByHandleEx succeeded above. This retains
        // the full 128-bit identity that ReFS requires.
        unsafe { info.assume_init() }
    };
    Ok(ScratchReceipt {
        path: path.to_owned(),
        bytes: metadata.len(),
        complete,
        #[cfg(windows)]
        volume_serial_number: Some(identity.VolumeSerialNumber),
        #[cfg(windows)]
        file_id: Some(identity.FileId.Identifier),
    })
}

fn local_directory(path: &Path) -> Result<PathBuf> {
    if !path.is_absolute() {
        return Err(invalid("scratch directory must be absolute"));
    }
    for ancestor in path.ancestors() {
        let m = std::fs::symlink_metadata(ancestor)?;
        if !m.is_dir() || m.file_type().is_symlink() {
            return Err(invalid(
                "the scratch directory and its ancestors must be directories without symbolic links",
            ));
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if m.file_attributes() & 0x400 != 0 {
                return Err(invalid(
                    "the scratch directory or an ancestor is a reparse point",
                ));
            }
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use std::path::{Component, Prefix};
        let drive = match path.components().next() {
            Some(Component::Prefix(p)) => match p.kind() {
                Prefix::Disk(d) => d.to_ascii_uppercase(),
                _ => return Err(invalid("scratch must use a local drive path")),
            },
            _ => return Err(invalid("scratch must use a local drive path")),
        };
        let root = PathBuf::from(format!("{}:\\", char::from(drive)));
        let wide: Vec<u16> = root.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: `wide` ends with NUL and lives through this read-only Win32 call.
        if unsafe { windows_sys::Win32::Storage::FileSystem::GetDriveTypeW(wide.as_ptr()) } != 3 {
            return Err(invalid("scratch drive must be local fixed storage"));
        }
    }
    Ok(path.canonicalize()?)
}

pub(super) fn scratch_path(options: &ScratchOptions) -> Result<PathBuf> {
    if options.tile_times == 0
        || options.max_disk_bytes == 0
        || options.max_buffer_bytes == 0
        || options.max_metadata_bytes == 0
        || options.protected_roots.is_empty()
        || options.file_name.is_empty()
        || options.file_name.len() > 128
        || options.file_name.starts_with('.')
        || options.file_name.ends_with('.')
        || !options
            .file_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return Err(invalid(
            "a scratch file name, limit or list of protected roots is invalid",
        ));
    }
    let stem = options
        .file_name
        .split('.')
        .next()
        .unwrap_or("")
        .to_ascii_uppercase();
    if ["CON", "PRN", "AUX", "NUL"].contains(&stem.as_str())
        || (stem.len() == 4
            && (stem.starts_with("COM") || stem.starts_with("LPT"))
            && matches!(stem.as_bytes()[3], b'1'..=b'9'))
    {
        return Err(invalid("scratch filename is a reserved device name"));
    }
    let root = local_directory(&options.directory)?;
    for protected in &options.protected_roots {
        let source = protected.canonicalize()?;
        if root.starts_with(&source) || source.starts_with(&root) {
            return Err(invalid("scratch and source-data roots must be separate"));
        }
    }
    Ok(root.join(&options.file_name))
}

pub(super) fn arrow_error(error: impl std::fmt::Display) -> crate::DspError {
    crate::DspError::Kernel(format!("Arrow scratch: {error}"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub(super) struct Tile {
    pub(super) channel: usize,
    pub(super) frequency: usize,
    pub(super) frequencies: usize,
    pub(super) start: usize,
    pub(super) count: usize,
    pub(super) sha256: [u8; 32],
}

pub(super) fn coefficient_digest(values: &[Complex<f64>]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for v in values {
        hash.update(v.re.to_le_bytes());
        hash.update(v.im.to_le_bytes());
    }
    hash.finalize().into()
}

/// Returns the cache key of `input` and `description`, a SHA-256 digest in hexadecimal digits.
///
/// The description must name the whole transform: method, implementation, version,
/// wavelet, scaling, FFT length, boundaries, segment geometry and preprocessing.
pub fn time_frequency_cache_key(input: &[f64], description: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(b"dsplib-tf-scratch-v1\0");
    hash.update((description.len() as u64).to_le_bytes());
    hash.update(description);
    hash.update((input.len() as u64).to_le_bytes());
    for value in input {
        hash.update(value.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}
