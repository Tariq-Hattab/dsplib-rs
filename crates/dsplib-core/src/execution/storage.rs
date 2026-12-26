// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Reads of scratch files at a given byte offset.
//!
//! On Windows and Unix, several threads can read one handle at the same time.

use std::fs::File;

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use std::os::windows::fs::FileExt;

/// Fills `bytes` from `file`, starting at byte `offset`.
///
/// # Errors
///
/// Returns the errors of the file, and an error when the file ends before `bytes` is full.
pub fn read_at(file: &File, offset: u64, mut bytes: &mut [u8]) -> std::io::Result<()> {
    let mut position = offset;
    while !bytes.is_empty() {
        #[cfg(windows)]
        let read = file.seek_read(bytes, position)?;
        #[cfg(unix)]
        let read = file.read_at(bytes, position)?;
        #[cfg(not(any(windows, unix)))]
        let read = {
            use std::io::{Read, Seek, SeekFrom};
            let mut handle = file;
            handle.seek(SeekFrom::Start(position))?;
            handle.read(bytes)?
        };
        if read == 0 {
            return Err(std::io::Error::other(
                "scratch read reached end of file early",
            ));
        }
        bytes = &mut bytes[read..];
        position += read as u64;
    }
    Ok(())
}
