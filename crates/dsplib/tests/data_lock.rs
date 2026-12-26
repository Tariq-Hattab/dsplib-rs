// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Every file under `tests/data` of each crate is in `tests/data/data-lock.json` of this crate,
//! with its size and checksum.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// The files in `directory` and in its subfolders.
fn files_under(directory: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(directory).expect("list a data folder") {
        let path = entry.expect("read a directory entry").path();
        if path.is_dir() {
            files.extend(files_under(&path));
        } else {
            files.push(path);
        }
    }
    files
}

#[test]
fn test_data_matches_its_lock() {
    let root = &Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let lock_path = "crates/dsplib/tests/data/data-lock.json";
    let lock: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join(lock_path)).expect("read the data lock"))
            .expect("parse the data lock");
    let entries = lock["files"].as_array().expect("the lock lists files");
    let mut locked = Vec::new();
    for entry in entries {
        let path = entry["path"].as_str().expect("each entry has a path");
        let generator = entry["generator"]
            .as_str()
            .expect("each file has a generator");
        assert!(root.join(generator).is_file(), "{path} needs {generator}");
        assert!(
            entry["toolboxes"].as_object().is_some_and(|versions| {
                !versions.is_empty()
                    && versions
                        .values()
                        .all(|v| v.as_str().is_some_and(|s| !s.is_empty()))
            }),
            "{path} needs package versions"
        );
        let bytes = std::fs::read(root.join(path)).unwrap_or_else(|_| panic!("read {path}"));
        assert_eq!(
            Some(bytes.len() as u64),
            entry["byteLength"].as_u64(),
            "{path} size"
        );
        let digest: String = Sha256::digest(&bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            Some(digest.as_str()),
            entry["sha256"].as_str(),
            "{path} checksum"
        );
        assert!(
            entry["compression"].is_null(),
            "{path} is compressed. This check reads only plain files"
        );
        assert!(entry["license"].is_string(), "{path} has a license");
        locked.push(path.to_owned());
    }
    let folders = std::fs::read_dir(root.join("crates"))
        .expect("list the crates")
        .map(|entry| {
            entry
                .expect("read a directory entry")
                .path()
                .join("tests/data")
        })
        .filter(|folder| folder.is_dir());
    for file in folders.flat_map(|folder| files_under(&folder)) {
        let path = file
            .strip_prefix(root)
            .expect("the file is in the repository");
        let path = path.to_string_lossy().replace('\\', "/");
        if path != lock_path {
            assert!(locked.contains(&path), "{path} is not in the data lock");
        }
    }
}
