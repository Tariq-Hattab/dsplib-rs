// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Finds the files of the dsplib test dataset.

use std::path::PathBuf;

use serde_json::Value;

/// The path of a dataset file, such as `eeg_filters/reference.json`.
///
/// `DSPLIB_TEST_DATA` is the folder of the dataset.
pub fn path(relative: &str) -> PathBuf {
    let root = std::env::var_os("DSPLIB_TEST_DATA")
        .expect("set DSPLIB_TEST_DATA to the folder of the test dataset, see docs/testing.md");
    let path = PathBuf::from(root).join(relative);
    assert!(path.is_file(), "{} does not exist", path.display());
    path
}

/// Reads a JSON file of the dataset with the arrays of its binary file.
///
/// Each array is a flat list. The last axis of its shape is contiguous.
pub fn json<T: serde::de::DeserializeOwned>(relative: &str) -> T {
    let path = path(relative);
    let text = std::fs::read(&path).expect("read the reference");
    let mut document: Value = serde_json::from_slice(&text).expect("parse the reference");
    if let Some(arrays) = document.get("arrays").cloned() {
        assert_eq!(arrays["dtype"], "<f8");
        let name = arrays["file"]
            .as_str()
            .expect("the name of the binary file");
        let bytes = std::fs::read(path.with_file_name(name)).expect("read the arrays");
        assert_eq!(
            arrays["count"],
            bytes.len() / 8,
            "{name} has another length"
        );
        insert_arrays(&mut document, &bytes);
    }
    serde_json::from_value(document).expect("the fields of the reference")
}

/// Replaces each `{"offset", "shape"}` object with the numbers at that place.
fn insert_arrays(value: &mut Value, bytes: &[u8]) {
    match value {
        Value::Object(fields) if fields.contains_key("offset") => {
            let index = |value: &Value| value.as_u64().expect("an index") as usize;
            let start = index(&fields["offset"]);
            let shape = fields["shape"].as_array().expect("a shape");
            let count: usize = shape.iter().map(index).product();
            *value = bytes[start * 8..(start + count) * 8]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&word| f64::from_le_bytes(word))
                .collect();
        }
        Value::Object(fields) => fields
            .values_mut()
            .for_each(|field| insert_arrays(field, bytes)),
        Value::Array(items) => items.iter_mut().for_each(|item| insert_arrays(item, bytes)),
        _ => {}
    }
}
