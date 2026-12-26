// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Finds the files of the dsplib test dataset.

use std::path::PathBuf;

use std::sync::LazyLock;

use serde_json::Value;
use sha2::{Digest, Sha256};

const SAMPLES_SHA256: &str = "0826df49c26ed25ec870d415c8adbc6bfee0bf14e959802514bbff34f556cc25";
const EEG_METADATA: &str = "signals/eeg/metadata.json";

/// The external dataset root, separate from the bundled test files.
pub fn root() -> PathBuf {
    PathBuf::from(
        std::env::var_os("DSPLIB_TEST_DATA")
            .expect("set DSPLIB_TEST_DATA to the folder of the test dataset, see docs/testing.md"),
    )
}

/// The path of a dataset file, such as `filter/fir/reference.json`.
pub fn path(relative: &str) -> PathBuf {
    let path = root().join(relative);
    assert!(path.is_file(), "{} does not exist", path.display());
    path
}

/// Validate the shared recording once per test binary.
static EEG: LazyLock<PathBuf> = LazyLock::new(|| {
    let metadata: Value = json(EEG_METADATA);
    let digest = metadata["samples_file"]["sha256"]
        .as_str()
        .expect("EEG digest");
    assert_eq!(digest, SAMPLES_SHA256);
    let samples = path("signals/eeg/samples.f64");
    let bytes = std::fs::read(&samples).expect("read the decoded samples");
    assert_eq!(format!("{:x}", Sha256::digest(&bytes)), digest);
    samples
});

/// Opens an independent reader for the verified EEG signal.
pub fn open_samples() -> Result<crate::common::F64File, dsplib::DspError> {
    crate::common::open_samples(&*EEG)
}

/// Reads a JSON file of the dataset with the arrays of its binary file.
///
/// Each array is a flat list. The last axis of its shape is contiguous.
pub fn json<T: serde::de::DeserializeOwned>(relative: &str) -> T {
    let path = path(relative);
    let text = std::fs::read(&path).expect("read the reference");
    let mut document: Value = serde_json::from_slice(&text).expect("parse the reference");
    if relative != EEG_METADATA {
        assert_eq!(
            document["samples_sha256"], SAMPLES_SHA256,
            "{relative}: recording digest"
        );
    }
    if let Some(arrays) = document.get("arrays") {
        assert_eq!(arrays["dtype"], "<f8");
        let name = arrays["file"]
            .as_str()
            .expect("the name of the binary file");
        let bytes = std::fs::read(path.with_file_name(name)).expect("read the arrays");
        assert_eq!(bytes.len() % 8, 0, "{name} ends with a partial value");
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
