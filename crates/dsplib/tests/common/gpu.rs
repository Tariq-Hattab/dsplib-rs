// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Reads a CUDA or OpenCL device UUID from an environment variable.

pub fn uuid(variable: &str) -> [u8; 16] {
    let selection = std::env::var(variable)
        .unwrap_or_else(|_| panic!("set {variable} to a device UUID (32 hexadecimal digits)"));
    let selection = selection
        .strip_prefix("GPU-")
        .unwrap_or(&selection)
        .replace('-', "");
    assert!(
        selection.len() == 32 && selection.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "{variable} must contain 32 hexadecimal digits after removing GPU- and hyphens"
    );
    let mut uuid = [0u8; 16];
    for (i, byte) in uuid.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&selection[i * 2..i * 2 + 2], 16).unwrap();
    }
    uuid
}
