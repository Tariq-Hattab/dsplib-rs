// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Builds the native libraries that the Cargo features select.

#[path = "src/infomap/build.rs"]
mod infomap;
#[path = "src/leiden/build.rs"]
mod leiden;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_LIBLEIDENALG").is_some() {
        leiden::compile();
    }
    if std::env::var_os("CARGO_FEATURE_INFOMAP").is_some() {
        infomap::compile();
    }
}
