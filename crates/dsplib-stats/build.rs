// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Builds MINPACK for the `minpack` feature.

#[cfg(feature = "minpack")]
#[path = "src/least_squares/lm/build.rs"]
mod minpack;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    #[cfg(feature = "minpack")]
    minpack::compile();
}
