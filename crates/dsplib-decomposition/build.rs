// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Builds ARPACK from the igraph 1.0.0 sources for the `arpack` feature.

use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_ARPACK").is_some() {
        compile();
    }
}

fn compile() {
    let source = "src/pca/arpack";
    let build = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("igraph");
    println!("cargo:rerun-if-changed={source}");
    println!("cargo:rerun-if-env-changed=DSPLIB_IGRAPH_ARCHIVE");
    if let Some(path) = env::var_os("DSPLIB_IGRAPH_ARCHIVE") {
        println!("cargo:rerun-if-changed={}", PathBuf::from(path).display());
    }
    assert!(
        Command::new("cmake")
            .args(["-S", source, "-B"])
            .arg(&build)
            .arg("-DCMAKE_BUILD_TYPE=Release")
            .status()
            .expect("igraph requires CMake")
            .success(),
        "igraph configuration failed"
    );
    assert!(
        Command::new("cmake")
            .arg("--build")
            .arg(&build)
            .args([
                "--config",
                "Release",
                "--target",
                "dsplib_arpack",
                "--parallel",
                &env::var("NUM_JOBS").unwrap(),
            ])
            .status()
            .expect("Cannot build igraph")
            .success(),
        "igraph build failed"
    );
    println!(
        "cargo:rustc-link-search=native={}",
        build.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=dsplib_arpack");
}
