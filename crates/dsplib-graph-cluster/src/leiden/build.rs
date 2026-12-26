// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Downloads and builds igraph 1.0.0 and libleidenalg 0.13.0 for the `libleidenalg` feature.

use std::{env, path::PathBuf, process::Command};

pub fn compile() {
    let source = "src/leiden";
    let build = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("igraph");
    println!("cargo:rerun-if-changed={source}");
    for key in ["DSPLIB_IGRAPH_ARCHIVE", "DSPLIB_LEIDEN_ARCHIVE"] {
        println!("cargo:rerun-if-env-changed={key}");
        if let Some(path) = env::var_os(key) {
            println!("cargo:rerun-if-changed={}", PathBuf::from(path).display());
        }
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
                "dsplib_leiden",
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
    println!("cargo:rustc-link-lib=static=dsplib_leiden");
    println!("cargo:rustc-link-lib=static=igraph");
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        let lib = if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
            "c++"
        } else {
            "stdc++"
        };
        println!("cargo:rustc-link-lib={lib}");
    }
}
