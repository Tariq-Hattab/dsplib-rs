// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Downloads and builds Infomap 2.16.1 for the `infomap` feature.

use std::{env, path::PathBuf, process::Command};

pub fn compile() {
    let source = "src/infomap";
    let build = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("infomap");
    println!("cargo:rerun-if-changed={source}");
    println!("cargo:rerun-if-env-changed=DSPLIB_INFOMAP_ARCHIVE");
    if let Some(path) = env::var_os("DSPLIB_INFOMAP_ARCHIVE") {
        println!("cargo:rerun-if-changed={}", PathBuf::from(path).display());
    }
    assert!(
        Command::new("cmake")
            .args(["-S", source, "-B"])
            .arg(&build)
            .arg("-DCMAKE_BUILD_TYPE=Release")
            .status()
            .expect("Infomap requires CMake")
            .success(),
        "Infomap configuration failed"
    );
    assert!(
        Command::new("cmake")
            .arg("--build")
            .arg(&build)
            .args([
                "--config",
                "Release",
                "--parallel",
                &env::var("NUM_JOBS").unwrap()
            ])
            .status()
            .expect("Cannot build Infomap")
            .success(),
        "Infomap build failed"
    );
    println!(
        "cargo:rustc-link-search=native={}",
        build.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=dsplib_infomap");
    if env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        let lib = if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
            "c++"
        } else {
            "stdc++"
        };
        println!("cargo:rustc-link-lib={lib}");
    }
}
