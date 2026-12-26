// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Downloads and compiles the MINPACK C source from SciPy 1.17.1 for the `minpack` feature.

use sha2::{Digest, Sha256};
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

const SOURCE: &str =
    "https://raw.githubusercontent.com/scipy/scipy/v1.17.1/scipy/optimize/__minpack.c";
const SHA256: &str = "2008510f021cedf095035aca6da4be4125e632f486a589e3ae168880e0f2fdeb";

fn source() -> String {
    println!("cargo:rerun-if-env-changed=DSPLIB_MINPACK_SOURCE");
    let bytes = if let Some(path) = env::var_os("DSPLIB_MINPACK_SOURCE") {
        let path = PathBuf::from(path);
        println!("cargo:rerun-if-changed={}", path.display());
        fs::read(path).expect("Cannot read DSPLIB_MINPACK_SOURCE")
    } else {
        let response = Command::new("curl")
            .args([
                "-q",
                "--proto",
                "=https",
                "--fail",
                "--silent",
                "--show-error",
                "--max-time",
                "60",
                "--max-filesize",
                "151716",
                SOURCE,
            ])
            .output()
            .expect("Install curl or set DSPLIB_MINPACK_SOURCE to SciPy 1.17.1 __minpack.c");
        assert!(
            response.status.success(),
            "Cannot download SciPy MINPACK. Set DSPLIB_MINPACK_SOURCE for offline builds. {}",
            String::from_utf8_lossy(&response.stderr)
        );
        response.stdout
    };
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        SHA256,
        "SciPy 1.17.1 __minpack.c checksum mismatch"
    );
    String::from_utf8(bytes).expect("Invalid MINPACK source encoding")
}

fn adapt(source: &str) -> String {
    let (before, rest) = source.split_once("void LMDER(").expect("LMDER");
    let (body, after) = rest.split_once("void LMSTR(").expect("LMSTR");
    let before = before.replace("#include \"__minpack.h\"", "");
    // Give each callback its own Rust context so nested fits need no global state.
    let body = body
        .replace("int(*fcn)(", "void* context, int(*fcn)(void*, ")
        .replace("(*fcn)(&mut_m", "(*fcn)(context, &mut_m");
    assert_eq!(body.matches("(*fcn)(context,").count(), 5);
    format!("{before}void LMDER({body}void LMSTR({after}")
}

fn write_source(out: &Path, contents: &str) -> PathBuf {
    let digest = Sha256::digest(contents.as_bytes());
    let path = out.join(format!("minpack-{digest:x}.c"));
    match File::create_new(&path) {
        Ok(mut file) => file.write_all(contents.as_bytes()).expect("Write MINPACK"),
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            assert!(
                fs::read(&path).expect("Read MINPACK") == contents.as_bytes(),
                "Generated MINPACK source differs"
            );
        }
        Err(err) => panic!("Cannot create MINPACK source: {err}"),
    }
    path
}

pub fn compile() {
    println!("cargo:rerun-if-changed=src/least_squares/lm/build.rs");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let path = write_source(&out, &adapt(&source()));
    let mut build = cc::Build::new();
    for name in ["CHKDER", "HYBRD", "HYBRJ", "LMDIF", "LMDER", "LMSTR"] {
        let symbol = format!("dsplib_{}", name.to_ascii_lowercase());
        build.define(name, symbol.as_str());
    }
    if build.get_compiler().is_like_msvc() {
        build.flag("/fp:precise");
    } else {
        build.flag("-ffp-contract=off");
    }
    build.file(path).compile("dsplib_minpack");
}
