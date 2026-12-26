// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compiles the OpenCL bridge to VkFFT for the `opencl` feature.

use std::path::PathBuf;

use sha2::{Digest, Sha256};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    for variable in [
        "DSPLIB_VKFFT_SDK",
        "DSPLIB_OPENCL_INCLUDE",
        "DSPLIB_OPENCL_LIB_DIR",
        "CUDA_PATH",
    ] {
        println!("cargo:rerun-if-env-changed={variable}");
    }
    if std::env::var_os("CARGO_FEATURE_OPENCL").is_none() {
        return;
    }
    let sdk = PathBuf::from(
        std::env::var_os("DSPLIB_VKFFT_SDK")
            .expect("set DSPLIB_VKFFT_SDK to the absolute path of an unpacked VkFFT 1.3.4"),
    );
    assert!(
        sdk.is_absolute(),
        "DSPLIB_VKFFT_SDK must be an absolute path"
    );
    // The license and all headers must match the digest of VkFFT 1.3.4.
    let mut members = vec![("LICENSE".to_owned(), sdk.join("LICENSE"))];
    let mut directories = vec![sdk.join("vkFFT")];
    let mut visited = 0;
    while let Some(directory) = directories.pop() {
        visited += 1;
        assert!(
            visited <= 43,
            "the vkFFT folder in DSPLIB_VKFFT_SDK has more folders than VkFFT 1.3.4"
        );
        let metadata = std::fs::symlink_metadata(&directory)
            .expect("DSPLIB_VKFFT_SDK must contain the vkFFT folder of VkFFT 1.3.4");
        assert!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "{directory:?} must be a folder and no link"
        );
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            assert_eq!(
                metadata.file_attributes() & 0x400,
                0,
                "{directory:?} is a link. Use a plain copy of VkFFT 1.3.4"
            );
        }
        for entry in std::fs::read_dir(directory).expect("cannot list a folder of the VkFFT SDK") {
            let path = entry.expect("cannot list a folder of the VkFFT SDK").path();
            let metadata =
                std::fs::symlink_metadata(&path).expect("cannot read a file of the VkFFT SDK");
            if metadata.is_dir() {
                assert!(
                    directories.len() < 43,
                    "the vkFFT folder in DSPLIB_VKFFT_SDK has more folders than VkFFT 1.3.4"
                );
                directories.push(path);
            } else {
                assert!(
                    members.len() < 43,
                    "the vkFFT folder in DSPLIB_VKFFT_SDK has more files than VkFFT 1.3.4"
                );
                let name = path
                    .strip_prefix(&sdk)
                    .expect("a file outside DSPLIB_VKFFT_SDK")
                    .to_str()
                    .expect("the file names of the VkFFT SDK must be UTF-8")
                    .replace('\\', "/");
                members.push((name, path));
            }
        }
    }
    members.sort_by(|a, b| a.0.cmp(&b.0));
    assert_eq!(
        members.len(),
        43,
        "DSPLIB_VKFFT_SDK has another number of files than VkFFT 1.3.4"
    );
    let mut hash = Sha256::new();
    for (name, path) in &members {
        let metadata = std::fs::symlink_metadata(path)
            .expect("DSPLIB_VKFFT_SDK must contain LICENSE and the vkFFT folder of VkFFT 1.3.4");
        assert!(
            metadata.is_file() && !metadata.file_type().is_symlink(),
            "{path:?} must be a file and no link"
        );
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            assert_eq!(
                metadata.file_attributes() & 0x400,
                0,
                "{path:?} is a link. Use a plain copy of VkFFT 1.3.4"
            );
        }
        assert!(
            metadata.len() <= 8 * 1024 * 1024,
            "{path:?} is larger than 8 MiB"
        );
        let data = std::fs::read(path).expect("cannot read a file of the VkFFT SDK");
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        hash.update((data.len() as u64).to_le_bytes());
        hash.update(data);
        println!("cargo:rerun-if-changed={}", path.display());
    }
    assert_eq!(
        format!("{:x}", hash.finalize()),
        "6599557d7c841b49f78c4ad6cd48951c15d7d22fe87317c7081926de519fd121",
        "the files in DSPLIB_VKFFT_SDK differ from VkFFT 1.3.4"
    );
    println!("cargo:rerun-if-changed=src/cwt/gpu/opencl.cpp");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .file("src/cwt/gpu/opencl.cpp")
        .include(sdk.join("vkFFT"));
    let cuda = std::env::var_os("CUDA_PATH").map(PathBuf::from);
    if let Some(include) = std::env::var_os("DSPLIB_OPENCL_INCLUDE")
        .map(PathBuf::from)
        .or_else(|| cuda.as_ref().map(|path| path.join("include")))
    {
        build.include(include);
    }
    if let Some(library) = std::env::var_os("DSPLIB_OPENCL_LIB_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
                cuda.as_ref().map(|path| path.join("lib/x64"))
            } else {
                None
            }
        })
    {
        println!("cargo:rustc-link-search=native={}", library.display());
    }
    build.compile("dsplib_vkfft_opencl");
    println!("cargo:rustc-link-lib=OpenCL");
}
