// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Discrete wavelet transforms (DWT) and threshold denoising.
//!
//! Denoising keeps the approximation coefficients and shrinks each detail level. The wavelets,
//! extension modes, coefficient layouts and most function names follow PyWavelets.
//!
#![doc = include_str!("../docs/dwt.md")]

mod denoise;
mod extension;
mod mra_nd;
mod multidim;
mod multilevel;
mod nd;
mod packets;
mod packets_nd;
mod single_level;
mod stationary;
mod stationary_nd;
mod wavedec;

pub use denoise::{Shrinkage, WaveletDenoise, WaveletThreshold, threshold, wavelet_denoise};
pub use dsplib_wavelets::DwtWavelet;
pub use extension::DwtMode;
pub use mra_nd::{MraTransformNd, imra2, imran, mra2, mran};
pub use multidim::{Detail2, NdBands, dwt2, dwtn, idwt2, idwtn};
pub use multilevel::{MultilevelBands, SeparableCoefficients, Wavedec2, fswavedecn, fswaverecn};
pub use multilevel::{array_to_coeffs, coeffs_to_array, ravel_coeffs, unravel_coeffs};
pub use multilevel::{dwtn_max_level, wavedec2, wavedecn, wavedecn_shapes, wavedecn_size};
pub use multilevel::{waverec2, waverecn};
pub use nd::NdArray;
pub use packets::{
    PacketOrder, WaveletPacketNode, wavelet_packet_level, wavelet_packet_paths,
    wavelet_packet_reconstruct,
};
pub use packets_nd::{WaveletPacketNodeNd, wavelet_packet_level_2d, wavelet_packet_level_nd};
pub use packets_nd::{wavelet_packet_paths_2d, wavelet_packet_paths_nd};
pub use packets_nd::{wavelet_packet_reconstruct_2d, wavelet_packet_reconstruct_nd};
pub use single_level::{dwt, idwt};
pub use stationary::{MraTransform, SwtLevel, SwtOptions, imra, iswt, mra, swt, swt_max_level};
pub use stationary_nd::{Swt2Level, iswt2, iswtn, swt2, swtn};
pub use wavedec::{WaveletCoefficients, wavedec, waverec};

// The steps that the packet, array and stationary transforms share.
use single_level::{analyze, synthesize_in, synthesize_periodized};
