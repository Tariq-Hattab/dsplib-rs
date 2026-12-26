// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Discrete wavelet transforms (DWT) and threshold denoising.
//!
//! Denoising keeps the approximation coefficients and shrinks each detail level. The wavelets,
//! extension modes, coefficient layouts and most function names follow PyWavelets.
//!
#![doc = include_str!("../docs/dwt.md")]

#[doc(inline)]
pub use dsplib_time_frequency::dwt::{
    Detail2, DwtMode, MraTransform, MraTransformNd, MultilevelBands, NdArray, NdBands, PacketOrder,
    SeparableCoefficients, Shrinkage, Swt2Level, SwtLevel, SwtOptions, Wavedec2,
    WaveletCoefficients, WaveletDenoise, WaveletPacketNode, WaveletPacketNodeNd, WaveletThreshold,
    array_to_coeffs, coeffs_to_array, dwt, dwt2, dwtn, dwtn_max_level, fswavedecn, fswaverecn,
    idwt, idwt2, idwtn, imra, imra2, imran, iswt, iswt2, iswtn, mra, mra2, mran, ravel_coeffs, swt,
    swt_max_level, swt2, swtn, threshold, unravel_coeffs, wavedec, wavedec2, wavedecn,
    wavedecn_shapes, wavedecn_size, wavelet_denoise, wavelet_packet_level, wavelet_packet_level_2d,
    wavelet_packet_level_nd, wavelet_packet_paths, wavelet_packet_paths_2d,
    wavelet_packet_paths_nd, wavelet_packet_reconstruct, wavelet_packet_reconstruct_2d,
    wavelet_packet_reconstruct_nd, waverec, waverec2, waverecn,
};
#[doc(inline)]
pub use dsplib_wavelets::discrete::DwtWavelet;
