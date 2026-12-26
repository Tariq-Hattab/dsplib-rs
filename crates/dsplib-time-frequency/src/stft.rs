// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The short-time Fourier transform (STFT), its inverse and spectrograms.

pub mod frame;
pub(crate) mod istft;
pub(crate) mod plan;
pub(crate) mod short_time_fft;
pub(crate) mod spectrogram;
pub(crate) mod spectrum_options;

pub use istft::{Istft, IstftOptions, check_cola, check_nola, istft};
pub use plan::{
    StftBoundary, StftExecutor, StftFrameTime, StftOptions, StftPlan, StftStreamExecutor,
};
pub use short_time_fft::{FftMode, ShortTimeFft, StftMatrix, StftPadding, StftRange, StftScale};
pub use spectrogram::{Spectrogram, SpectrogramMode, spectrogram};
pub use spectrum_options::{Average, CrossSpectrumOptions, Sides};
