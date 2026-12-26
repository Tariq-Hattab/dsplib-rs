"""
###########################################################################
Writes spectral estimates with complex windows and wavelets.

The output is
``crates/dsplib/tests/data/complex_window_and_wavelet_spectra_reference.json``.
SciPy gives ``ShortTimeFFT`` with complex windows. PyWavelets gives ``cwt``
with the ``gaus`` and ``cgau`` families. MNE gives ``csd_array_multitaper``
with adaptive weights. Complex arrays are stored as interleaved pairs,
row-major.

    python crates/dsplib/scripts/make_reference_complex_window_and_wavelet_spectra.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import mne
import nitime
import numpy as np
import pywt
import scipy
from mne.time_frequency import csd_array_multitaper
from nitime.utils import dpss_windows as nitime_dpss_windows
from scipy import interpolate, signal

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

FS = 100.0
LENGTH = 96


def pairs(array):
    array = np.asarray(array, dtype=complex).ravel()
    return np.column_stack([array.real, array.imag]).ravel().tolist()


def short_time(x):
    index = np.arange(16)
    chirp = signal.windows.hann(16, sym=False) * np.exp(1j * 0.3 * index)
    padded = np.r_[
        0.0, 0.0, signal.windows.hamming(10) * np.exp(-0.7j * np.arange(10)), 0.0
    ]
    gauss = signal.windows.gaussian(13, 2.5) * np.exp(1j * (0.2 * np.arange(13)) ** 2)
    settings = [
        (chirp, 4, "twosided", None, None, 0, "zeros", None),
        (chirp, 4, "centered", 20, "magnitude", None, "even", None),
        (gauss, 3, "twosided", 16, "psd", 3, "edge", "linear"),
        (gauss, 5, "centered", 17, None, -2, "odd", "constant"),
        (padded, 6, "twosided", 16, "magnitude", 0, "zeros", None),
    ]
    cases = []
    for win, hop, fft_mode, mfft, scale_to, phase_shift, padding, detr in settings:
        sft = signal.ShortTimeFFT(
            win,
            hop,
            FS,
            fft_mode=fft_mode,
            mfft=mfft,
            scale_to=scale_to,
            phase_shift=phase_shift,
        )
        n = len(x)
        s = sft.stft_detrend(x, detr, padding=padding)
        plain = sft.stft(x)
        dual = sft.dual_win
        other = signal.ShortTimeFFT(
            win,
            hop,
            FS,
            fft_mode=fft_mode,
            mfft=mfft,
            phase_shift=phase_shift,
            dual_win=dual * (1.5 - 0.5j),
        )
        cases.append(
            {
                "win": pairs(win),
                "hop": hop,
                "fft_mode": fft_mode,
                "mfft": mfft,
                "scale_to": scale_to,
                "phase_shift": phase_shift,
                "padding": padding,
                "detrend": detr or "none",
                "scaled_win": pairs(sft.win),
                "fac_magnitude": sft.fac_magnitude,
                "fac_psd": sft.fac_psd,
                "k_min": sft.k_min,
                "p_min": sft.p_min,
                "k_max": sft.k_max(n),
                "p_max": sft.p_max(n),
                "lower_border_end": list(sft.lower_border_end),
                "upper_border_begin": list(sft.upper_border_begin(n)),
                "stft_shape": list(s.shape),
                "stft": pairs(s),
                "spectrogram": pairs(sft.spectrogram(x, detr=detr, padding=padding)),
                "cross": pairs(
                    sft.spectrogram(x, x[::-1].copy(), detr=detr, padding=padding)
                ),
                "dual_win": pairs(dual),
                "istft": pairs(sft.istft(plain, k1=n)),
                "istft_part": pairs(sft.istft(plain, k0=0, k1=61)),
                "other_dual": pairs(other.dual_win),
                "other_istft": pairs(other.istft(other.stft(x), k1=n)),
            }
        )
    return cases


def wavelets(x):
    scales = [1.0, 2.5, 6.0, 11.0]
    cases = []
    for family, stored in (
        ("gaus", "gaussian_derivative"),
        ("cgau", "complex_gaussian_derivative"),
    ):
        for order in range(1, 9):
            name = f"{family}{order}"
            wavelet = pywt.ContinuousWavelet(name)
            psi, grid = wavelet.wavefun(6)
            for method in ("conv", "fft"):
                if method == "fft" and order not in (2, 7):
                    continue
                coefficients, frequencies = pywt.cwt(
                    x, scales, name, sampling_period=1.0 / FS, method=method
                )
                cases.append(
                    {
                        "name": name,
                        "wavelet": {"wavelet": stored, "order": order},
                        "method": "direct" if method == "conv" else method,
                        "psi": pairs(psi) if method == "conv" else None,
                        "grid": grid.tolist() if method == "conv" else None,
                        "central_frequency": pywt.central_frequency(name, precision=10),
                        "coefficients": pairs(coefficients),
                        "frequencies": frequencies.tolist(),
                    }
                )
    return scales, cases


def csd(rng):
    shape = (3, 3, 120)
    data = rng.standard_normal(shape)
    data[:, 1] += 0.6 * data[:, 0]
    data += np.sin(2 * np.pi * 11.0 * np.arange(shape[2]) / FS)
    cases = []
    for fmin, fmax, n_fft, bandwidth, low_bias, max_iter in [
        (0.0, None, None, None, True, 250),
        (5.0, 30.0, 128, 6.0, True, 250),
        (0.0, 45.0, None, 5.0, False, 3),
        (0.0, None, 121, 8.0, True, 1),
        (0.0, None, None, 2.0, True, 250),
    ]:
        estimate = csd_array_multitaper(
            data,
            FS,
            fmin=fmin,
            fmax=np.inf if fmax is None else fmax,
            n_fft=n_fft,
            bandwidth=bandwidth,
            adaptive=True,
            low_bias=low_bias,
            max_iter=max_iter,
            verbose="error",
        )
        cases.append(
            {
                "options": {
                    "sample_rate_hz": FS,
                    "fmin": fmin,
                    "fmax": fmax,
                    "n_fft": n_fft,
                },
                "multitaper": {
                    "bandwidth": bandwidth,
                    "adaptive": True,
                    "low_bias": low_bias,
                    "max_iter": max_iter,
                },
                "frequencies": list(estimate.frequencies),
                "data": pairs(estimate._data),
            }
        )
    return {"shape": list(shape), "data": data.ravel().tolist(), "cases": cases}


KINDS = [
    "linear",
    "nearest",
    "nearest-up",
    "zero",
    "slinear",
    "quadratic",
    "cubic",
    "previous",
    "next",
]


def interpolation(rng):
    y = rng.standard_normal(12)
    x_new = np.r_[
        np.linspace(0.0, 11.0, 45), np.linspace(0, 11, 37, endpoint=False), 2.5, 7.0
    ]
    cases = []
    for kind in KINDS:
        tapers, eigvals = nitime_dpss_windows(
            200, 3.0, 5, interp_from=40, interp_kind=kind
        )
        cases.append(
            {
                "kind": kind,
                "values": interpolate.interp1d(np.arange(12), y, kind=kind)(
                    x_new
                ).tolist(),
                "short": interpolate.interp1d(np.arange(4), y[:4], kind=kind)(
                    x_new[:12] / 4
                ).tolist(),
                "tapers": tapers.ravel().tolist(),
                "eigvals": eigvals.tolist(),
            }
        )
    return {"y": y.tolist(), "x_new": x_new.tolist(), "cases": cases}


def main():
    rng = np.random.default_rng(20261112)
    index = np.arange(LENGTH)
    x = (
        np.sin(index * 0.37)
        + 0.02 * index
        + 0.4 * np.cos(index * 2.1)
        + 0.3 * rng.standard_normal(LENGTH)
    )
    scales, cwt = wavelets(x)
    out = {
        "versions": {
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "mne": mne.__version__,
            "pywt": pywt.__version__,
            "nitime": nitime.__version__,
        },
        "fs": FS,
        "x": x.tolist(),
        "short_time": short_time(x),
        "scales": scales,
        "cwt": cwt,
        "csd": csd(rng),
        "interp1d": interpolation(rng),
    }
    path = write_reference(
        __file__, "complex_window_and_wavelet_spectra_reference.json", out
    )
    print(path, path.stat().st_size)


main()
