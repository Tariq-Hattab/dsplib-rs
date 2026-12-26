"""
###########################################################################
Writes spectral estimates of SciPy, MNE, nitime and PyWavelets.

The output is ``crates/dsplib-spectrum/tests/data/spectrum_reference.json``. SciPy gives
``ShortTimeFFT`` (FFT modes, scaling, phase shift, padding, inverse, borders),
``csd``, ``coherence``, ``spectrogram`` modes, ``istft``, ``check_COLA``,
``check_NOLA``, ``lombscargle`` and ``windows.dpss`` norms. MNE gives its
complex multitaper output, nitime its interpolated ``dpss_windows`` and
PyWavelets its ``cwt``. Complex arrays are stored as interleaved pairs,
row-major.

    python crates/dsplib-spectrum/scripts/make_reference_spectrum.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys
import warnings

import mne
import nitime
import numpy as np
import pywt
import scipy
from mne.time_frequency import psd_array_multitaper
from nitime.utils import dpss_windows as nitime_dpss_windows
from scipy import signal

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

FS = 50.0
LENGTH = 90


def pairs(array):
    array = np.asarray(array, dtype=complex).ravel()
    return np.column_stack([array.real, array.imag]).ravel().tolist()


def short_time(x):
    cases = []
    windows = signal.windows
    hann16 = windows.hann(16, sym=False)
    hann15 = windows.hann(15, sym=True)
    gauss13 = windows.gaussian(13, 2.5)
    gauss12 = windows.gaussian(12, 2.0)
    boxcar = windows.boxcar(8)
    hamming = np.r_[0.0, 0.0, windows.hamming(10), 0.0]
    # (window, hop, fft_mode, mfft, scale_to, phase_shift, padding, detrend)
    settings = [
        (hann16, 4, "onesided", None, None, 0, "zeros", None),
        (hann16, 4, "onesided2X", 20, "magnitude", 0, "even", None),
        (hann15, 5, "onesided2X", 15, "psd", None, "odd", "constant"),
        (gauss13, 3, "twosided", 16, "psd", 3, "edge", "linear"),
        (gauss12, 2, "centered", 17, None, -2, "zeros", None),
        (boxcar, 8, "centered", 8, "magnitude", None, "zeros", None),
        (hamming, 6, "onesided", 16, None, 0, "even", None),
    ]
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
        s = sft.stft_detrend(x, detr, padding=padding)
        shifted = sft.stft(
            x, p0=1, p1=sft.p_max(len(x)) - 2, k_offset=3, padding=padding
        )
        case = {
            "win": win.tolist(),
            "hop": hop,
            "fft_mode": fft_mode,
            "mfft": mfft,
            "scale_to": scale_to,
            "phase_shift": phase_shift,
            "padding": padding,
            "detrend": detr or "none",
            "scaled_win": sft.win.tolist(),
            "fac_magnitude": sft.fac_magnitude,
            "fac_psd": sft.fac_psd,
            "f": sft.f.tolist(),
            "t": sft.t(len(x)).tolist(),
            "k_min": sft.k_min,
            "p_min": sft.p_min,
            "k_max": sft.k_max(len(x)),
            "p_max": sft.p_max(len(x)),
            "lower_border_end": list(sft.lower_border_end),
            "upper_border_begin": list(sft.upper_border_begin(len(x))),
            "stft_shape": list(s.shape),
            "stft": pairs(s),
            "shifted_shape": list(shifted.shape),
            "shifted": pairs(shifted),
            "spectrogram": pairs(sft.spectrogram(x, detr=detr, padding=padding)),
            "cross": pairs(
                sft.spectrogram(x, x[::-1].copy(), detr=detr, padding=padding)
            ),
            "invertible": sft.invertible,
        }
        if sft.invertible and detr is None:
            plain = sft.stft(x, padding="zeros")
            case["dual_win"] = sft.dual_win.tolist()
            case["plain"] = pairs(plain)
            case["istft"] = pairs(sft.istft(plain, k1=len(x)))
            case["istft_part"] = pairs(sft.istft(plain, k0=0, k1=61))
        cases.append(case)
    return cases


def cross(x, y):
    out = {"csd": [], "spectrogram": [], "istft": [], "cola": [], "lombscargle": []}
    for window, nperseg, noverlap, nfft, detrend, onesided, scaling, average in [
        ("hann", 32, None, None, "constant", True, "density", "mean"),
        ("hamming", 20, 5, 32, "linear", True, "spectrum", "median"),
        (("tukey", 0.25), 25, 20, 27, False, False, "density", "mean"),
        ("boxcar", 90, 0, None, "constant", True, "density", "mean"),
        ("blackman", 16, 12, None, "constant", False, "spectrum", "median"),
    ]:
        win = signal.get_window(window, nperseg)
        kwargs = dict(
            fs=FS,
            window=win,
            noverlap=noverlap,
            nfft=nfft,
            detrend=detrend,
            return_onesided=onesided,
            scaling=scaling,
        )
        f, pxy = signal.csd(x, y, average=average, **kwargs)
        _, pxx = signal.welch(x, average=average, **kwargs)
        _, short = signal.csd(x, y[:70], average=average, **kwargs)
        _, cxy = signal.coherence(
            x, y, fs=FS, window=win, noverlap=noverlap, nfft=nfft, detrend=detrend
        )
        options = {
            "fs": FS,
            "window": win.tolist(),
            "noverlap": noverlap,
            "nfft": nfft,
            "detrend": detrend or "none",
            "sides": "one_sided" if onesided else "two_sided",
            "scaling": scaling,
            "average": average,
        }
        out["csd"].append(
            {
                "options": options,
                "f": f.tolist(),
                "pxy": pairs(pxy),
                "pxx": pxx.tolist(),
                "short": pairs(short),
                "coherence": cxy.tolist(),
            }
        )
        for mode in ["psd", "complex", "magnitude", "angle", "phase"]:
            f, t, sxx = signal.spectrogram(x, mode=mode, **kwargs)
            out["spectrogram"].append(
                {
                    "options": options,
                    "mode": mode,
                    "f": f.tolist(),
                    "t": t.tolist(),
                    "values": pairs(sxx),
                }
            )
    for window, nperseg, noverlap, nfft, onesided, boundary, scaling in [
        ("hann", 16, 8, None, True, "zeros", "spectrum"),
        ("hann", 16, 12, 24, True, "even", "psd"),
        ("hamming", 15, 10, None, True, None, "spectrum"),
        ("hann", 12, 9, 16, False, "zeros", "psd"),
        ("boxcar", 10, 0, None, True, None, "spectrum"),
    ]:
        win = signal.get_window(window, nperseg)
        _, _, z = signal.stft(
            x,
            fs=FS,
            window=win,
            nperseg=nperseg,
            noverlap=noverlap,
            nfft=nfft,
            return_onesided=onesided,
            boundary=boundary,
            padded=True,
            scaling=scaling,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t, back = signal.istft(
                z,
                fs=FS,
                window=win,
                nperseg=nperseg,
                noverlap=noverlap,
                nfft=nfft,
                input_onesided=onesided,
                boundary=boundary is not None,
                scaling=scaling,
            )
        out["istft"].append(
            {
                "options": {
                    "fs": FS,
                    "window": win.tolist(),
                    "noverlap": noverlap,
                    "nfft": nfft,
                    "input_onesided": onesided,
                    "boundary": boundary is not None,
                    "scaling": "spectrum" if scaling == "spectrum" else "density",
                },
                "rows": z.shape[0],
                "zxx": pairs(z),
                "t": t.tolist(),
                "x": pairs(back),
                "nola": not any("NOLA" in str(w.message) for w in caught),
            }
        )
    for window, nperseg, noverlap in [
        ("hann", 16, 8),
        ("hann", 16, 12),
        ("hann", 16, 5),
        ("boxcar", 10, 0),
        ("boxcar", 10, 3),
        ("blackman", 21, 14),
        ("hamming", 15, 4),
        (np.r_[0.0, 0.0, 1.0, 1.0, 0.0, 0.0], 6, 2),
        (np.r_[0.0, 0.0, 1.0, 1.0, 0.0, 0.0], 6, 4),
    ]:
        win = signal.get_window(window, nperseg) if isinstance(window, str) else window
        out["cola"].append(
            {
                "window": win.tolist(),
                "noverlap": noverlap,
                "cola": bool(signal.check_COLA(win, nperseg, noverlap)),
                "nola": bool(signal.check_NOLA(win, nperseg, noverlap)),
            }
        )
    rng = np.random.default_rng(7)
    times = np.sort(rng.uniform(0.0, 10.0, 60))
    values = (
        1.5
        + np.sin(2.0 * times)
        + 0.5 * np.cos(5.5 * times + 0.4)
        + 0.1 * rng.standard_normal(60)
    )
    weights = rng.uniform(0.2, 1.0, 60)
    freqs = np.linspace(0.3, 8.0, 12)
    for precenter in [False, True]:
        for normalize in ["power", "normalize", "amplitude"]:
            for w in [None, weights]:
                for floating_mean in [False, True]:
                    extra = {"precenter": True} if precenter else {}
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pgram = signal.lombscargle(
                            times,
                            values,
                            freqs,
                            normalize=normalize,
                            weights=w,
                            floating_mean=floating_mean,
                            **extra,
                        )
                    out["lombscargle"].append(
                        {
                            "options": {
                                "precenter": precenter,
                                "normalize": normalize,
                                "weights": None if w is None else w.tolist(),
                                "floating_mean": floating_mean,
                            },
                            "pgram": pairs(pgram),
                        }
                    )
    out["lomb_x"] = times.tolist()
    out["lomb_y"] = values.tolist()
    out["lomb_freqs"] = freqs.tolist()
    return out


def tapers(x):
    dpss = []
    for length, nw, count, sym, norm in [
        (64, 3.0, 5, True, 2),
        (64, 3.0, 5, True, "approximate"),
        (64, 3.0, 5, True, "subsample"),
        (65, 2.5, 4, True, "approximate"),
        (63, 2.5, 4, False, "approximate"),
        (63, 2.5, 4, False, "subsample"),
        (64, 4.0, 7, False, 2),
        (64, 4.0, 7, False, "subsample"),
    ]:
        windows = signal.windows.dpss(length, nw, count, sym=sym, norm=norm)
        dpss.append(
            {
                "length": length,
                "time_bandwidth": nw,
                "count": count,
                "sampling": "symmetric" if sym else "periodic",
                "norm": "unit_energy" if norm == 2 else norm,
                "windows": windows.ravel().tolist(),
            }
        )
    interpolated = []
    for length, nw, count, interp_from in [
        (120, 3.0, 5, 40),
        (97, 2.5, 4, 64),
        (64, 4.0, 7, 64),
    ]:
        windows, eigvals = nitime_dpss_windows(
            length, nw, count, interp_from=interp_from
        )
        interpolated.append(
            {
                "length": length,
                "time_bandwidth": nw,
                "count": count,
                "interp_from": interp_from,
                "windows": windows.ravel().tolist(),
                "eigvals": eigvals.tolist(),
            }
        )
    multitaper = []
    for settings in [
        {},
        {"normalization": "full", "fmin": 3.0, "fmax": 15.0},
        {"bandwidth": 3.0, "low_bias": False, "remove_dc": False},
    ]:
        psd, freqs, weights = psd_array_multitaper(
            x, FS, output="complex", verbose=False, **settings
        )
        multitaper.append(
            {
                "settings": settings,
                "freqs": freqs.tolist(),
                "weights": weights.ravel().tolist(),
                "coefficients": pairs(psd),
            }
        )
    return dpss, multitaper, interpolated


def wavelets(x):
    cases = []
    scales = [1.0, 2.5, 4.0, 9.0]
    for name, spec in [
        ("morl", {"wavelet": "morlet"}),
        ("mexh", {"wavelet": "mexican_hat"}),
        ("cmor1.5-1.0", {"wavelet": "complex_morlet", "bandwidth": 1.5, "center": 1.0}),
        ("cmor0.8-2.0", {"wavelet": "complex_morlet", "bandwidth": 0.8, "center": 2.0}),
        ("shan1.5-1.0", {"wavelet": "shannon", "bandwidth": 1.5, "center": 1.0}),
        (
            "fbsp2-1.5-1.0",
            {
                "wavelet": "frequency_b_spline",
                "order": 2,
                "bandwidth": 1.5,
                "center": 1.0,
            },
        ),
    ]:
        for method in ["conv", "fft"]:
            for precision in [12, 10]:
                if precision == 10 and (
                    method == "fft" or name not in ("morl", "cmor1.5-1.0")
                ):
                    continue
                coefficients, frequencies = pywt.cwt(
                    x,
                    scales,
                    name,
                    sampling_period=1.0 / FS,
                    method=method,
                    precision=precision,
                )
                cases.append(
                    {
                        "name": name,
                        "wavelet": spec,
                        "method": "direct" if method == "conv" else method,
                        "precision": precision,
                        "coefficients": pairs(coefficients),
                        "frequencies": frequencies.tolist(),
                    }
                )
    return scales, cases


def main():
    rng = np.random.default_rng(20261113)
    index = np.arange(LENGTH)
    x = (
        np.sin(index * 0.37)
        + 0.02 * index
        + 0.4 * np.cos(index * 2.1)
        + 0.3 * rng.standard_normal(LENGTH)
    )
    y = 0.7 * np.roll(x, 3) + 0.5 * rng.standard_normal(LENGTH)
    dpss, multitaper, interpolated = tapers(x)
    scales, cwt = wavelets(x)
    out = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "mne_version": mne.__version__,
        "pywt_version": pywt.__version__,
        "fs": FS,
        "x": x.tolist(),
        "y": y.tolist(),
        "short_time": short_time(x),
        "cross": cross(x, y),
        "dpss": dpss,
        "nitime_version": nitime.__version__,
        "dpss_interpolated": interpolated,
        "multitaper": multitaper,
        "scales": scales,
        "cwt": cwt,
    }
    path = write_reference(__file__, "spectrum_reference.json", out)
    print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
