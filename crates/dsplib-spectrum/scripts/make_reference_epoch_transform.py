"""
###########################################################################
Writes time-frequency and cross-spectral estimates of MNE on seeded epochs.

The output is
``crates/dsplib-spectrum/tests/data/epoch_transform_reference_mne.json``. It covers
``morlet``, ``tfr_array_morlet``, ``tfr_array_multitaper``,
``tfr_array_stockwell`` and the three ``csd_array_*`` estimates. Complex
arrays are stored as interleaved pairs, row-major in MNE's axis order.

    python crates/dsplib-spectrum/scripts/make_reference_epoch_transform.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import mne
import numpy as np
from mne.time_frequency import (
    csd_array_fourier,
    csd_array_morlet,
    csd_array_multitaper,
    morlet,
    tfr_array_morlet,
    tfr_array_multitaper,
    tfr_array_stockwell,
)

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

SFREQ = 100.0
FREQS = [8.0, 13.0, 21.0]
SHAPE = (3, 2, 120)


def pairs(array):
    array = np.asarray(array, dtype=complex).ravel()
    return np.column_stack([array.real, array.imag]).ravel().tolist()


def decim_of(decim):
    if isinstance(decim, slice):
        return {"start": decim.start or 0, "stop": decim.stop, "step": decim.step or 1}
    return {"start": 0, "stop": None, "step": decim}


def main():
    rng = np.random.default_rng(20261112)
    t = np.arange(SHAPE[2]) / SFREQ
    data = rng.standard_normal(SHAPE) + 2.0 * np.sin(2 * np.pi * 13.0 * t + 0.3)

    wavelets = []
    for n_cycles, sigma, zero_mean in [
        (7.0, None, False),
        (7.0, None, True),
        ([3.0, 4.0, 6.0], None, True),
        (5.0, 10.0, False),
        ([2.0, 3.0, 4.0], 9.0, True),
    ]:
        ws = morlet(SFREQ, FREQS, n_cycles=n_cycles, sigma=sigma, zero_mean=zero_mean)
        wavelets.append(
            {
                "n_cycles": np.atleast_1d(n_cycles).tolist(),
                "sigma": sigma,
                "zero_mean": zero_mean,
                "wavelets": [pairs(w) for w in ws],
            }
        )

    tfr = []
    settings = [
        ("morlet", "complex", [3.0, 4.0, 6.0], True, True, 2, None),
        ("morlet", "complex", [3.0], False, False, 3, None),
        ("morlet", "power", [3.0, 4.0, 6.0], True, True, slice(5, 100, 3), None),
        ("morlet", "phase", [4.0], True, True, 4, None),
        ("morlet", "avg_power", [3.0, 4.0, 6.0], True, False, 1, None),
        ("morlet", "itc", [3.0, 4.0, 6.0], True, True, 1, None),
        ("morlet", "avg_power_itc", [3.0, 4.0, 6.0], True, True, 2, None),
        ("multitaper", "complex", [4.0], True, True, 4, 4.0),
        ("multitaper", "phase", [4.0, 5.0, 6.0], True, True, 6, 4.0),
        ("multitaper", "power", [4.0], True, True, 3, 4.0),
        ("multitaper", "power", [4.0], False, False, 3, 2.0),
        ("multitaper", "avg_power", [4.0, 5.0, 6.0], True, True, 1, 5.0),
        ("multitaper", "itc", [4.0], True, True, 1, 4.0),
        ("multitaper", "avg_power_itc", [4.0], True, False, 1, 4.0),
    ]
    for method, output, n_cycles, zero_mean, use_fft, decim, time_bandwidth in settings:
        cycles = n_cycles[0] if len(n_cycles) == 1 else n_cycles
        common = dict(
            n_cycles=cycles,
            zero_mean=zero_mean,
            use_fft=use_fft,
            decim=decim,
            output=output,
        )
        weights = None
        if method == "morlet":
            out = tfr_array_morlet(data, SFREQ, FREQS, **common)
        else:
            out = tfr_array_multitaper(
                data,
                SFREQ,
                FREQS,
                time_bandwidth=time_bandwidth,
                return_weights=output in ("complex", "phase"),
                **common,
            )
            if isinstance(out, tuple):
                out, weights = out
        tfr.append(
            {
                "method": method,
                "time_bandwidth": time_bandwidth,
                "options": {
                    "sample_rate_hz": SFREQ,
                    "freqs": FREQS,
                    "n_cycles": n_cycles,
                    "zero_mean": zero_mean,
                    "use_fft": use_fft,
                    "decim": decim_of(decim),
                    "output": output,
                },
                "shape": list(out.shape),
                "values": pairs(out),
                "weights": None
                if weights is None
                else np.asarray(weights).ravel().tolist(),
            }
        )

    stockwell = []
    for fmin, fmax, n_fft, width, decim, return_itc in [
        (None, None, None, 1.0, 8, True),
        (5.0, 30.0, None, 1.0, 2, False),
        (2.0, 40.0, 256, 0.5, slice(3, 90, 8), True),
        (0.0, 20.0, 150, 2.0, 5, True),
    ]:
        power, itc, freqs = tfr_array_stockwell(
            data,
            SFREQ,
            fmin=fmin,
            fmax=fmax,
            n_fft=n_fft,
            width=width,
            decim=decim,
            return_itc=return_itc,
        )
        stockwell.append(
            {
                "options": {
                    "sample_rate_hz": SFREQ,
                    "fmin": fmin,
                    "fmax": fmax,
                    "n_fft": n_fft,
                    "width": width,
                    "decim": decim_of(decim),
                    "return_itc": return_itc,
                },
                "shape": list(power.shape),
                "power": power.ravel().tolist(),
                "itc": None if itc is None else itc.ravel().tolist(),
                "freqs": freqs.tolist(),
            }
        )

    csd = []
    for fmin, fmax, n_fft in [
        (0.0, None, None),
        (5.0, 30.0, None),
        (2.0, 40.0, 256),
        (0.0, None, 121),
    ]:
        estimate = csd_array_fourier(
            data,
            SFREQ,
            fmin=fmin,
            fmax=np.inf if fmax is None else fmax,
            n_fft=n_fft,
            verbose=False,
        )
        csd.append(
            {
                "method": "fourier",
                "options": {
                    "sample_rate_hz": SFREQ,
                    "fmin": fmin,
                    "fmax": fmax,
                    "n_fft": n_fft,
                },
                "frequencies": list(estimate.frequencies),
                "data": pairs(estimate._data),
            }
        )
    for fmin, fmax, n_fft, bandwidth, low_bias in [
        (0.0, None, None, None, True),
        (5.0, 30.0, 128, 4.0, True),
        (0.0, 45.0, None, 2.0, False),
    ]:
        estimate = csd_array_multitaper(
            data,
            SFREQ,
            fmin=fmin,
            fmax=np.inf if fmax is None else fmax,
            n_fft=n_fft,
            bandwidth=bandwidth,
            low_bias=low_bias,
            verbose=False,
        )
        csd.append(
            {
                "method": "multitaper",
                "options": {
                    "sample_rate_hz": SFREQ,
                    "fmin": fmin,
                    "fmax": fmax,
                    "n_fft": n_fft,
                },
                "bandwidth": bandwidth,
                "low_bias": low_bias,
                "frequencies": list(estimate.frequencies),
                "data": pairs(estimate._data),
            }
        )
    for n_cycles, use_fft, decim in [
        ([7.0], True, 1),
        ([3.0, 4.0, 6.0], False, 3),
        ([4.0], True, 5),
    ]:
        cycles = n_cycles[0] if len(n_cycles) == 1 else n_cycles
        estimate = csd_array_morlet(
            data,
            SFREQ,
            FREQS,
            n_cycles=cycles,
            use_fft=use_fft,
            decim=decim,
            verbose=False,
        )
        csd.append(
            {
                "method": "morlet",
                "options": {
                    "sample_rate_hz": SFREQ,
                    "frequencies": FREQS,
                    "n_cycles": n_cycles,
                    "use_fft": use_fft,
                    "decim": decim,
                },
                "frequencies": list(estimate.frequencies),
                "data": pairs(estimate._data),
            }
        )

    out = {
        "mne_version": mne.__version__,
        "numpy_version": np.__version__,
        "sample_rate_hz": SFREQ,
        "freqs": FREQS,
        "shape": list(SHAPE),
        "data": data.ravel().tolist(),
        "wavelets": wavelets,
        "tfr": tfr,
        "stockwell": stockwell,
        "csd": csd,
    }
    path = write_reference(__file__, "epoch_transform_reference_mne.json", out)
    print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
