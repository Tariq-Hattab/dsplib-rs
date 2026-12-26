"""
###########################################################################
Writes Welch spectra of SciPy and MNE away from their default options.

The output is ``crates/dsplib-spectrum/tests/data/welch_options_reference.json``.
SciPy's ``signal.welch`` runs two-sided and with a symmetric taper. MNE's
``psd_array_welch`` runs with ``fmin`` and ``fmax``. Each case records the crate's
``SpectrumOptions`` fields that differ from SciPy's defaults, the frequencies and the
power.

    python crates/dsplib-spectrum/scripts/make_reference_welch_options.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys
from importlib.metadata import version

import numpy as np
import scipy
from mne.time_frequency import psd_array_welch
from scipy import signal

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 100.0
LENGTH = 300


def main():
    index = np.arange(LENGTH)
    x = np.sin(index * 0.9) + 0.3 * np.cos(index * 2.3) + 0.01 * index
    cases = []
    for fft in [32, 33]:
        for scaling in ["density", "spectrum"]:
            for average in ["mean", "median"]:
                f, p = signal.welch(
                    x,
                    fs=RATE,
                    nperseg=32,
                    noverlap=16,
                    nfft=fft,
                    scaling=scaling,
                    average=average,
                    return_onesided=False,
                )
                cases.append(
                    {
                        "source": "scipy",
                        "window": "hann",
                        "window_sampling": "periodic",
                        "padded_length": fft,
                        "scaling": scaling,
                        "average": average,
                        "sides": "two_sided",
                        "frequency_range": None,
                        "frequencies": f.tolist(),
                        "power": p.tolist(),
                    }
                )
    taper = signal.get_window("hann", 32, fftbins=False)
    f, p = signal.welch(x, fs=RATE, window=taper, nperseg=32, noverlap=16)
    cases.append(
        {
            "source": "scipy",
            "window": "hann",
            "window_sampling": "symmetric",
            "padded_length": 32,
            "scaling": "density",
            "average": "mean",
            "sides": "one_sided",
            "frequency_range": None,
            "frequencies": f.tolist(),
            "power": p.tolist(),
        }
    )
    for low, high in [(5.0, 20.0), (0.0, 50.0), (12.5, 12.5)]:
        p, f = psd_array_welch(
            x,
            RATE,
            fmin=low,
            fmax=high,
            n_fft=64,
            n_overlap=16,
            n_per_seg=32,
            window="hamming",
            verbose=False,
        )
        cases.append(
            {
                "source": "mne",
                "window": "hamming",
                "window_sampling": "periodic",
                "padded_length": 64,
                "scaling": "density",
                "average": "mean",
                "sides": "one_sided",
                "frequency_range": [low, high],
                "frequencies": f.tolist(),
                "power": p.tolist(),
            }
        )
    out = {
        "scipy_version": scipy.__version__,
        "mne_version": version("mne"),
        "rate": RATE,
        "segment": 32,
        "overlap": 16,
        "signal": x.tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "welch_options_reference.json", out)
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
