"""
###########################################################################
Writes multitaper spectra and Slepian tapers of MNE.

The output is ``crates/dsplib-spectrum/tests/data/multitaper_reference_mne.json``. The
input is 1000 samples at 250 Hz. It is the sum of a first-order autoregressive process,
a 10 Hz and a 50 Hz cosine and an offset of 3. The process has the coefficient 0.95 and
is driven by normal draws of NumPy's ``default_rng(11)``.

Each case calls ``psd_array_multitaper`` with the settings it records. The
tapers are SciPy's ``dpss`` as MNE's ``dpss_windows`` calls it, periodic and
symmetric.

    python crates/dsplib-spectrum/scripts/make_reference_multitaper.py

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
import scipy
from mne.time_frequency import psd_array_multitaper
from mne.time_frequency.multitaper import dpss_windows

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 250.0
LENGTH = 1000


def signal():
    rng = np.random.default_rng(11)
    drive = rng.standard_normal(LENGTH)
    values = np.zeros(LENGTH)
    for index in range(1, LENGTH):
        values[index] = 0.95 * values[index - 1] + drive[index]
    times = np.arange(LENGTH) / RATE
    values += 2.0 * np.cos(2 * np.pi * 10.0 * times)
    values += 0.5 * np.cos(2 * np.pi * 50.0 * times)
    return values + 3.0


CASES = [
    {"name": "defaults"},
    {"name": "adaptive", "adaptive": True},
    {"name": "adaptive_5_to_60_hz", "adaptive": True, "fmin": 5.0, "fmax": 60.0},
    {"name": "all_tapers_full", "low_bias": False, "normalization": "full"},
    {"name": "adaptive_kept_dc", "adaptive": True, "remove_dc": False},
    # A half-bandwidth of 1.2 gives int(2.4) = 2 tapers, and the low-bias
    # rule keeps 1: too few to adapt, so MNE combines them with fixed weights.
    {"name": "two_tapers_adaptive", "adaptive": True, "bandwidth": 0.6},
]


def main():
    x = signal()
    cases = []
    for case in CASES:
        settings = {key: value for key, value in case.items() if key != "name"}
        psd, freqs = psd_array_multitaper(x, RATE, verbose=False, **settings)
        cases.append(
            {
                "name": case["name"],
                "settings": settings,
                "frequencies": freqs.tolist(),
                "psd": psd.tolist(),
            }
        )
    tapers = {}
    for sym in (False, True):
        windows, ratios = dpss_windows(LENGTH, 4.0, 8, sym=sym, low_bias=False)
        tapers["symmetric" if sym else "periodic"] = {
            "windows": windows.tolist(),
            "ratios": ratios.tolist(),
        }
    out = {
        "mne_version": mne.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "rate": RATE,
        "signal": x.tolist(),
        "cases": cases,
        "tapers": tapers,
    }
    path = write_reference(__file__, "multitaper_reference_mne.json", out)
    print(path)


if __name__ == "__main__":
    main()
