"""
###########################################################################
Writes fast FFT lengths and resampled signals for option values of SciPy.

The output is
``crates/dsplib-multirate/tests/data/option_defaults_reference_scipy.json``. The lengths
come from ``scipy.fft.next_fast_len``, which MNE's FIR filtering uses for its
single-block FFT. The signals come from ``resample_poly`` with filters longer and
shorter than its default. Each filter is passed as an array ``window``. It is designed
as SciPy designs its own: ``firwin(2 * half_len + 1, 1 / max_rate, window)``.

    python crates/dsplib-multirate/scripts/make_reference_option_defaults.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np
import scipy
from scipy.fft import next_fast_len
from scipy.signal import firwin, resample_poly

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def main():
    rng = np.random.default_rng(20261112)
    x = rng.standard_normal(257)
    targets = [
        1,
        2,
        13,
        17,
        23,
        101,
        127,
        211,
        253,
        509,
        1021,
        2003,
        4099,
        10007,
        65537,
    ]
    cases = []
    for up, down in [(1, 4), (3, 2), (2, 7)]:
        max_rate = max(up, down)
        for half_length in [3, 10, 25]:
            half_len = half_length * max_rate
            taps = firwin(2 * half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0))
            for padtype in ["constant", "reflect"]:
                y = resample_poly(x, up, down, window=taps, padtype=padtype)
                cases.append(
                    {
                        "up": up,
                        "down": down,
                        "half_length": half_length,
                        "padtype": padtype,
                        "y": y.tolist(),
                    }
                )
    out = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "next_fast_len": [[target, int(next_fast_len(target))] for target in targets],
        "x": x.tolist(),
        "resample_poly": cases,
    }
    path = write_reference(__file__, "option_defaults_reference_scipy.json", out)
    print(path, path.stat().st_size, len(cases))


if __name__ == "__main__":
    main()
