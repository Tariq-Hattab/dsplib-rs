"""
###########################################################################
Writes signals resampled by SciPy's ``resample``.

The output is
``crates/dsplib-multirate/tests/data/fourier_resample_reference_scipy.json``. The cases
use no window, named windows and an array window. The inputs are real-valued signals,
complex signals and spectra (``domain="freq"``). They are resampled down, up and to the
same length, with even and odd lengths. The returned ``t`` is stored too.

    python crates/dsplib-multirate/scripts/make_reference_fourier_resample.py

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
from scipy.signal import resample

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RNG = np.random.default_rng(20261108)

# SciPy's ``window``, the crate's ``Window`` in JSON or "values".
WINDOWS = [
    (None, None),
    ("hann", "hann"),
    ("hamming", "hamming"),
    (("kaiser", 8.0), {"kaiser": {"beta": 8.0}}),
    ("values", "values"),
]
# Input and output lengths: down with even and odd shorter lengths, up,
# the same length, and short signals.
LENGTHS = [(200, 80), (201, 81), (200, 333), (199, 64), (64, 64), (7, 3), (4, 9)]


def main():
    real = RNG.standard_normal((2, 201)) + np.array([[2.0], [-0.5]])
    complex_signal = RNG.standard_normal(201) + 1j * RNG.standard_normal(201)
    cases = []
    for frames, num in LENGTHS:
        array_window = RNG.uniform(0.2, 1.0, frames)
        for scipy_window, window in WINDOWS:
            argument = array_window if scipy_window == "values" else scipy_window
            case = {"frames": frames, "num": num, "window": window}
            if scipy_window == "values":
                case["values"] = array_window.tolist()
            rows = real[:, :frames]
            case["real"] = resample(rows, num, axis=1, window=argument).tolist()
            for domain in ("time", "freq"):
                y = resample(
                    complex_signal[:frames], num, window=argument, domain=domain
                )
                case[f"complex_{domain}"] = [y.real.tolist(), y.imag.tolist()]
            cases.append(case)
    t = np.linspace(0.25, 3.0, 23)
    _, times = resample(real[0, :23], 57, t=t)
    document = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "real": real.tolist(),
        "complex": [complex_signal.real.tolist(), complex_signal.imag.tolist()],
        "cases": cases,
        "times_input": t.tolist(),
        "times_num": 57,
        "times": times.tolist(),
    }
    path = write_reference(__file__, "fourier_resample_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
