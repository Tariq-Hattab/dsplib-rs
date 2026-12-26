"""
###########################################################################
Writes a continuous wavelet transform with the Gabor wavelet, by NumPy.

The output is
``crates/dsplib-time-frequency/tests/data/gabor_cwt_reference_numpy.json``. The
transform multiplies the spectrum of a signal without its mean by the Gaussian of each
scale.

    python crates/dsplib-time-frequency/scripts/make_reference_gabor_cwt.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 100.0
LENGTH = 256


def main():
    rng = np.random.default_rng(20261227)
    signal = 5.0 + rng.standard_normal(LENGTH)
    signal += 2.0 * np.cos(2 * np.pi * 12.5 * np.arange(LENGTH) / RATE)
    omega0 = 5.0
    frequencies = [2.0, 12.5, 40.0]
    spectrum = np.fft.fft(signal - signal.mean())
    grid = 2 * np.pi * np.fft.fftfreq(LENGTH, 1 / RATE)
    coefficients = [
        np.fft.ifft(
            spectrum * np.exp(-((omega0 * grid / (2 * np.pi * f) - omega0) ** 2) / 2)
        )
        for f in frequencies
    ]
    document = {
        "numpy_version": np.__version__,
        "rate": RATE,
        "omega0": omega0,
        "frequencies": frequencies,
        "signal": signal.tolist(),
        "real": [row.real.tolist() for row in coefficients],
        "imaginary": [row.imag.tolist() for row in coefficients],
    }
    print(write_reference(__file__, "gabor_cwt_reference_numpy.json", document))


if __name__ == "__main__":
    main()
