"""
###########################################################################
Writes the frequency response of the uncorrected complex Morlet wavelet of
PyWavelets.

The output is ``crates/dsplib-wavelets/tests/data/gabor_reference_pywt.json``.
``cmorB-C`` with ``B = 2`` and ``C = w0 / (2 pi)`` is a multiple of the Gabor wavelet
with the frequency ``w0``. The response is the sum of its samples times ``exp(-i w t)``,
over the value at ``w0``.

    python crates/dsplib-wavelets/scripts/make_reference_gabor.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np
import pywt

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def response(center):
    wavelet = pywt.ContinuousWavelet(f"cmor2.0-{center}")
    wavelet.lower_bound, wavelet.upper_bound = -12.0, 12.0
    psi, time = wavelet.wavefun(level=13)
    peak = 2 * np.pi * center
    omegas = peak + np.array([-peak, -0.75 * peak, -2.0, -0.5, 0.0, 0.1, 1.0, 3.0])
    omegas = np.append(omegas, -0.2)
    values = np.exp(-1j * np.outer(omegas, time)) @ psi
    values /= np.exp(-1j * peak * time) @ psi
    assert np.max(np.abs(values.imag)) < 1e-14
    return {
        "omega0": peak,
        "omegas": omegas.tolist(),
        "response": values.real.tolist(),
    }


def main():
    document = {
        "pywt_version": pywt.__version__,
        "numpy_version": np.__version__,
        "responses": [response(center) for center in [0.25, 0.5, 1.0]],
    }
    print(write_reference(__file__, "gabor_reference_pywt.json", document))


if __name__ == "__main__":
    main()
