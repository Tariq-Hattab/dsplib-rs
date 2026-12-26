"""
###########################################################################
Writes minimum-phase filters of SciPy's ``minimum_phase``.

The output is ``crates/dsplib-filter/tests/data/minimum_phase_reference_scipy.json``.
The cases cover every ``method`` and ``half``, and a default, an even and an odd
``n_fft``.

Each case also holds how far SciPy's own result moves when every tap changes
by one unit in the last place. The stored value is the largest movement of
100 seeded trials. For the Hilbert method, 100 more trials add noise at the
FFT's rounding level to its real-valued spectrum. The Hilbert method takes the
log of a magnitude that is near zero at the stopband minimum. Ties between
minima decide the floor, so rounding there moves the taps by up to about 3e-3.

``hilbert_with_noise`` is adapted from ``scipy.signal.minimum_phase`` (SciPy
1.17.1, BSD-3-Clause), including its helper ``_dhtm``, with noise added to the
spectrum. With no noise it matches SciPy exactly.

    python crates/dsplib-filter/scripts/make_reference_minimum_phase.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys
import warnings

import numpy as np
import scipy
from scipy.fft import fft, ifft
from scipy.signal import firwin, minimum_phase, remez

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

FILTERS = {
    "lowpass 51": firwin(51, 0.3),
    "bandpass 101": firwin(101, [0.2, 0.4], pass_zero=False),
    "highpass 33": firwin(33, 0.6, pass_zero=False),
    "equiripple 40": remez(40, [0.0, 0.2, 0.3, 0.5], [1.0, 0.0]),
}
RNG = np.random.default_rng(20261108)


# SPDX-SnippetBegin
# SPDX-SnippetCopyrightText: 2001-2002 Enthought, Inc.
# SPDX-SnippetCopyrightText: 2003 SciPy Developers
# SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause
def hilbert_with_noise(taps, n_fft, noise):
    """Returns the taps of SciPy's ``minimum_phase(method='hilbert')`` with
    ``noise`` added to its real-valued spectrum."""
    if n_fft is None:
        n_fft = 2 ** int(np.ceil(np.log2(2 * (taps.size - 1) / 0.01)))
    n_half = taps.size // 2
    w = np.arange(n_fft, dtype=np.float64) * (2 * np.pi / n_fft * n_half)
    spectrum = np.real(fft(taps, n_fft) * np.exp(1j * w))
    spectrum = spectrum + noise * EPS * np.max(np.abs(spectrum))
    dp = max(spectrum) - 1
    ds = 0 - min(spectrum)
    scale = 4.0 / (np.sqrt(1 + dp + ds) + np.sqrt(1 - dp + ds)) ** 2
    magnitude = np.sqrt((spectrum + ds) * scale) + 1e-10
    sign = np.zeros(n_fft)
    middle = n_fft // 2
    sign[1:middle] = 1
    sign[middle + 1 :] = -1
    cepstrum = ifft(np.log(magnitude))
    phase = np.exp(fft(sign * cepstrum))
    recon = np.real(ifft(magnitude * phase))
    return recon[: n_half + taps.size % 2]


# SPDX-SnippetEnd


EPS = np.finfo(float).eps
SETTINGS = [
    ("homomorphic", True, None),
    ("homomorphic", False, None),
    ("homomorphic", True, 512),
    ("homomorphic", False, 1023),
    ("hilbert", True, None),
    ("hilbert", True, 1024),
    ("hilbert", True, 777),
]


def main():
    cases = []
    for name, taps in FILTERS.items():
        for method, half, n_fft in SETTINGS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = minimum_phase(taps, method=method, n_fft=n_fft, half=half)
                worst = 0.0
                for _ in range(100):
                    nudged = taps * (1.0 + RNG.choice([-1.0, 1.0], taps.size) * EPS)
                    moved = minimum_phase(nudged, method=method, n_fft=n_fft, half=half)
                    worst = max(worst, float(np.max(np.abs(moved - result))))
                if method == "hilbert":
                    assert np.array_equal(hilbert_with_noise(taps, n_fft, 0.0), result)
                    length = n_fft or 2 ** int(
                        np.ceil(np.log2(2 * (taps.size - 1) / 0.01))
                    )
                    for _ in range(100):
                        noisy = hilbert_with_noise(
                            taps, n_fft, RNG.standard_normal(length)
                        )
                        worst = max(worst, float(np.max(np.abs(noisy - result))))
            cases.append(
                {
                    "name": name,
                    "taps": taps.tolist(),
                    "method": method,
                    "half": half,
                    "n_fft": n_fft,
                    "minimum_phase": np.asarray(result).tolist(),
                    "scipy_ulp_sensitivity": worst,
                }
            )
    document = {"scipy_version": scipy.__version__, "cases": cases}
    path = write_reference(__file__, "minimum_phase_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
