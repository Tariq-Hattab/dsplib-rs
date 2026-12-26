"""
###########################################################################
Writes short-time Fourier transforms with each ``boundary`` extension.

The output is
``crates/dsplib-time-frequency/tests/data/stft_boundary_reference_scipy.json``. The
transform is SciPy's ``signal.stft``, with and without ``padded``, at even and
odd windows and a hop above the window. Each case records the crate's
``StftOptions`` fields that vary, the frame times and the coefficients. The
coefficients are real parts and imaginary parts, frequency-major.

    python crates/dsplib-time-frequency/scripts/make_reference_stft_boundary.py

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
from scipy import signal

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 100.0
LENGTH = 50
# (window samples, hop samples, FFT samples)
GEOMETRIES = [(8, 3, 8), (7, 2, 10), (4, 6, 4), (50, 7, 50)]
# (the crate's boundary, SciPy's boundary)
BOUNDARIES = [
    ("none", None),
    ("zeros", "zeros"),
    ("even", "even"),
    ("odd", "odd"),
    ("constant", "constant"),
]


def main():
    index = np.arange(LENGTH)
    x = np.sin(index * 0.37) + 0.02 * index + 0.4 * np.cos(index * 2.1) + 0.5
    cases = []
    for window, hop, fft in GEOMETRIES:
        for boundary, scipy_boundary in BOUNDARIES:
            for padded in [False, True]:
                for scaling in ["spectrum", "psd"]:
                    _, times, z = signal.stft(
                        x,
                        fs=RATE,
                        window="hann",
                        nperseg=window,
                        noverlap=window - hop,
                        nfft=fft,
                        detrend=False,
                        return_onesided=True,
                        boundary=scipy_boundary,
                        padded=padded,
                        scaling=scaling,
                    )
                    cases.append(
                        {
                            "window_samples": window,
                            "hop_samples": hop,
                            "fft_samples": fft,
                            "boundary": boundary,
                            "padded": padded,
                            "scaling": "spectrum"
                            if scaling == "spectrum"
                            else "density",
                            "times": times.tolist(),
                            "real": z.real.ravel().tolist(),
                            "imaginary": z.imag.ravel().tolist(),
                        }
                    )
    out = {
        "scipy_version": scipy.__version__,
        "rate": RATE,
        "signal": x.tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "stft_boundary_reference_scipy.json", out)
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
