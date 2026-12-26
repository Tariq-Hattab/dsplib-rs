"""
###########################################################################
Writes the Welch estimate of each segment from SciPy and MNE.

The output is ``crates/dsplib-spectrum/tests/data/welch_segments_reference.json``.
SciPy's ``signal.spectrogram`` runs in ``psd`` and ``complex`` modes. MNE's
``psd_array_welch`` runs with ``average=None`` and ``output="complex"``. Complex values
are stored as ``[real, imaginary]`` pairs. Each case stores every segment of one
frequency, then the next frequency.

    python crates/dsplib-spectrum/scripts/make_reference_welch_segments.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import importlib.metadata
import pathlib
import sys

import numpy as np
import scipy
from mne.time_frequency import psd_array_welch
from scipy.signal import spectrogram

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 100.0
SEGMENT = 32
OVERLAP = 12


def pairs(values):
    return [[float(v.real), float(v.imag)] for v in np.ravel(values)]


def main():
    rng = np.random.default_rng(20261108)
    n = np.arange(301)
    signal = np.sin(2 * np.pi * 7.3 * n / RATE) + 0.4 * rng.standard_normal(n.size)
    cases = []
    for scaling in ["density", "spectrum"]:
        for onesided in [True, False]:
            for nfft in [SEGMENT, 40]:

                def run(mode, nfft=nfft, onesided=onesided, scaling=scaling):
                    return spectrogram(
                        signal,
                        fs=RATE,
                        window="hamming",
                        nperseg=SEGMENT,
                        noverlap=OVERLAP,
                        nfft=nfft,
                        detrend="constant",
                        return_onesided=onesided,
                        scaling=scaling,
                        mode=mode,
                    )

                f, t, power = run("psd")
                _, _, coefficients = run("complex")
                cases.append(
                    {
                        "source": "scipy",
                        "scaling": scaling,
                        "sides": "one_sided" if onesided else "two_sided",
                        "padded_length": nfft,
                        "frequency_range": None,
                        "frequencies": f.tolist(),
                        "times": t.tolist(),
                        "power": power.ravel().tolist(),
                        "complex": pairs(coefficients),
                    }
                )
    for fmin, fmax in [(0.0, np.inf), (5.0, 20.0)]:
        kw = dict(
            sfreq=RATE,
            fmin=fmin,
            fmax=fmax,
            n_fft=SEGMENT,
            n_overlap=OVERLAP,
            n_per_seg=SEGMENT,
            window="hamming",
            verbose=False,
        )
        power, f = psd_array_welch(signal, average=None, **kw)
        coefficients, _ = psd_array_welch(signal, average=None, output="complex", **kw)
        cases.append(
            {
                "source": "mne",
                "scaling": "density",
                "sides": "one_sided",
                "padded_length": SEGMENT,
                "frequency_range": None if np.isinf(fmax) else [fmin, fmax],
                "frequencies": f.tolist(),
                "times": None,
                "power": power.ravel().tolist(),
                "complex": pairs(coefficients),
            }
        )
    document = {
        "scipy_version": scipy.__version__,
        "mne_version": importlib.metadata.version("mne"),
        "rate": RATE,
        "segment": SEGMENT,
        "overlap": OVERLAP,
        "signal": signal.tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "welch_segments_reference.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
