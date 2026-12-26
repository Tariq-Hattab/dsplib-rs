"""
###########################################################################
Writes the peaks that SciPy's ``signal.find_peaks`` returns for each
condition.

The output is ``crates/dsplib-spectrum/tests/data/find_peaks_reference_scipy.json``. It
also covers ``peak_prominences`` and ``peak_widths``. The signal is a seeded sum of
sinusoids and noise rounded to one decimal, so it has flat tops. Each case records the
crate's ``FindPeaksOptions`` and every property SciPy returns.

    python crates/dsplib-spectrum/scripts/make_reference_find_peaks.py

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

LENGTH = 400


def bound(value):
    if value is None:
        return None
    if np.ndim(value) == 0:
        return {"scalar": float(value)}
    return {"per_sample": [float(v) for v in value]}


def interval(condition):
    if condition is None:
        return None
    if isinstance(condition, tuple):
        return {"min": bound(condition[0]), "max": bound(condition[1])}
    return {"min": bound(condition), "max": None}


def main():
    rng = np.random.default_rng(20261111)
    index = np.arange(LENGTH)
    smooth = (
        np.sin(index * 0.21)
        + 0.6 * np.sin(index * 0.047 + 1.0)
        + 0.3 * rng.standard_normal(LENGTH)
    )
    x = np.round(smooth, 1)
    ramp = 0.2 + 0.001 * index
    cases_kwargs = [
        {},
        {"height": 0.5},
        {"height": (None, 0.8)},
        {"height": (-0.2, 1.1)},
        {"height": (ramp, None)},
        {"height": (ramp, ramp + 1.0)},
        {"threshold": 0.1},
        {"threshold": (0.05, 0.4)},
        {"threshold": (None, None)},
        {"distance": 1},
        {"distance": 7},
        {"distance": 12.5},
        {"distance": 60},
        {"prominence": 0.4},
        {"prominence": (0.2, 1.0)},
        {"prominence": (None, None), "wlen": 20},
        {"prominence": 0.3, "wlen": 9.5},
        {"prominence": 0.3, "wlen": 2},
        {"width": 3},
        {"width": (2.0, 9.0)},
        {"width": (None, None), "rel_height": 1.0},
        {"width": 1.5, "rel_height": 0.25, "wlen": 31},
        {"width": (None, None), "rel_height": 0.0},
        {"plateau_size": 2},
        {"plateau_size": (1, 2)},
        {"plateau_size": (None, None)},
        {
            "height": 0.0,
            "threshold": (None, 1.0),
            "distance": 5,
            "prominence": 0.2,
            "width": 1.0,
            "wlen": 61,
            "rel_height": 0.7,
            "plateau_size": (None, 3),
        },
    ]
    cases = []
    for kwargs in cases_kwargs:
        peaks, properties = signal.find_peaks(x, **kwargs)
        options = {
            "height": interval(kwargs.get("height")),
            "threshold": interval(kwargs.get("threshold")),
            "distance": kwargs.get("distance"),
            "prominence": interval(kwargs.get("prominence")),
            "width": interval(kwargs.get("width")),
            "wlen": kwargs.get("wlen"),
            "rel_height": kwargs.get("rel_height", 0.5),
            "plateau_size": interval(kwargs.get("plateau_size")),
        }
        cases.append(
            {
                "options": options,
                "peaks": peaks.tolist(),
                "properties": {
                    key: value.tolist() for key, value in properties.items()
                },
            }
        )
    peaks, _ = signal.find_peaks(x)
    standalone = []
    for wlen in [None, 15, 40.5]:
        prominences = signal.peak_prominences(x, peaks, wlen=wlen)
        for rel_height in [0.5, 0.9, 1.3]:
            widths = signal.peak_widths(x, peaks, rel_height=rel_height, wlen=wlen)
            standalone.append(
                {
                    "wlen": wlen,
                    "rel_height": rel_height,
                    "prominences": [a.tolist() for a in prominences],
                    "widths": [a.tolist() for a in widths],
                }
            )
    out = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "signal": x.tolist(),
        "cases": cases,
        "peaks": peaks.tolist(),
        "standalone": standalone,
    }
    path = write_reference(__file__, "find_peaks_reference_scipy.json", out)
    print(path, path.stat().st_size, [len(c["peaks"]) for c in cases])


if __name__ == "__main__":
    main()
