"""
###########################################################################
Writes Welch spectra of MNE's ``psd_array_welch`` for channels with gaps.

The output is ``crates/dsplib-spectrum/tests/data/welch_gaps_reference.json``. NaN spans
shared by every channel split the signal. Each span is estimated alone, with a
shorter segment when the span is shorter than one. The estimates are averaged
by the weights of the spans. NaN in some channels only, or any infinity, makes
the estimates of those channels NaN.

NaN is stored as ``null``. Each infinite sample is stored as its
``[channel, sample]`` in ``infinite``.

    python crates/dsplib-spectrum/scripts/make_reference_welch_gaps.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import importlib.metadata
import pathlib
import sys
import warnings

import numpy as np
from mne.time_frequency import psd_array_welch

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 100.0
SEGMENT = 32
OVERLAP = 12


def nullable(values):
    return [None if not np.isfinite(v) else float(v) for v in np.ravel(values)]


def main():
    rng = np.random.default_rng(20261108)
    n = np.arange(400)
    clean = np.stack(
        [
            np.sin(2 * np.pi * 7.3 * n / RATE) + 0.4 * rng.standard_normal(n.size),
            np.cos(2 * np.pi * 21.0 * n / RATE) + 0.3 * rng.standard_normal(n.size),
        ]
    )
    variants = {}
    aligned = clean.copy()
    # Two gaps leave clean spans of 90, 170 and 95 samples.
    aligned[:, 90:130] = np.nan
    aligned[:, 300:305] = np.nan
    variants["aligned"] = aligned
    short = clean.copy()
    short[:, 20:380] = np.nan  # two spans shorter than a segment
    short[:, 395:] = np.nan
    variants["short_spans"] = short
    unaligned = clean.copy()
    unaligned[0, 50:60] = np.nan
    variants["unaligned"] = unaligned
    infinite = clean.copy()
    infinite[1, 200] = np.inf
    variants["infinite"] = infinite
    cases = []
    for name, data in variants.items():
        for average in ["mean", "median"]:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                power, freqs = psd_array_welch(
                    data,
                    RATE,
                    n_fft=SEGMENT,
                    n_overlap=OVERLAP,
                    n_per_seg=SEGMENT,
                    average=average,
                    window="hamming",
                    verbose=False,
                )
            cases.append(
                {
                    "name": name,
                    "average": average,
                    "signal": nullable(data),
                    "infinite": np.argwhere(np.isinf(data)).tolist(),
                    "frequencies": freqs.tolist(),
                    "power": nullable(power),
                }
            )
    document = {
        "mne_version": importlib.metadata.version("mne"),
        "rate": RATE,
        "segment": SEGMENT,
        "overlap": OVERLAP,
        "channels": 2,
        "cases": cases,
    }
    path = write_reference(__file__, "welch_gaps_reference.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
