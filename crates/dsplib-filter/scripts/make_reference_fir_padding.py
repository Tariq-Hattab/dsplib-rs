"""
###########################################################################
Writes signals filtered by MNE's ``filter_data`` in each ``np.pad`` mode.

The output is ``crates/dsplib-filter/tests/data/fir_padding_reference_mne.json``. It
covers every positional mode that MNE takes, on a signal longer than the filter and on a
shorter one. The filter is a zero-phase 40 Hz FIR low-pass at 500 Hz in MNE's default
design.

    python crates/dsplib-filter/scripts/make_reference_fir_padding.py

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

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 500.0
MODES = [
    "reflect_limited",
    "edge",
    "constant",
    "reflect",
    "symmetric",
    "linear_ramp",
    "wrap",
    "mean",
    "median",
    "minimum",
    "maximum",
]


def signal(frames):
    n = np.arange(frames)
    return 2.0 + np.sin(n * 0.21) + 0.4 * np.cos(n * 1.37) + 0.003 * n


def main():
    cases = []
    inputs = {}
    for frames in [1000, 120]:
        x = signal(frames)
        inputs[str(frames)] = x.tolist()
        for mode in MODES:
            y = mne.filter.filter_data(
                x[np.newaxis],
                RATE,
                None,
                40.0,
                method="fir",
                phase="zero",
                pad=mode,
                verbose=False,
            )[0]
            cases.append({"frames": frames, "pad": mode, "output": y.tolist()})
    out = {
        "mne_version": mne.__version__,
        "rate": RATE,
        "inputs": inputs,
        "cases": cases,
    }
    path = write_reference(__file__, "fir_padding_reference_mne.json", out)
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
