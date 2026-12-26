"""
###########################################################################
Writes signals filtered by the Ultimate Smoother and the SuperSmoother.

The output is ``crates/dsplib-filter/tests/data/smoother_reference_scipy.json``. The
coefficients follow the published equations of John Ehlers. SciPy's
``sosfilt`` runs the filters from the steady state at the first sample.

    python crates/dsplib-filter/scripts/make_reference_smoother.py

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

SAMPLES = np.arange(600)
SIGNAL = (
    np.sin(SAMPLES * 0.37) * 3 + np.cos(SAMPLES * 1.9) + 0.05 * SAMPLES + 2.5
).tolist()
PERIODS = [3.0, 8.0, 10.0, 20.0, 33.3, 120.0]


def section(kind, period):
    """The smoother of ``kind`` as one second-order section."""
    angle = 1.414 * np.pi / period
    decay = np.exp(-angle)
    c2, c3 = 2 * decay * np.cos(angle), -(decay**2)
    if kind == "ultimate":
        c1 = (1 + c2 - c3) / 4
        b = [1 - c1, 2 * c1 - c2, -(c1 + c3)]
    else:
        c1 = 1 - c2 - c3
        b = [c1 / 2, c1 / 2, 0.0]
    return np.array([[*b, 1.0, -c2, -c3]])


def main():
    x = np.array(SIGNAL)
    cases = []
    for kind in ["ultimate", "super"]:
        for period in PERIODS:
            sos = section(kind, period)
            y, _ = signal.sosfilt(sos, x, zi=signal.sosfilt_zi(sos) * x[0])
            cases.append({"kind": kind, "period": period, "output": y.tolist()})
    out = {"scipy_version": scipy.__version__, "signal": SIGNAL, "cases": cases}
    path = write_reference(__file__, "smoother_reference_scipy.json", out)
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
