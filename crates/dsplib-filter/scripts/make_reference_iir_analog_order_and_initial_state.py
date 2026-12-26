"""
###########################################################################
Writes filter orders for analog filters and filtering from a given state.

The output is
``crates/dsplib-filter/tests/data/iir_analog_order_and_initial_state_reference_scipy.json``.
The orders come from SciPy's ``buttord``, ``cheb1ord``, ``cheb2ord`` and ``ellipord``
with ``analog=True``. The filtered signals come from ``sosfilt`` with a given ``zi``.

    python crates/dsplib-filter/scripts/make_reference_iir_analog_order_and_initial_state.py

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


def main():
    estimators = {
        "butterworth": signal.buttord,
        "chebyshev_i": signal.cheb1ord,
        "chebyshev_ii": signal.cheb2ord,
        "elliptic": signal.ellipord,
    }
    bands = [
        (200.0, 300.0),
        (300.0, 200.0),
        ([20.0, 50.0], [14.0, 60.0]),
        ([14.0, 60.0], [20.0, 50.0]),
        ([1.0e3, 9.0e3], [3.0e3, 4.0e3]),
        (0.2, 7.5),
    ]
    orders = []
    for kind, estimate in estimators.items():
        for wp, ws in bands:
            for gpass, gstop in [(3.0, 40.0), (0.5, 60.0), (1.0, 25.0)]:
                order, wn = estimate(wp, ws, gpass, gstop, analog=True)
                orders.append(
                    {
                        "kind": kind,
                        "wp": np.atleast_1d(wp).tolist(),
                        "ws": np.atleast_1d(ws).tolist(),
                        "gpass": gpass,
                        "gstop": gstop,
                        "order": int(order),
                        "wn": np.atleast_1d(wn).tolist(),
                    }
                )

    rng = np.random.default_rng(20261112)
    x = rng.standard_normal(300)
    filtered = []
    for name, sos in [
        ("butter8_low", signal.butter(8, 0.2, output="sos")),
        (
            "ellip5_band",
            signal.ellip(5, 0.5, 50.0, [0.1, 0.4], btype="bandpass", output="sos"),
        ),
        ("cheby3_high", signal.cheby1(3, 1.0, 0.6, btype="highpass", output="sos")),
    ]:
        states = {
            "rest": np.zeros((sos.shape[0], 2)),
            "steady": signal.sosfilt_zi(sos) * x[0],
            "random": rng.standard_normal((sos.shape[0], 2)),
        }
        for label, zi in states.items():
            y, zf = signal.sosfilt(sos, x, zi=zi)
            filtered.append(
                {
                    "name": name,
                    "state": label,
                    "sos": sos.tolist(),
                    "zi": zi.tolist(),
                    "y": y.tolist(),
                    "zf": zf.tolist(),
                }
            )
    out = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "orders": orders,
        "x": x.tolist(),
        "sosfilt": filtered,
    }
    path = write_reference(
        __file__, "iir_analog_order_and_initial_state_reference_scipy.json", out
    )
    print(path, path.stat().st_size, len(orders), len(filtered))


if __name__ == "__main__":
    main()
