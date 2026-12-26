"""
###########################################################################
Writes the smallest filter orders for digital filter specifications.

The output is ``crates/dsplib-filter/tests/data/iir_order_reference_scipy.json``. The
orders come from SciPy's ``buttord``, ``cheb1ord``, ``cheb2ord`` and ``ellipord`` for
low-pass, high-pass, band-pass and band-stop filters. Each case holds the specification
in hertz, the order and the sorted natural frequencies in hertz.

    python crates/dsplib-filter/scripts/make_reference_iir_order.py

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
from scipy.signal import buttord, cheb1ord, cheb2ord, ellipord

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 1000.0
FAMILIES = {
    "butterworth": buttord,
    "chebyshev_i": cheb1ord,
    "chebyshev_ii": cheb2ord,
    "elliptic": ellipord,
}
# (pass edges in hertz, stop edges in hertz)
SPECS = [
    ([100.0], [150.0]),
    ([400.0], [450.0]),
    ([150.0], [100.0]),
    ([10.0], [2.0]),
    ([100.0, 200.0], [50.0, 250.0]),
    ([8.0, 12.0], [5.0, 30.0]),
    ([50.0, 250.0], [100.0, 200.0]),
    ([40.0, 300.0], [100.0, 180.0]),
    ([55.0, 65.0], [58.0, 62.0]),
]
# (gpass, gstop) in decibels
GAINS = [(1.0, 40.0), (3.0, 60.0), (0.1, 80.0)]


def main():
    cases = []
    for family, function in FAMILIES.items():
        for pass_hz, stop_hz in SPECS:
            for gpass, gstop in GAINS:
                wp = pass_hz[0] if len(pass_hz) == 1 else pass_hz
                ws = stop_hz[0] if len(stop_hz) == 1 else stop_hz
                order, natural = function(wp, ws, gpass, gstop, fs=RATE)
                cases.append(
                    {
                        "family": family,
                        "pass_hz": pass_hz,
                        "stop_hz": stop_hz,
                        "pass_ripple_db": gpass,
                        "stop_attenuation_db": gstop,
                        "order": int(order),
                        "natural_hz": sorted(
                            np.atleast_1d(natural).astype(float).tolist()
                        ),
                    }
                )
    document = {"scipy_version": scipy.__version__, "rate": RATE, "cases": cases}
    path = write_reference(__file__, "iir_order_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
