"""
###########################################################################
Writes the magnitude responses of SciPy's ``iirdesign`` filters.

The output is ``crates/dsplib-filter/tests/data/iirdesign_reference_scipy.json``. MNE
builds this filter from ``iir_params`` with ``gpass`` and ``gstop``. Each case holds the
specification in hertz and the magnitude of SciPy's sections on a grid of frequencies.
The check then does not depend on how the sections are paired.

    python crates/dsplib-filter/scripts/make_reference_iirdesign.py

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
from scipy.signal import iirdesign, sosfreqz

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 1000.0
FAMILIES = {
    "butterworth": "butter",
    "chebyshev_i": "cheby1",
    "chebyshev_ii": "cheby2",
    "elliptic": "ellip",
}
# (pass edges in hertz, stop edges in hertz, gpass, gstop)
SPECS = [
    ([100.0], [150.0], 1.0, 40.0),
    ([10.0], [2.0], 3.0, 60.0),
    ([100.0, 200.0], [50.0, 250.0], 1.0, 40.0),
    ([50.0, 250.0], [100.0, 200.0], 0.5, 50.0),
    ([55.0, 65.0], [58.0, 62.0], 1.0, 40.0),
]
FREQUENCIES = np.linspace(0.0, RATE / 2.0, 257)


def main():
    cases = []
    for family, ftype in FAMILIES.items():
        for pass_hz, stop_hz, gpass, gstop in SPECS:
            wp = pass_hz[0] if len(pass_hz) == 1 else pass_hz
            ws = stop_hz[0] if len(stop_hz) == 1 else stop_hz
            sos = np.asarray(
                iirdesign(wp, ws, gpass, gstop, ftype=ftype, output="sos", fs=RATE)
            )
            _, response = sosfreqz(sos, worN=FREQUENCIES, fs=RATE)
            cases.append(
                {
                    "family": family,
                    "pass_hz": pass_hz,
                    "stop_hz": stop_hz,
                    "pass_ripple_db": gpass,
                    "stop_attenuation_db": gstop,
                    "sections": len(sos),
                    "magnitude": np.abs(response).tolist(),
                }
            )
    document = {
        "scipy_version": scipy.__version__,
        "rate": RATE,
        "frequencies_hz": FREQUENCIES.tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "iirdesign_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
