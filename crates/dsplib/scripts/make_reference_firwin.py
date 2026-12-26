"""
###########################################################################
Writes FIR designs of SciPy's ``firwin`` for each band type at 500 Hz.

The output is ``crates/dsplib/tests/data/firwin_reference_scipy.json``. The cases
cover several windows and tap counts. Each case records the band in the
crate's ``FirBand`` form, the window in the crate's ``Window`` form, the tap
count and SciPy's coefficients.

    python crates/dsplib/scripts/make_reference_firwin.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import scipy
from scipy.signal import firwin

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 500.0
# (the band in the crate's form, SciPy's cutoff, SciPy's pass_zero)
BANDS = [
    ({"band": "lowpass", "cutoff_hz": 40.0}, 40.0, True),
    ({"band": "highpass", "cutoff_hz": 10.0}, 10.0, False),
    ({"band": "bandpass", "low_hz": 8.0, "high_hz": 32.0}, [8.0, 32.0], False),
    ({"band": "bandpass", "low_hz": 1.0, "high_hz": 200.0}, [1.0, 200.0], False),
    ({"band": "bandstop", "low_hz": 45.0, "high_hz": 55.0}, [45.0, 55.0], True),
]
# (the window in the crate's form, SciPy's window)
WINDOWS = [
    ("hamming", "hamming"),
    ({"kaiser": {"beta": 6.0}}, ("kaiser", 6.0)),
    ({"chebyshev": {"sidelobeAttenuation": 80.0}}, ("chebwin", 80.0)),
]


def main():
    cases = []
    for band, cutoff, pass_zero in BANDS:
        for window, scipy_window in WINDOWS:
            for taps in [31, 101]:
                coefficients = firwin(
                    taps, cutoff, window=scipy_window, pass_zero=pass_zero, fs=RATE
                )
                cases.append(
                    {
                        "band": band,
                        "window": window,
                        "taps": taps,
                        "coefficients": coefficients.tolist(),
                    }
                )
    out = {"scipy_version": scipy.__version__, "rate": RATE, "cases": cases}
    path = write_reference(__file__, "firwin_reference_scipy.json", out)
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
