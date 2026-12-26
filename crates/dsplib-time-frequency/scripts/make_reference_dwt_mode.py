"""
###########################################################################
Writes wavelet decompositions in each signal extension mode of PyWavelets.

The output is ``crates/dsplib-time-frequency/tests/data/dwt_mode_reference_pywt.json``.
The cases run ``wavedec`` and ``waverec`` for short and odd lengths and for levels past
the maximum. Each case records the wavelet, mode, length and level. The coefficients
follow, deepest first, and then the reconstruction. The case holds ``refused`` when
PyWavelets raises.

    python crates/dsplib-time-frequency/scripts/make_reference_dwt_mode.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys
import warnings

import numpy as np
import pywt

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

# (the wavelet in the crate's form, PyWavelets' name)
WAVELETS = [
    ({"daubechies": 1}, "db1"),
    ({"daubechies": 4}, "db4"),
    ({"symlet": 5}, "sym5"),
    ({"coiflet": 2}, "coif2"),
]
MODES = [
    "zero",
    "constant",
    "symmetric",
    "periodic",
    "smooth",
    "periodization",
    "reflect",
    "antisymmetric",
    "antireflect",
]
LENGTHS = [1, 2, 3, 7, 16, 33]
LEVELS = [1, 3]


def signal(length):
    index = np.arange(length)
    return np.sin(index * 0.37) + 0.01 * index + 0.3 * np.cos(index * 1.9)


def main():
    cases = []
    for wavelet, name in WAVELETS:
        for mode in MODES:
            for length in LENGTHS:
                for level in LEVELS:
                    case = {
                        "wavelet": wavelet,
                        "mode": mode,
                        "length": length,
                        "level": level,
                    }
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            coefficients = pywt.wavedec(
                                signal(length), name, mode=mode, level=level
                            )
                        except ValueError:
                            case["refused"] = True
                            cases.append(case)
                            continue
                        restored = pywt.waverec(coefficients, name, mode=mode)
                    case["coefficients"] = [c.tolist() for c in coefficients]
                    case["restored"] = restored.tolist()
                    cases.append(case)
    out = {"pywt_version": pywt.__version__, "cases": cases}
    path = write_reference(__file__, "dwt_mode_reference_pywt.json", out)
    print(
        f"wrote {len(cases)} cases, {sum('refused' in c for c in cases)} rejected, to {path}"
    )


if __name__ == "__main__":
    main()
