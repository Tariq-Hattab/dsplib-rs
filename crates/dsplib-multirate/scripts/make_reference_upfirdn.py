"""
###########################################################################
Writes resampled signals of SciPy's ``upfirdn`` and its polyphase functions.

The output is ``crates/dsplib-multirate/tests/data/upfirdn_reference_scipy.json``. It
covers ``signal.upfirdn`` in every edge mode, ``signal.resample_poly`` with given taps,
a designed window and every pad type, and ``signal.decimate`` with its FIR design. Each
case records the inputs in the crate's form and SciPy's output. The output is ``null``
when the case is rejected.

SciPy 1.17 reads past a one-sample signal in ``smooth``, returns NaN in
``line`` and divides by zero in ``reflect`` and ``antireflect``. Those cases
are not run and the crate rejects them.

    python crates/dsplib-multirate/scripts/make_reference_upfirdn.py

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
from scipy.signal import decimate, resample_poly, upfirdn

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

# (the padding in the crate's form, SciPy's mode, SciPy's cval)
UPFIRDN_MODES = [
    ({"constant": 0.0}, "constant", 0.0),
    ({"constant": 2.5}, "constant", 2.5),
    ("wrap", "wrap", None),
    ("edge", "edge", None),
    ("smooth", "smooth", None),
    ("symmetric", "symmetric", None),
    ("reflect", "reflect", None),
    ("antisymmetric", "antisymmetric", None),
    ("antireflect", "antireflect", None),
    ("line", "line", None),
]
NEEDS_TWO = {"smooth", "line", "reflect", "antireflect"}
BACKGROUNDS = ["mean", "median", "minimum", "maximum"]
TAPS = [0.25, -0.5, 1.0, 0.75, 0.125, -0.0625, 0.3]
FACTORS = [(1, 1), (3, 1), (1, 3), (3, 2), (2, 5), (7, 3)]


def attempt(call):
    try:
        return np.asarray(call()).tolist()
    except ValueError:
        return None


def main():
    rng = np.random.default_rng(20261108)
    long = rng.standard_normal(37).round(6)
    short = [np.array([1.5]), np.array([1.5, -2.0]), np.array([1.5, -2.0, 4.0])]
    upfirdn_cases = []
    for padding, mode, cval in UPFIRDN_MODES:
        kw = {"mode": mode} if cval is None else {"mode": mode, "cval": cval}
        for up, down in FACTORS:
            for signal in [long, *short]:
                upfirdn_cases.append(
                    {
                        "padding": padding,
                        "up": up,
                        "down": down,
                        "signal": signal.tolist(),
                        "output": None
                        if mode in NEEDS_TWO and len(signal) < 2
                        else attempt(lambda: upfirdn(TAPS, signal, up, down, **kw)),
                    }
                )
    poly_cases = []
    paddings = [(p, m, c) for p, m, c in UPFIRDN_MODES] + [
        (b, b, None) for b in BACKGROUNDS
    ]
    for padding, mode, cval in paddings:
        kw = {"padtype": mode} if cval is None else {"padtype": mode, "cval": cval}
        for up, down in [(3, 2), (2, 5), (1, 4), (6, 4)]:
            for filt in ["taps", "kaiser", "hamming"]:
                window = (
                    TAPS
                    if filt == "taps"
                    else ("kaiser", 5.0)
                    if filt == "kaiser"
                    else "hamming"
                )
                poly_cases.append(
                    {
                        "padding": padding,
                        "up": up,
                        "down": down,
                        "filter": filt,
                        "output": attempt(
                            lambda: resample_poly(long, up, down, window=window, **kw)
                        ),
                    }
                )
    decimate_cases = []
    for q, n, zero_phase in [
        (2, None, True),
        (3, None, False),
        (4, 10, True),
        (5, 7, False),
    ]:
        decimate_cases.append(
            {
                "factor": q,
                "order": n,
                "zero_phase": zero_phase,
                "output": decimate(
                    long, q, n=n, ftype="fir", zero_phase=zero_phase
                ).tolist(),
            }
        )
    document = {
        "scipy_version": scipy.__version__,
        "taps": TAPS,
        "signal": long.tolist(),
        "upfirdn": upfirdn_cases,
        "resample_poly": poly_cases,
        "decimate_fir": decimate_cases,
    }
    path = write_reference(__file__, "upfirdn_reference_scipy.json", document)
    rejected = sum(c["output"] is None for c in upfirdn_cases + poly_cases)
    print(path, len(upfirdn_cases), len(poly_cases), "rejected", rejected)


if __name__ == "__main__":
    main()
