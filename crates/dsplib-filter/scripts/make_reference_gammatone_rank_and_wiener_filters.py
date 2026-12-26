"""
###########################################################################
Writes reference values for several filters of SciPy and one of MNE.

The output is
``crates/dsplib-filter/tests/data/gammatone_rank_and_wiener_filters_reference.json``.
SciPy gives ``gammatone``, ``order_filter``, ``wiener``, ``detrend`` with breakpoints
and ``ndimage.median_filter`` with an ``origin``. MNE gives ``design_mne_c_filter``.

    python crates/dsplib-filter/scripts/make_reference_gammatone_rank_and_wiener_filters.py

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
import scipy
from scipy import ndimage, signal

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

SIGNAL = [3.0, -1.5, 7.25, 0.5, 2.0, 9.0, -4.0, 6.5, 1.0, 1.0, 8.75, -2.25, 5.5]
# (the boundary in the crate's form, SciPy's mode, SciPy's cval)
MODES = [
    ({"constant": {"value": 0.0}}, "constant", 0.0),
    ({"constant": {"value": 2.5}}, "constant", 2.5),
    ("edge", "nearest", 0.0),
    ("reflect", "reflect", 0.0),
    ("mirror", "mirror", 0.0),
    ("wrap", "wrap", 0.0),
]


def gammatone_cases():
    fir, iir = [], []
    for freq, fs, order, numtaps in [
        (440.0, 16000.0, None, None),
        (10.0, 250.0, None, None),
        (40.0, 1000.0, 1, 31),
        (40.0, 1000.0, 7, 64),
        (2000.0, 44100.0, 24, 200),
        (0.3, None, 3, 40),
    ]:
        b, _ = signal.gammatone(freq, "fir", order=order, numtaps=numtaps, fs=fs)
        fir.append(
            {
                "freq": freq,
                "fs": fs,
                "order": order,
                "numtaps": numtaps,
                "b": b.tolist(),
            }
        )
    for freq, fs in [(440.0, 16000.0), (10.0, 250.0), (99.0, 200.0), (0.3, None)]:
        b, a = signal.gammatone(freq, "iir", fs=fs)
        iir.append({"freq": freq, "fs": fs, "b": b.tolist(), "a": a.tolist()})
    return {"fir": fir, "iir": iir}


def order_filter_cases(x):
    cases = []
    for domain in [
        [1, 1, 1],
        [1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 0, 1, 0, 0, 1, 1],
        [1] * 15,
    ]:
        for rank in range(sum(domain)):
            y = signal.order_filter(x, np.array(domain), rank)
            cases.append({"domain": domain, "rank": rank, "output": y.tolist()})
    return cases


def wiener_cases(x):
    cases = []
    for size in [1, 2, 3, 4, 7, 13, 21]:
        for noise in [None, 0.0, 2.5, 100.0]:
            with np.errstate(all="ignore"):
                y = signal.wiener(x, size, noise)
            if not np.all(np.isfinite(y)):
                continue
            cases.append({"size": size, "noise": noise, "output": y.tolist()})
    return cases


def median_origin_cases(x):
    cases = []
    for boundary, mode, cval in MODES:
        for width in [1, 2, 3, 4, 7, 8]:
            for origin in range(-(width // 2), (width - 1) // 2 + 1):
                y = ndimage.median_filter(
                    x, size=width, mode=mode, cval=cval, origin=origin
                )
                cases.append(
                    {
                        "boundary": boundary,
                        "width": width,
                        "origin": origin,
                        "output": y.tolist(),
                    }
                )
    return cases


def detrend_cases():
    rng = np.random.default_rng(20261111)
    drift = 300.0 + 0.7 * np.arange(200) + np.cumsum(rng.standard_normal(200))
    cases = []
    for name, x in [("short", np.array(SIGNAL)), ("drift", drift)]:
        for bp in [
            [0],
            [5],
            [4, 9],
            [9, 4, 4],
            [0, 1, len(x)],
            [1, 2, 3],
            [len(x) - 1],
        ]:
            y = signal.detrend(x, bp=bp)
            cases.append({"signal": name, "breakpoints": bp, "output": y.tolist()})
    return {"signals": {"short": SIGNAL, "drift": drift.tolist()}, "cases": cases}


def cosine_squared_fir_cases():
    cases = []
    for sfreq, l_freq, h_freq, l_trans, h_trans in [
        (1000.0, None, 40.0, None, 5.0),
        (600.0, 1.0, 100.0, 0.5, 10.0),
        (250.0, 5.0, None, None, 5.0),
    ]:
        h = mne.filter.design_mne_c_filter(
            sfreq, l_freq, h_freq, l_trans, h_trans, verbose="error"
        )
        cases.append(
            {
                "sfreq": sfreq,
                "l_freq": l_freq,
                "h_freq": h_freq,
                "l_trans_bandwidth": l_trans,
                "h_trans_bandwidth": h_trans,
                "h": h.tolist(),
            }
        )
    return cases


def main():
    x = np.array(SIGNAL)
    out = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "mne_version": mne.__version__,
        "signal": SIGNAL,
        "gammatone": gammatone_cases(),
        "order_filter": order_filter_cases(x),
        "wiener": wiener_cases(x),
        "median_origin": median_origin_cases(x),
        "detrend": detrend_cases(),
        "design_mne_c_filter": cosine_squared_fir_cases(),
    }
    path = write_reference(
        __file__, "gammatone_rank_and_wiener_filters_reference.json", out
    )
    print(path, path.stat().st_size)
    for key in ("order_filter", "wiener", "median_origin"):
        print(key, len(out[key]))


if __name__ == "__main__":
    main()
