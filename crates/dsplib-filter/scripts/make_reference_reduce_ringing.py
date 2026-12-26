"""
###########################################################################
Writes the outputs of meegkit's ``reduce_ringing``, ``prony`` and ``stmcb``.

The output is ``crates/dsplib-filter/tests/data/reduce_ringing_reference.json``,
computed from seeded inputs. A block has one list per channel.

    python crates/dsplib-filter/scripts/make_reference_reduce_ringing.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import meegkit
import numpy as np
import scipy
from meegkit.detrend import reduce_ringing
from meegkit.utils.sig import prony, stmcb
from scipy.signal import butter, lfilter

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def impulse_response(rng, count, noise):
    b, a = butter(3, 0.3)
    pulse = np.zeros(count)
    pulse[0] = 1.0
    return lfilter(b, a, pulse) + noise * rng.standard_normal(count)


def prony_cases(rng):
    cases = []
    for count, nb, na, noise in [
        (40, 3, 3, 0.0),
        (40, 3, 3, 0.01),
        (40, 0, 3, 0.01),
        (40, 2, 4, 0.01),
        (40, 5, 2, 0.01),
        (40, 3, 0, 0.01),
        (64, 8, 8, 0.01),
        # Fewer equations than denominator coefficients.
        (6, 3, 3, 0.01),
        (5, 3, 3, 0.01),
    ]:
        h = impulse_response(rng, count, noise)
        b, a = prony(h, nb, na)
        cases.append(
            {
                "h": h.tolist(),
                "nb": nb,
                "na": na,
                "b": np.atleast_1d(b).tolist(),
                "a": np.atleast_1d(a).tolist(),
            }
        )
    return cases


def stmcb_cases(rng):
    cases = []
    for count, q, p, niter, noise, start in [
        (40, 3, 3, 1, 0.0, "default"),
        (40, 3, 3, 1, 0.01, "default"),
        (40, 3, 3, 5, 0.01, "default"),
        (40, 3, 3, 20, 0.01, "default"),
        (40, 2, 5, 4, 0.01, "default"),
        (40, 5, 2, 4, 0.01, "default"),
        (200, 8, 8, 20, 0.001, "default"),
        (40, 3, 3, 3, 0.01, "prony"),
        (40, 3, 3, 3, 0.01, "given"),
    ]:
        x = impulse_response(rng, count, noise)
        a_in = None
        if start == "prony":
            a_in = np.asarray(prony(x, 0, p)[1])
        elif start == "given":
            a_in = np.array([1.0, -0.9, 0.3, -0.05])
        b, a = stmcb(x, q=q, p=p, niter=niter, a_in=a_in)
        cases.append(
            {
                "x": x.tolist(),
                "q": q,
                "p": p,
                "niter": niter,
                "start": start,
                "a_in": None if a_in is None else a_in.tolist(),
                "b": np.atleast_1d(b).tolist(),
                "a": np.atleast_1d(a).tolist(),
            }
        )
    return cases


def ringing_cases(rng):
    n_times, n_chans = 1200, 3
    events = np.array([30, 200, 520, 580, 900, 1150])
    b, a = butter(4, 0.2)
    drive = np.zeros((n_times, n_chans))
    drive[events] = rng.uniform(2.0, 5.0, (events.size, n_chans))
    x = lfilter(b, a, drive, axis=0) + 0.05 * rng.standard_normal((n_times, n_chans))
    cases = []
    for n_samples, extra in [(100, 50), (60, 10)]:
        y = reduce_ringing(x, events, n_samples=n_samples, extra=extra)
        cases.append({"n_samples": n_samples, "extra": extra, "y": y.T.tolist()})
    return {"x": x.T.tolist(), "events": events.tolist(), "cases": cases}


def main():
    rng = np.random.default_rng(20261112)
    payload = {
        "meegkit_version": meegkit.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "prony": prony_cases(rng),
        "stmcb": stmcb_cases(rng),
        "reduce_ringing": ringing_cases(rng),
    }
    out = write_reference(__file__, "reduce_ringing_reference.json", payload)
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
