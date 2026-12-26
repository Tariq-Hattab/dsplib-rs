"""
###########################################################################
Writes denoising source separation (DSS) and detrending results of meegkit.

The output is ``crates/dsplib/tests/data/dss_detrend_options_reference.json``,
computed from seeded inputs. It covers ``dss0`` (``keep1``, ``keep2``, the
unmixing matrix), ``dss1`` and ``detrend`` (weights, the sinusoid and given
bases, trials, the returned weights and basis). Matrices are lists of rows.
Detrending data has one list per channel.

    python crates/dsplib/scripts/make_reference_dss_detrend_options.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import contextlib
import io
import pathlib
import sys

import meegkit
import numpy as np
from meegkit.detrend import detrend
from meegkit.dss import dss0, dss1

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def dss_cases(rng):
    n, c = 500, 6
    x = rng.standard_normal((n, c)) * np.array([3.0, 2.0, 1.0, 0.5, 0.05, 1.0])
    # One channel is a mix of two others, so a principal component is null.
    x[:, 5] = 0.5 * x[:, 0] - 0.25 * x[:, 1]
    t = np.arange(n)
    biased = x * (1.0 + np.sin(2 * np.pi * t / 50.0))[:, None]
    c0 = x.T @ x
    c1 = biased.T @ biased
    cases = []
    for keep1, keep2 in [(None, 1e-9), (3, 1e-9), (None, 1e-3), (2, 1e-3)]:
        todss, fromdss, pwr0, pwr1 = dss0(c0, c1, keep1, keep2)
        cases.append(
            {
                "keep": keep1,
                "threshold": keep2,
                "todss": todss.tolist(),
                "fromdss": fromdss.tolist(),
                "pwr0": pwr0.tolist(),
                "pwr1": pwr1.tolist(),
            }
        )
    return {"c0": c0.tolist(), "c1": c1.tolist(), "cases": cases}


def dss1_cases(rng):
    n, c, trials = 200, 5, 4
    t = np.arange(n)
    evoked = np.sin(2 * np.pi * t / 40.0)[:, None] * rng.standard_normal(c)
    x = rng.standard_normal((n, c, trials)) + evoked[:, :, None]
    cases = []
    for keep1, keep2 in [(None, 1e-12), (3, 1e-12)]:
        todss, fromdss, pwr0, pwr1 = dss1(x, None, keep1, keep2)
        cases.append(
            {
                "keep": keep1,
                "threshold": keep2,
                "todss": todss.tolist(),
                "fromdss": fromdss.tolist(),
                "pwr0": pwr0.tolist(),
                "pwr1": pwr1.tolist(),
            }
        )
    return {
        "trials": [x[:, :, k].T.tolist() for k in range(trials)],
        "cases": cases,
    }


def detrend_cases(rng):
    n, c = 400, 3
    t = np.linspace(-1, 1, n)
    x = rng.standard_normal((n, c)) * np.array([1.0, 5.0, 0.2])
    x += np.outer(3 * t + 2 * t**2, [1.0, -2.0, 0.5]) + 4.0
    x[50:60, 0] += 40.0
    x[300:320, 1] -= 90.0
    x[200:205, 2] += 6.0
    weights = np.ones((n, c))
    weights[100:140, :] = 0.0
    weights[250:260, 1] = 0.5
    custom = np.stack([t, np.abs(t), np.sin(7 * t)], axis=1)
    requests = [
        ("pooled", dict(order=2), None),
        ("pooled_one_fit", dict(order=3, n_iter=1), None),
        ("weights", dict(order=2), weights),
        ("sinusoids", dict(order=2, basis="sinusoids", threshold=2.5), None),
        ("custom", dict(order=1, basis=custom, n_iter=3), None),
        ("custom_weights", dict(order=1, basis=custom, n_iter=2), weights),
    ]
    cases = {}
    for name, arguments, w in requests:
        basis = arguments.get("basis")
        if isinstance(basis, np.ndarray):
            arguments = dict(arguments, basis=basis.copy())
        y, ww, r = detrend(x.copy(), w=None if w is None else w.copy(), **arguments)
        cases[name] = {
            "order": arguments["order"],
            "iterations": arguments.get("n_iter", 4),
            "threshold": arguments.get("threshold", 3),
            "basis": basis if isinstance(basis, (str, type(None))) else "custom",
            "weighted": w is not None,
            "samples": y.T.tolist(),
            "weights": ww.T.tolist(),
            "regressors": r.T.tolist(),
        }
    # Two trials: meegkit joins them in time. It returns the joined result
    # reshaped without folding, so it is joined again here and cut by trial.
    x3 = np.stack([x, x[::-1] * 0.5 + 1.0], axis=2)
    y, ww, r = detrend(x3.copy(), 2)
    y = y.reshape(2 * n, c).reshape(2, n, c).transpose(1, 2, 0)
    ww = ww.reshape(2 * n, c).reshape(2, n, c).transpose(1, 2, 0)
    cases["trials"] = {
        "order": 2,
        "iterations": 4,
        "threshold": 3,
        "basis": None,
        "weighted": False,
        "trials": [x3[:, :, k].T.tolist() for k in range(2)],
        "samples": [y[:, :, k].T.tolist() for k in range(2)],
        "weights": [ww[:, :, k].T.tolist() for k in range(2)],
        "regressors": r.T.tolist(),
    }
    return {
        "input": x.T.tolist(),
        "given_weights": weights.T.tolist(),
        "custom_basis": custom.T.tolist(),
        "cases": cases,
    }


def main():
    rng = np.random.default_rng(20261112)
    quiet = io.StringIO()
    with contextlib.redirect_stdout(quiet):
        out = {
            "meegkit_version": meegkit.__version__,
            "numpy_version": np.__version__,
            "dss0": dss_cases(rng),
            "dss1": dss1_cases(rng),
            "detrend": detrend_cases(rng),
        }
    path = write_reference(__file__, "dss_detrend_options_reference.json", out)
    print(path, path.stat().st_size)
    for case in out["dss0"]["cases"]:
        print("dss0", case["keep"], case["threshold"], np.array(case["todss"]).shape)
    for name, case in out["detrend"]["cases"].items():
        zeros = np.sum(np.array(case["weights"]) == 0)
        print("detrend", name, "zero weights", int(zeros))


if __name__ == "__main__":
    main()
