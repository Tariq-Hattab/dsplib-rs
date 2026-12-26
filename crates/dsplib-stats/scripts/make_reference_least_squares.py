"""
###########################################################################
Writes fits of SciPy's ``least_squares`` over its methods and options.

The output is ``crates/dsplib-stats/tests/data/least_squares_reference_scipy.json``. The
options are the method (``trf``, ``dogbox``, ``lm``), loss, ``x_scale``,
``jac`` scheme, ``diff_step``, bounds, ``tr_solver`` and ``tr_options``.

There are three problems: the Rosenbrock residuals, an exponential decay with
outliers, and a Gaussian peak on a line. The samples of the last two are
stored, so the test fits the same values. ``cases`` holds ``trf`` with the
exact solver and ``method_cases`` holds the rest.

    python crates/dsplib-stats/scripts/make_reference_least_squares.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import json
import pathlib
import sys
import warnings

import numpy as np
import scipy
from scipy.optimize import least_squares

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

INF = float("inf")


def rosenbrock(x):
    return np.array([10.0 * (x[1] - x[0] ** 2), 1.0 - x[0]])


def decay_samples():
    rng = np.random.default_rng(20261111)
    t = np.linspace(0.0, 10.0, 40)
    y = 0.5 + 2.0 * np.exp(-1.0 * t) + 0.1 * rng.standard_normal(t.size)
    y[[3, 11, 27, 35]] += [4.0, -3.0, 5.0, 2.5]
    return t, y


def peak_samples(t):
    rng = np.random.default_rng(20261112)
    clean = 1.5 * np.exp(-0.5 * ((t - 4.0) / 0.8) ** 2) + 0.2 + 0.05 * t
    return clean + 0.05 * rng.standard_normal(t.size)


def record(name, start, bound, setting, result):
    return {
        "problem": name,
        "x0": start.tolist(),
        "lower": None if bound is None else bound[0],
        "upper": None if bound is None else bound[1],
        "settings": setting,
        "x": result.x.tolist(),
        "cost": float(result.cost),
        "optimality": float(result.optimality),
        "nfev": int(result.nfev),
        "status": int(result.status),
    }


def method_cases(problems, bounds):
    """``dogbox``, ``lm`` and ``tr_solver="lsmr"``: one list of settings each."""
    tight = {"atol": 1e-12, "btol": 1e-12}
    plain = [{}, {"jac": "3-point"}, {"x_scale": "jac"}, {"diff_step": 1e-4}]
    plain += [{"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12}, {"max_nfev": 5}]
    robust = [{"loss": "soft_l1", "f_scale": 0.1}, {"loss": "cauchy", "f_scale": 0.5}]
    robust += [{"x_scale": "jac", "loss": "huber", "f_scale": 0.1}]
    lsmr = [{"tr_options": tight}, {"tr_options": {**tight, "maxiter": 50}}]
    lsmr += [{"tr_options": {**tight, "regularize": False}}, {"tr_options": {}}]
    lsmr += [
        {"tr_options": {**tight, "damp": 0.01}},
        {"tr_options": {**tight, "conlim": 1e12}},
    ]
    lsmr += [{"tr_options": tight, "x_scale": "jac"}]
    lsmr += [{"tr_options": tight, "loss": "soft_l1", "f_scale": 0.1}]
    groups = [
        ({"method": "dogbox"}, plain + robust, True),
        ({"method": "dogbox", "tr_solver": "lsmr"}, lsmr, True),
        ({"method": "trf", "tr_solver": "lsmr"}, lsmr, True),
        ({"method": "lm"}, plain + [{"x_scale": 1.0}], False),
    ]
    cases = []
    for name, (fun, x0, given) in problems.items():
        for base, settings, bounded in groups:
            for bound in bounds[name] if bounded else [None]:
                for setting in settings + [{"x_scale": given}]:
                    setting = {**base, **setting}
                    if "tr_solver" in setting:
                        setting.setdefault("tr_options", tight)
                    kwargs = dict(setting)
                    start = np.array(x0)
                    if bound is not None:
                        kwargs["bounds"] = bound
                        start = np.clip(start, np.array(bound[0]), np.array(bound[1]))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        result = least_squares(fun, start, **kwargs)
                    cases.append(record(name, start, bound, setting, result))
    return cases


def jacobian_cases(problems, jacobians, bounds):
    """A callable ``jac`` and ``jac="cs"`` for every method."""
    cases = []
    for name, (fun, x0, _) in problems.items():
        for method in ["trf", "dogbox", "lm"]:
            for bound in [None] if method == "lm" else bounds[name][:2]:
                for jac in ["callable", "cs"]:
                    kwargs = {
                        "method": method,
                        "jac": jacobians[name] if jac == "callable" else jac,
                    }
                    start = np.array(x0)
                    if bound is not None:
                        kwargs["bounds"] = bound
                        start = np.clip(start, np.array(bound[0]), np.array(bound[1]))
                    result = least_squares(fun, start, **kwargs)
                    cases.append(
                        record(
                            name, start, bound, {"method": method, "jac": jac}, result
                        )
                    )
    return cases


def main():
    t, y = decay_samples()
    y_peak = peak_samples(t)

    def rosenbrock_jac(x):
        return np.array([[-20.0 * x[0], 10.0], [-1.0, 0.0]])

    def decay_jac(x):
        grown = np.exp(x[2] * t)
        return np.stack([np.ones_like(t), grown, x[1] * t * grown], axis=1)

    def peak_jac(x):
        offset = (t - x[1]) / x[2]
        bell = np.exp(-0.5 * (offset * offset))
        slope = x[0] * bell * offset / x[2]
        return np.stack([bell, slope, slope * offset, np.ones_like(t), t], axis=1)

    def decay(x):
        return x[0] + x[1] * np.exp(x[2] * t) - y

    def peak(x):
        bell = x[0] * np.exp(-0.5 * ((t - x[1]) / x[2]) ** 2)
        return bell + x[3] + x[4] * t - y_peak

    problems = {
        "rosenbrock": (rosenbrock, [2.0, 2.0]),
        # A zero rate would make two Jacobian columns equal at the start.
        "decay": (decay, [1.0, 1.0, -0.5]),
    }
    bounds = {
        "rosenbrock": [None, ([-INF, 1.5], [INF, INF]), ([-3.0, -3.0], [0.5, 3.0])],
        "decay": [
            None,
            ([0.0, 0.0, -5.0], [3.0, 5.0, 0.0]),
            ([-INF, 0.0, -INF], [INF, INF, 0.0]),
        ],
    }
    settings = [{}]
    settings += [
        {"loss": loss, "f_scale": 0.1}
        for loss in ["soft_l1", "huber", "cauchy", "arctan"]
    ]
    settings += [
        {"loss": "soft_l1", "f_scale": 2.0},
        {"loss": "cauchy", "f_scale": 0.5},
    ]
    settings += [
        {"jac": "3-point"},
        {"jac": "3-point", "loss": "huber", "f_scale": 0.1},
    ]
    settings += [
        {"x_scale": "jac"},
        {"x_scale": "jac", "loss": "cauchy", "f_scale": 0.1},
    ]
    settings += [{"diff_step": 1e-4}, {"diff_step": 1e-3, "jac": "3-point"}]
    settings += [{"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12}, {"max_nfev": 5}]

    cases = []
    for name, (fun, x0) in problems.items():
        given = [0.5, 2.0] if name == "rosenbrock" else [1.0, 10.0, 0.1]
        for bound in bounds[name]:
            for setting in settings + [{"x_scale": given}]:
                kwargs = dict(setting)
                if bound is not None:
                    kwargs["bounds"] = bound
                start = np.array(x0)
                if bound is not None:
                    start = np.clip(start, np.array(bound[0]), np.array(bound[1]))
                result = least_squares(fun, start, method="trf", **kwargs)
                cases.append(record(name, start, bound, setting, result))
    every = {
        "rosenbrock": (rosenbrock, [2.0, 2.0], [0.5, 2.0]),
        "decay": (decay, [1.0, 1.0, -0.5], [1.0, 10.0, 0.1]),
        "peak": (peak, [1.0, 3.5, 1.0, 0.0, 0.0], [1.0, 4.0, 1.0, 0.5, 0.1]),
    }
    bounds["peak"] = [
        None,
        ([0.0, 0.0, 0.1, -1.0, -1.0], [1.2, 10.0, 5.0, 1.0, 1.0]),
        ([-INF, 3.0, 0.9, -INF, 0.0], [INF, INF, INF, INF, INF]),
    ]
    others = method_cases(every, bounds)
    jacobians = {"rosenbrock": rosenbrock_jac, "decay": decay_jac, "peak": peak_jac}
    others += jacobian_cases(every, jacobians, bounds)
    out = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "t": t.tolist(),
        "y": y.tolist(),
        "y_peak": y_peak.tolist(),
        "cases": cases,
        "method_cases": others,
    }
    text = json.dumps(out).replace("-Infinity", '"-inf"').replace("Infinity", '"inf"')
    path = write_reference(
        __file__, "least_squares_reference_scipy.json", json.loads(text)
    )
    print(path, path.stat().st_size, len(cases))
    print(sorted({c["status"] for c in cases}), max(c["nfev"] for c in cases))
    print(
        len(others),
        sorted({c["status"] for c in others}),
        max(c["nfev"] for c in others),
    )


if __name__ == "__main__":
    main()
