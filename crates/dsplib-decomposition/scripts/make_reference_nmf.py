"""
###########################################################################
Writes nonnegative matrix factorizations (NMF) of scikit-learn.

The output is ``crates/dsplib-decomposition/tests/data/nmf_reference_sklearn.json``. The
cases cover both solvers, every initialization and the penalties. The inputs
are exact formulas, so the test rebuilds them bit for bit. The file holds only
the results.

    python crates/dsplib-decomposition/scripts/make_reference_nmf.py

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
import sklearn
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def data(n_samples, n_features, offset, baseline):
    """Integers below 257 over 64 plus a baseline. A zero baseline preserves zeros."""
    i = np.arange(n_samples, dtype=np.int64)[:, None]
    j = np.arange(n_features, dtype=np.int64)[None, :]
    plane = i * 131 + j * 71
    products = ((i * j) % 97) * 17
    squares = ((i * i) % 89) * 5
    mixed = (plane + products + squares + offset) % 257
    return np.where(mixed % 5 == 0, 0, mixed) / 64.0 + baseline


SHAPES = {
    "tall": (30, 12, 3, 0.0),
    "wide": (14, 40, 11, 0.0),
    "positive": (24, 16, 7, 0.25),
}


def fit(shape, w0=None, h0=None, **kwargs):
    n_samples, n_features, offset, baseline = SHAPES[shape]
    x = data(n_samples, n_features, offset, baseline)
    model = NMF(**kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        w = model.fit_transform(x, W=w0, H=h0)
        fresh = data(5, n_features, offset + 1, baseline)
        transformed = model.transform(fresh)
    return {
        "shape": shape,
        "arguments": dict(kwargs),
        "n_components": int(model.n_components_),
        "w": w.ravel().tolist(),
        "h": model.components_.ravel().tolist(),
        "n_iter": int(model.n_iter_),
        "reconstruction_err": float(model.reconstruction_err_),
        "transform": transformed.ravel().tolist(),
    }


def custom_start(shape, n_components):
    """Positive factors from a formula, so the test builds the same start."""
    n_samples, n_features, _, _ = SHAPES[shape]
    w = (np.arange(n_samples * n_components) * 37) % 11 + 1
    h = (np.arange(n_components * n_features) * 53) % 13 + 1
    w = w.reshape(n_samples, n_components) / 8.0
    h = h.reshape(n_components, n_features) / 8.0
    return w, h


def main():
    cases = []
    for shape in ("tall", "wide"):
        for init in (None, "random", "nndsvd", "nndsvda", "nndsvdar"):
            cases.append(fit(shape, n_components=4, init=init, random_state=5))
        cases.append(
            fit(shape, n_components=3, init="random", random_state=2, shuffle=True)
        )
        cases.append(
            fit(
                shape,
                n_components=4,
                init="nndsvda",
                alpha_W=0.01,
                l1_ratio=0.5,
                random_state=0,
            )
        )
        cases.append(
            fit(
                shape,
                n_components=4,
                init="nndsvda",
                alpha_W=0.02,
                alpha_H=0.005,
                l1_ratio=1.0,
                random_state=0,
            )
        )
        for beta in ("frobenius", "kullback-leibler", 1.5, 3.0):
            cases.append(
                fit(
                    shape,
                    n_components=4,
                    solver="mu",
                    beta_loss=beta,
                    init="nndsvda",
                    random_state=1,
                    max_iter=300,
                )
            )
        cases.append(
            fit(
                shape,
                n_components=4,
                solver="mu",
                beta_loss="kullback-leibler",
                init="nndsvdar",
                alpha_W=0.01,
                alpha_H=0.02,
                l1_ratio=0.3,
                random_state=4,
            )
        )
        cases.append(
            fit(
                shape,
                n_components=4,
                solver="mu",
                init="random",
                random_state=8,
                alpha_W=0.005,
                l1_ratio=0.0,
            )
        )
    # A fixed iteration count, on the tall shape only. On the wide shape a change of
    # 1e-14 in the data changes the result after ten iterations.
    cases.append(
        fit(
            "tall",
            n_components=4,
            init="nndsvda",
            alpha_W=0.01,
            random_state=0,
            tol=0.0,
            max_iter=60,
        )
    )
    # More components than the shorter side: the default start is random.
    cases.append(fit("tall", n_components=14, random_state=6, max_iter=50))
    for solver in ("cd", "mu"):
        w0, h0 = custom_start("tall", 3)
        cases.append(
            fit(
                "tall",
                w0=w0,
                h0=h0,
                n_components=3,
                init="custom",
                solver=solver,
                random_state=0,
            )
        )
    for beta in ("itakura-saito", 0.5):
        cases.append(
            fit(
                "positive",
                n_components=3,
                solver="mu",
                beta_loss=beta,
                init="nndsvda",
                random_state=3,
                max_iter=200,
            )
        )
    state = np.random.RandomState(7)
    out = {
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "shapes": {key: list(value) for key, value in SHAPES.items()},
        "probe": data(5, 12, 3, 0.0)[4].tolist(),
        "standard_normal_seed_7": state.standard_normal(7).tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "nmf_reference_sklearn.json", out)
    print(len(cases), path.stat().st_size)


main()
