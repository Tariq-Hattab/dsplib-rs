"""
###########################################################################
Writes the covariance estimates of pyriemann's ``covariances``.

The output is ``crates/dsplib-stats/tests/data/covariances_reference_pyriemann.json``.
The inputs are seeded. ``mid`` and ``long`` take the two subset paths of
``fast_mcd``, above 500 and above 1500 samples. ``mcd`` gets ``random_state``,
which pyriemann passes to ``fast_mcd`` of scikit-learn. A direct call gives the
same matrix. Matrices and data are lists of channel rows.

    python crates/dsplib-stats/scripts/make_reference_covariances.py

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
import pyriemann
import scipy
import sklearn
from pyriemann.geometry import base as riemann_base
from pyriemann.geometry import covariance as riemann_covariance
from sklearn.covariance import fast_mcd

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

# pyriemann 0.12 reads ``ndarray.mT``, which NumPy 1.26 lacks. Its own code
# runs with that attribute replaced by the same transpose.
riemann_base.ctranspose = lambda X: np.conj(np.swapaxes(X, -1, -2))
_source = pathlib.Path(riemann_covariance.__file__).read_text(encoding="utf-8")
assert _source.count(".mT") == 7, _source.count(".mT")
exec(  # noqa: S102
    compile(
        _source.replace(".mT", ".swapaxes(-1, -2)"),
        riemann_covariance.__file__,
        "exec",
    ),
    riemann_covariance.__dict__,
)

NAMES = ["corr", "cov", "hub", "lwf", "mcd", "oas", "sch", "scm", "stu", "tyl"]
MCD_SEED = 7
# Settings other than the defaults, as pyriemann's keywords.
VARIANTS = [
    ("hub", {"q": 0.7}),
    ("hub", {"assume_centered": True, "tol": 1e-6, "n_iter_max": 200}),
    ("stu", {"nu": 3}),
    ("stu", {"nu": 0.5, "tol": 1e-7, "n_iter_max": 3}),
    ("tyl", {"norm": "determinant"}),
    ("tyl", {"assume_centered": True}),
    ("lwf", {"assume_centered": True}),
    ("oas", {"assume_centered": True}),
    ("scm", {"assume_centered": True}),
    ("mcd", {"random_state": 0}),
    ("mcd", {"random_state": 123456, "support_fraction": 0.8}),
]


def heavy_tailed(rng, channels, frames):
    """Mixed Gaussian sources with a few large samples and channel offsets."""
    mixing = rng.standard_normal((channels, channels)) + 2.0 * np.eye(channels)
    data = mixing @ rng.standard_normal((channels, frames))
    spikes = rng.choice(frames, size=max(frames // 12, 1), replace=False)
    data[:, spikes] += 8.0 * rng.standard_normal((channels, spikes.size))
    return data + rng.uniform(-3.0, 3.0, size=(channels, 1))


def estimate(data, name, keywords):
    keywords = dict(keywords)
    if name == "mcd":
        keywords.setdefault("random_state", MCD_SEED)
    matrix = riemann_covariance.covariances(data[None, ...], name, **keywords)[0]
    if name == "mcd":
        _, direct, _, _ = fast_mcd(data.T, **keywords)
        assert np.array_equal(matrix, direct)
    assert np.all(np.isfinite(matrix)), (name, keywords)
    return {"estimator": name, "keywords": keywords, "matrix": matrix.tolist()}


def main():
    rng = np.random.default_rng(20261113)
    inputs = {
        "small": heavy_tailed(rng, 4, 120),
        "wide": heavy_tailed(rng, 6, 40),
        "single": heavy_tailed(rng, 1, 50),
        "mid": heavy_tailed(rng, 3, 700),
        "long": heavy_tailed(rng, 2, 1600),
    }
    cases = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, data in inputs.items():
            for name in NAMES:
                if label == "single" and name == "corr":
                    # NumPy's `corrcoef` of one row is a scalar, which pyriemann rejects.
                    continue
                cases.append({"input": label, **estimate(data, name, {})})
        for name, keywords in VARIANTS:
            for label in ["small", "wide"]:
                cases.append(
                    {"input": label, **estimate(inputs[label], name, keywords)}
                )
    document = {
        "pyriemann_version": pyriemann.__version__,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "inputs": {label: data.tolist() for label, data in inputs.items()},
        "cases": cases,
    }
    path = "covariances_reference_pyriemann.json"
    print(write_reference(__file__, path, document), len(cases))


if __name__ == "__main__":
    main()
