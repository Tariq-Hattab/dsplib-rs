"""
###########################################################################
Writes FastICA fits of scikit-learn from an identity start.

The output is ``crates/dsplib-decomposition/tests/data/fastica_reference_sklearn.json``.
The input is the four-channel mixture of
``crates/dsplib-decomposition/scripts/make_reference_ica.py``. Each case fits
``FastICA`` with ``whiten="unit-variance"`` and records ``components_``, ``mean_`` and
``n_iter_``.

    python crates/dsplib-decomposition/scripts/make_reference_fastica.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np
import sklearn
from make_reference_ica import mixture
from sklearn.decomposition import FastICA

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

CASES = [
    {
        "name": "parallel_logcosh",
        "algorithm": "parallel",
        "fun": "logcosh",
        "components": 4,
    },
    {"name": "parallel_exp", "algorithm": "parallel", "fun": "exp", "components": 4},
    {"name": "parallel_cube", "algorithm": "parallel", "fun": "cube", "components": 4},
    {
        "name": "deflation_logcosh",
        "algorithm": "deflation",
        "fun": "logcosh",
        "components": 4,
    },
    {
        "name": "parallel_logcosh_3",
        "algorithm": "parallel",
        "fun": "logcosh",
        "components": 3,
    },
    {
        "name": "deflation_logcosh_3",
        "algorithm": "deflation",
        "fun": "logcosh",
        "components": 3,
    },
]


def main():
    x = mixture()
    cases = []
    for case in CASES:
        k = case["components"]
        fast = FastICA(
            n_components=k,
            algorithm=case["algorithm"],
            whiten="unit-variance",
            fun=case["fun"],
            w_init=np.eye(k),
            max_iter=200,
            tol=1e-4,
        )
        fast.fit(x.T)
        cases.append(
            {
                **case,
                "unmixing": fast.components_.tolist(),
                "mean": fast.mean_.tolist(),
                "iterations": int(fast.n_iter_),
            }
        )
    out = {
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "input": x.tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "fastica_reference_sklearn.json", out)
    print(path)


if __name__ == "__main__":
    main()
