"""
###########################################################################
Writes the unmixing matrices of python-picard and scikit-learn's FastICA.

The output is ``crates/dsplib-decomposition/tests/data/ica_reference.json``. It holds a
deterministic four-channel mixture and the unmixing that each method returns
from an identity start. The unmixing includes the whitening. The test checks
the versions.

    python crates/dsplib-decomposition/scripts/make_reference_ica.py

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
from sklearn.decomposition import FastICA

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def mixture():
    rng = np.random.default_rng(20261003)
    n = 20000
    t = np.arange(n)
    sources = np.vstack(
        [
            np.sign(np.sin(0.013 * t)),
            rng.logistic(size=n),
            rng.uniform(-1, 1, size=n),
            rng.standard_normal(n) ** 3,
        ]
    )
    mixing = np.array(
        [
            [1.0, 0.5, -0.3, 0.2],
            [0.4, 1.0, 0.6, -0.5],
            [-0.2, 0.3, 1.0, 0.7],
            [0.6, -0.4, 0.1, 1.0],
        ]
    )
    return mixing @ sources


def main():
    # The FastICA generator imports mixture without running Picard.
    import picard

    x = mixture()
    out = {
        "picard_version": picard.__version__,
        "sklearn_version": sklearn.__version__,
        "input": x.tolist(),
        "cases": {},
    }
    for name, ortho in (("picard_ortho_extended", True), ("picard_extended", False)):
        k, w, _ = picard.picard(
            x, ortho=ortho, extended=True, w_init=np.eye(4), max_iter=500, tol=1e-7
        )
        out["cases"][name] = (w @ k).tolist()
    fast = FastICA(
        n_components=4,
        algorithm="parallel",
        whiten="unit-variance",
        fun="logcosh",
        w_init=np.eye(4),
        max_iter=200,
        tol=1e-4,
    )
    fast.fit(x.T)
    out["cases"]["fastica_parallel_logcosh"] = fast.components_.tolist()
    path = write_reference(__file__, "ica_reference.json", out)
    print(path)


if __name__ == "__main__":
    main()
