"""
###########################################################################
Writes principal component analysis (PCA) fits of scikit-learn.

The output is ``crates/dsplib-decomposition/tests/data/pca_solvers_reference.json``. The
``svd_solver`` values are "randomized", "arpack" and "auto". The input is an
exact formula, so the test rebuilds it bit for bit. The file holds only the
results.

    python crates/dsplib-decomposition/scripts/make_reference_pca_solvers.py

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
from sklearn.decomposition import PCA

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def data(n_samples, n_features, offset):
    """Integers below 257 over 64, each column scaled by a power of two."""
    i = np.arange(n_samples, dtype=np.int64)[:, None]
    j = np.arange(n_features, dtype=np.int64)[None, :]
    plane = i * 131 + j * 71
    products = ((i * j) % 97) * 17
    squares = ((i * i) % 89) * 5
    mixed = (plane + products + squares + offset) % 257
    scale = 2.0 ** -(j // 8).astype(float)
    return (mixed - 128) / 64.0 * scale


SHAPES = {"tall": (120, 40, 3), "wide": (40, 90, 11), "big": (510, 60, 29)}


def fit(shape, **kwargs):
    n_samples, n_features, offset = SHAPES[shape]
    x = data(n_samples, n_features, offset)
    model = PCA(**kwargs).fit(x)
    return {
        "shape": shape,
        "arguments": {key: value for key, value in kwargs.items()},
        "fit_svd_solver": model._fit_svd_solver,
        "n_components": int(model.n_components_),
        "components": model.components_.ravel().tolist(),
        "explained_variance": model.explained_variance_.tolist(),
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "singular_values": model.singular_values_.tolist(),
        "noise_variance": float(model.noise_variance_),
        "transform": model.transform(x[:4]).ravel().tolist(),
    }


def main():
    cases = []
    for shape in SHAPES:
        for n_components in (3, 10):
            for random_state in (0, 12345):
                cases.append(
                    fit(
                        shape,
                        n_components=n_components,
                        svd_solver="randomized",
                        random_state=random_state,
                    )
                )
        for normalizer in ("QR", "LU", "none", "auto"):
            for iterated_power in (0, 2, 5):
                if normalizer == "none" and iterated_power == 5:
                    continue
                cases.append(
                    fit(
                        shape,
                        n_components=6,
                        svd_solver="randomized",
                        random_state=7,
                        power_iteration_normalizer=normalizer,
                        iterated_power=iterated_power,
                    )
                )
        cases.append(
            fit(
                shape,
                n_components=4,
                svd_solver="randomized",
                random_state=3,
                n_oversamples=2,
                whiten=True,
            )
        )
        cases.append(
            fit(
                shape,
                n_components=20,
                svd_solver="randomized",
                random_state=1,
                n_oversamples=30,
            )
        )
        for n_components in (1, 5, None):
            cases.append(
                fit(
                    shape,
                    n_components=n_components,
                    svd_solver="arpack",
                    random_state=0,
                )
            )
    # The "auto" rule: randomized above 500 on the larger side with few components.
    cases.append(fit("big", n_components=5, random_state=2))
    cases.append(fit("big", n_components=50, random_state=2))
    cases.append(fit("tall", n_components=5, random_state=2))
    out = {
        "versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
        "shapes": {key: list(value) for key, value in SHAPES.items()},
        "probe": data(5, 20, 3)[4].tolist(),
        "means": {
            key: data(*value).mean(axis=0).tolist() for key, value in SHAPES.items()
        },
        "cases": cases,
    }
    path = write_reference(__file__, "pca_solvers_reference.json", out)
    print(len(cases), path.stat().st_size)


main()
