"""
###########################################################################
Writes ICA fits with options away from their defaults.

The output is ``crates/dsplib-decomposition/tests/data/ica_options_reference.json``. The
fits come from python-picard, scikit-learn's FastICA and MNE's Infomax. The
input is the first 5000 samples of the mixture in
``crates/dsplib-decomposition/scripts/make_reference_ica.py``, and a copy of it
whitened by principal component analysis (PCA). Every case starts from a given
matrix, so no random start enters.

    python crates/dsplib-decomposition/scripts/make_reference_ica_options.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys
import warnings

import mne
import numpy as np
import picard
import sklearn
from make_reference_ica import mixture
from mne.preprocessing import infomax
from picard.densities import Exp, Tanh
from sklearn.decomposition import FastICA

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

SAMPLES = 5000
OFFSETS = [3.0, -2.0, 0.5, 1.5]


def start_matrix(k, seed):
    return np.random.default_rng(seed).standard_normal((k, k)) + 2.0 * np.eye(k)


def whitened(x):
    centered = x - x.mean(axis=1, keepdims=True)
    u, d, _ = np.linalg.svd(centered, full_matrices=False)
    return (u / d).T @ centered * np.sqrt(x.shape[1])


def picard_cases(x):
    shifted = x + np.array(OFFSETS)[:, None]
    cases = [
        ("exp_extended_from_ortho", x, {"fun": "exp", "ortho": True}),
        (
            "tanh_alpha",
            x,
            {"fun": Tanh(params={"alpha": 1.5}), "ortho": True, "extended": True},
        ),
        (
            "exp_alpha_not_extended",
            x,
            {"fun": Exp(params={"alpha": 0.5}), "ortho": True, "extended": False},
        ),
        ("no_whiten", x, {"whiten": False, "ortho": False, "extended": True}),
        (
            "no_centering",
            shifted,
            {"centering": False, "ortho": True, "extended": True},
        ),
        (
            "lbfgs_settings",
            x,
            {
                "m": 3,
                "ls_tries": 4,
                "lambda_min": 0.05,
                "ortho": False,
                "extended": True,
            },
        ),
        (
            "start_matrix",
            x,
            {"w_init": start_matrix(4, 7), "ortho": True, "extended": True},
        ),
        ("fastica_steps", x, {"fastica_it": 1, "ortho": True, "extended": True}),
        ("three_components", x, {"n_components": 3, "ortho": True, "extended": True}),
    ]
    out = []
    for name, data, kwargs in cases:
        k = kwargs.get("n_components", 4)
        kwargs.setdefault("w_init", np.eye(k))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            whitening, w, _, iterations = picard.picard(
                data, max_iter=500, tol=1e-7, return_n_iter=True, **kwargs
            )
        unmixing = w if whitening is None else w @ whitening
        out.append(
            {
                "name": name,
                "unmixing": unmixing.tolist(),
                "whitening": None if whitening is None else whitening.tolist(),
                "iterations": int(iterations),
            }
        )
    return out


def fastica_cases(x, white):
    cases = [
        ("arbitrary_variance", x, {"whiten": "arbitrary-variance"}),
        ("prewhitened", white, {"whiten": False}),
        ("alpha_parallel", x, {"fun_args": {"alpha": 1.5}}),
        ("alpha_deflation", x, {"fun_args": {"alpha": 1.5}, "algorithm": "deflation"}),
        ("start_parallel", x, {"w_init": start_matrix(4, 11)}),
        (
            "start_deflation",
            x,
            {"w_init": start_matrix(4, 13), "algorithm": "deflation"},
        ),
        ("svd_solver", x, {"whiten_solver": "svd"}),
        ("eigh_solver", x, {"whiten_solver": "eigh"}),
    ]
    out = []
    for name, data, kwargs in cases:
        settings = {
            "n_components": None if kwargs.get("whiten") is False else 4,
            "algorithm": "parallel",
            "whiten": "unit-variance",
            "fun": "logcosh",
            "w_init": np.eye(4),
            "max_iter": 200,
            "tol": 1e-4,
            **kwargs,
        }
        fast = FastICA(**settings)
        fast.fit(data.T)
        out.append(
            {
                "name": name,
                "unmixing": fast.components_.tolist(),
                "iterations": int(fast.n_iter_),
            }
        )
    return out


def infomax_cases(white):
    n = white.shape[1]
    cases = [
        ("extended_one_block", {"block": n, "l_rate": 2e-5}),
        (
            "plain_without_bias",
            {"extended": False, "use_bias": False, "block": n, "l_rate": 2e-5},
        ),
        (
            "fixed_signs_from_start",
            {
                "ext_blocks": -1,
                "n_subgauss": 2,
                "weights": start_matrix(4, 17) / 3.0,
                "block": n,
                "l_rate": 2e-5,
            },
        ),
        ("restarts", {"block": n, "l_rate": 3e-3}),
        (
            "anneal_and_stop",
            {
                "block": n,
                "l_rate": 4e-5,
                "anneal_deg": 30.0,
                "anneal_step": 0.5,
                "blowup": 1.0,
                "blowup_fac": 0.7,
                "n_small_angle": 5,
                "w_change": 1e-9,
                "max_iter": 100,
                "kurt_size": n,
                "ext_blocks": 2,
            },
        ),
    ]
    out = []
    for name, kwargs in cases:
        # `infomax` trains `weights` in place, so record the start first.
        settings = {
            key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in kwargs.items()
        }
        arguments = {
            key: (value.copy() if isinstance(value, np.ndarray) else value)
            for key, value in kwargs.items()
        }
        unmixing, iterations = infomax(
            white.T, random_state=0, return_n_iter=True, verbose=False, **arguments
        )
        out.append(
            {
                "name": name,
                "settings": settings,
                "unmixing": unmixing.tolist(),
                "iterations": int(iterations),
            }
        )
    return out


def main():
    x = mixture()[:, :SAMPLES]
    white = whitened(x)
    out = {
        "picard_version": picard.__version__,
        "sklearn_version": sklearn.__version__,
        "mne_version": mne.__version__,
        "numpy_version": np.__version__,
        "input": x.tolist(),
        "white_input": white.tolist(),
        "offsets": OFFSETS,
        "start_matrices": {
            str(seed): start_matrix(4, seed).tolist() for seed in (7, 11, 13, 17)
        },
        "picard": picard_cases(x),
        "fastica": fastica_cases(x, white),
        "infomax": infomax_cases(white),
    }
    path = write_reference(__file__, "ica_options_reference.json", out)
    print(path)


if __name__ == "__main__":
    main()
