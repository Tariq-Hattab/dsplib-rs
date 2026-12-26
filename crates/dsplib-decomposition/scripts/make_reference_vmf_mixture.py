"""
###########################################################################
Writes von Mises-Fisher mixture fits and exact Bessel values.

The output is
``crates/dsplib-decomposition/tests/data/vmf_mixture_reference_spherecluster.json``.
Each fit case draws samples with ``spherecluster.sample_vMF`` from a fixed seed and fits
``_movMF`` from the stated initial means. The dimensions stay at 50 or below, where
spherecluster uses the exact normalizer. mpmath gives the Bessel logarithms, the Bessel
ratios and the exact concentrations at 50 significant digits.

spherecluster 0.1.7 needs scikit-learn 0.21. The versions used are Python 3.7,
NumPy 1.17, SciPy 1.3, scikit-learn 0.21.3 and mpmath 1.3.

    python crates/dsplib-decomposition/scripts/make_reference_vmf_mixture.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import mpmath
import numpy as np
import scipy
import sklearn
from spherecluster import sample_vMF
from spherecluster.von_mises_fisher_mixture import _movMF

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

CASES = [
    {
        "name": "soft_d3",
        "dimension": 3,
        "kappas": [8.0, 25.0, 60.0],
        "per": 60,
        "posterior": "soft",
        "seed": 1,
    },
    {
        "name": "hard_d3",
        "dimension": 3,
        "kappas": [8.0, 25.0, 60.0],
        "per": 60,
        "posterior": "hard",
        "seed": 1,
    },
    {
        "name": "soft_d10",
        "dimension": 10,
        "kappas": [20.0, 40.0, 40.0, 80.0],
        "per": 50,
        "posterior": "soft",
        "seed": 2,
    },
    {
        "name": "soft_d40",
        "dimension": 40,
        "kappas": [60.0, 150.0],
        "per": 60,
        "posterior": "soft",
        "seed": 3,
    },
]

ORDERS = [0.0, 0.5, 1.0, 4.5, 20.0, 99.5, 199.0, 250.0, 740.0, 741.0]
ARGUMENTS = [1e-6, 0.5, 5.0, 50.0, 300.0, 650.0, 2000.0]
RESULTANTS = [
    (3, 0.2),
    (3, 0.9),
    (10, 0.5),
    (40, 0.95),
    (1482, 0.3),
    (1482, 0.6),
    (1482, 0.97),
]


def unit(rows):
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def fit_case(case):
    np.random.seed(case["seed"])
    d = case["dimension"]
    means = unit(np.random.randn(len(case["kappas"]), d))
    samples = np.vstack(
        [sample_vMF(m, k, case["per"]) for m, k in zip(means, case["kappas"])]
    )
    samples = unit(samples)
    initial = unit(means + 0.3 * np.random.randn(*means.shape))
    centers, weights, concentrations, posterior, labels, _ = _movMF(
        samples,
        len(case["kappas"]),
        posterior_type=case["posterior"],
        max_iter=300,
        init=initial.copy(),
        tol=1e-6,
    )
    return {
        "name": case["name"],
        "posterior": case["posterior"],
        "dimension": d,
        "samples": samples.tolist(),
        "initial_means": initial.tolist(),
        "means": centers.tolist(),
        "weights": weights.tolist(),
        "concentrations": concentrations.tolist(),
        "posterior_rows": posterior.T.tolist(),
        "labels": [int(v) for v in labels],
    }


def bessel_rows():
    mpmath.mp.dps = 50
    rows = []
    for v in ORDERS:
        for x in ARGUMENTS:
            low = mpmath.besseli(v, x)
            high = mpmath.besseli(v + 1, x)
            rows.append(
                {
                    "order": v,
                    "x": x,
                    "log_i": float(mpmath.log(low)),
                    "ratio": float(high / low),
                }
            )
    return rows


def concentration_rows():
    mpmath.mp.dps = 50
    rows = []
    for d, r in RESULTANTS:
        v = mpmath.mpf(d) / 2 - 1

        def gap(kappa):
            return mpmath.besseli(v + 1, kappa) / mpmath.besseli(v, kappa) - r

        start = r * (d - r * r) / (1 - r * r)
        kappa = mpmath.findroot(gap, start)
        half = mpmath.mpf(d) / 2
        bessel = mpmath.log(mpmath.besseli(v, kappa))
        scale = half * mpmath.log(2 * mpmath.pi)
        rows.append(
            {
                "dimension": d,
                "resultant": r,
                "concentration": float(kappa),
                "log_normalizer": float(v * mpmath.log(kappa) - scale - bessel),
            }
        )
    return rows


def main():
    reference = {
        "versions": {
            "spherecluster": "0.1.7",
            "scikit-learn": sklearn.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "fits": [fit_case(case) for case in CASES],
        "bessel": bessel_rows(),
        "concentrations": concentration_rows(),
    }
    write_reference(__file__, "vmf_mixture_reference_spherecluster.json", reference)


if __name__ == "__main__":
    main()
