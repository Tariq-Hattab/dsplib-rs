"""
###########################################################################
Writes adaptive multitaper weights and jackknife variances of nitime.

The output is ``crates/dsplib-spectrum/tests/data/jackknife_reference_nitime.json``. The
functions are ``adaptive_weights`` and ``jackknifed_sdf_variance``. The file
holds the transforms of a seeded signal under seven Slepian tapers, at an even
and an odd length. For the first 7, 4, 3 and 2 transforms it holds the
adaptive weights and the jackknife variance of the log spectrum, one-sided and
two-sided. The variance is computed with and without the adaptive weights.

    python crates/dsplib-spectrum/scripts/make_reference_jackknife.py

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
import warnings

import nitime
import numpy as np
from nitime.utils import adaptive_weights, dpss_windows, jackknifed_sdf_variance

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

TAPERS = 7


def transforms(length):
    rng = np.random.default_rng(20261117 + length)
    t = np.arange(length)
    signal = np.cumsum(rng.standard_normal(length)) * 0.2 + np.sin(0.7 * t)
    tapers, eigvals = dpss_windows(length, 4.0, TAPERS)
    return np.fft.fft(tapers * signal, axis=-1), eigvals


def main():
    out = {
        "nitime_version": nitime.__version__,
        "numpy_version": np.__version__,
        "inputs": [],
    }
    for length in (128, 95):
        yk, eigvals = transforms(length)
        entry = {
            "length": length,
            "re": yk.real.tolist(),
            "im": yk.imag.tolist(),
            "eigvals": eigvals.tolist(),
            "variance": [],
            "weights": [],
        }
        for count in (7, 4, 3, 2):
            for sides in ("onesided", "twosided"):
                with (
                    contextlib.redirect_stdout(io.StringIO()),
                    warnings.catch_warnings(),
                ):
                    warnings.simplefilter("error")
                    weights, nu = adaptive_weights(
                        yk[:count], eigvals[:count], sides=sides
                    )
                    entry["weights"].append(
                        {
                            "tapers": count,
                            "sides": sides,
                            "weights": weights.tolist(),
                            "nu": np.broadcast_to(nu, weights.shape[-1]).tolist(),
                        }
                    )
                    for adaptive in (True, False):
                        variance = jackknifed_sdf_variance(
                            yk[:count], eigvals[:count], sides=sides, adaptive=adaptive
                        )
                        entry["variance"].append(
                            {
                                "tapers": count,
                                "sides": sides,
                                "adaptive": adaptive,
                                "variance": variance.tolist(),
                            }
                        )
        out["inputs"].append(entry)
    path = write_reference(__file__, "jackknife_reference_nitime.json", out)
    print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
