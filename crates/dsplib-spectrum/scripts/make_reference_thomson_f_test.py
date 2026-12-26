"""
###########################################################################
Writes the lines that nitime's ``detect_lines`` finds.

The output is
``crates/dsplib-spectrum/tests/data/thomson_f_test_reference_nitime.json``. The signal
is seeded noise with three sinusoids. The cases cover computed and given tapers,
``low_bias``, ``NFFT`` and ``p``. Each case holds the arguments, the F(2, K - 1)
threshold of nitime, and the frequencies and coefficients found.

    python crates/dsplib-spectrum/scripts/make_reference_thomson_f_test.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import nitime
import numpy as np
import scipy
from nitime.utils import detect_lines, dpss_windows
from scipy import stats

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

LENGTH = 512


def signal():
    rng = np.random.default_rng(20261114)
    n = np.arange(LENGTH)
    x = rng.standard_normal(LENGTH) + 1.5
    x += 2.0 * np.cos(2 * np.pi * 0.1 * n + 0.3)
    x += 1.0 * np.cos(2 * np.pi * 0.2513 * n - 1.1)
    x += 0.6 * np.cos(2 * np.pi * 0.4 * n + 2.0)
    return x


def main():
    x = signal()
    given, _ = dpss_windows(LENGTH, 3.0, 5)
    requests = [
        ("defaults", (4.0, 7), {}, None),
        ("low_bias", (4.0, 9), {"low_bias": True}, None),
        ("nfft", (4.0, 7), {"NFFT": 2048}, None),
        ("p", (2.5, 4), {}, 0.01),
        ("given", given, {}, 0.01),
        ("given_none", given, {}, None),
        ("given_nfft_p", given, {"NFFT": 1024}, 1e-4),
        # The threshold is below the statistic of one at zero frequency.
        ("threshold_below_one", (4.0, 7), {}, 0.6),
    ]
    cases = []
    for name, tapers, keywords, p in requests:
        found = detect_lines(x.copy(), tapers, p=p, **dict(keywords))
        # nitime returns an empty tuple when no bin passes.
        frequencies, beta = found if len(found) else ((), ())
        computed = not isinstance(tapers, np.ndarray)
        if not computed:
            count = tapers.shape[0]
        elif keywords.get("low_bias"):
            _, eigenvalues = dpss_windows(LENGTH, *tapers)
            count = int(np.sum(eigenvalues > 0.9))
        else:
            count = tapers[1]
        level = p if p else 1.0 / max(keywords.get("NFFT", LENGTH), LENGTH)
        cases.append(
            {
                "name": name,
                "time_bandwidth": tapers[0] if computed else None,
                "count": tapers[1] if computed else None,
                "low_bias": bool(keywords.get("low_bias", False)),
                "nfft": keywords.get("NFFT"),
                "p": p,
                "tapers_used": count,
                "threshold": float(stats.f.isf(level, 2, count - 1)),
                "frequencies": np.asarray(frequencies).tolist(),
                "beta_re": np.real(beta).tolist(),
                "beta_im": np.imag(beta).tolist(),
            }
        )
    document = {
        "nitime_version": nitime.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "input": x.tolist(),
        "given_tapers": given.tolist(),
        "cases": cases,
    }
    print(write_reference(__file__, "thomson_f_test_reference_nitime.json", document))


if __name__ == "__main__":
    main()
