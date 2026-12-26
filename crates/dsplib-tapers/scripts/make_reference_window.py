"""
###########################################################################
Writes every SciPy window that the crate's ``Window`` names.

The output is ``crates/dsplib-tapers/tests/data/window_reference_scipy.json``. Both
samplings are covered at an odd and an even length and at lengths one and two. Each case
records the window name, its parameters, the sampling, the length and SciPy's values.

    python crates/dsplib-tapers/scripts/make_reference_window.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import scipy
from scipy.signal import windows

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

# SciPy's documented flat-top example, Heinzel's HFT90D.
HFT90D = [1, 1.942604, 1.340318, 0.440811, 0.043097]
# (the shape in the crate's serde form, the SciPy call)
SHAPES = [
    ("rectangular", lambda m, sym: windows.boxcar(m, sym=sym)),
    ("bartlett", lambda m, sym: windows.bartlett(m, sym=sym)),
    ("hann", lambda m, sym: windows.hann(m, sym=sym)),
    ("hamming", lambda m, sym: windows.hamming(m, sym=sym)),
    ("blackman", lambda m, sym: windows.blackman(m, sym=sym)),
    ("blackmanHarris", lambda m, sym: windows.blackmanharris(m, sym=sym)),
    ("nuttall", lambda m, sym: windows.nuttall(m, sym=sym)),
    ("flatTop", lambda m, sym: windows.flattop(m, sym=sym)),
    ({"kaiser": {"beta": 8.6}}, lambda m, sym: windows.kaiser(m, 8.6, sym=sym)),
    ({"tukey": {"alpha": 0.3}}, lambda m, sym: windows.tukey(m, 0.3, sym=sym)),
    ({"tukey": {}}, lambda m, sym: windows.tukey(m, sym=sym)),
    ("triangular", lambda m, sym: windows.triang(m, sym=sym)),
    ("parzen", lambda m, sym: windows.parzen(m, sym=sym)),
    ("bohman", lambda m, sym: windows.bohman(m, sym=sym)),
    ("bartlettHann", lambda m, sym: windows.barthann(m, sym=sym)),
    ("cosine", lambda m, sym: windows.cosine(m, sym=sym)),
    (
        {"exponential": {"tau": 3.5}},
        lambda m, sym: windows.exponential(m, tau=3.5, sym=sym),
    ),
    (
        {"gaussian": {"standardDeviation": 4.2}},
        lambda m, sym: windows.gaussian(m, 4.2, sym=sym),
    ),
    (
        {"generalGaussian": {"power": 1.5, "sigma": 5.0}},
        lambda m, sym: windows.general_gaussian(m, 1.5, 5.0, sym=sym),
    ),
    (
        {"generalCosine": {"terms": HFT90D}},
        lambda m, sym: windows.general_cosine(m, HFT90D, sym=sym),
    ),
    (
        {"generalCosine": {"terms": [0.5, 0.5]}},
        lambda m, sym: windows.general_cosine(m, [0.5, 0.5], sym=sym),
    ),
    (
        {"generalHamming": {"alpha": 0.6}},
        lambda m, sym: windows.general_hamming(m, 0.6, sym=sym),
    ),
    ("lanczos", lambda m, sym: windows.lanczos(m, sym=sym)),
    (
        {"chebyshev": {"sidelobeAttenuation": 100.0}},
        lambda m, sym: windows.chebwin(m, 100.0, sym=sym),
    ),
    (
        {"chebyshev": {"sidelobeAttenuation": 50.0}},
        lambda m, sym: windows.chebwin(m, 50.0, sym=sym),
    ),
    ({"taylor": {}}, lambda m, sym: windows.taylor(m, sym=sym)),
    (
        {"taylor": {"nearSidelobes": 6, "sidelobeLevel": 45.0, "normalize": False}},
        lambda m, sym: windows.taylor(m, nbar=6, sll=45, norm=False, sym=sym),
    ),
    (
        {"dpss": {"timeHalfBandwidth": 2.5}},
        lambda m, sym: windows.dpss(m, 2.5, sym=sym),
    ),
    (
        {"dpss": {"timeHalfBandwidth": 2.5, "norm": "subsample"}},
        lambda m, sym: windows.dpss(m, 2.5, sym=sym, norm="subsample"),
    ),
    (
        {"dpss": {"timeHalfBandwidth": 2.5, "norm": "unit_energy"}},
        lambda m, sym: windows.dpss(m, 2.5, sym=sym, norm=2),
    ),
]
LENGTHS = [1, 2, 31, 64]


def main():
    cases = []
    for shape, call in SHAPES:
        for length in LENGTHS:
            if isinstance(shape, dict) and "dpss" in shape and length < 6:
                continue
            for sampling in ["symmetric", "periodic"]:
                values = call(length, sampling == "symmetric")
                cases.append(
                    {
                        "shape": shape,
                        "sampling": sampling,
                        "length": length,
                        "values": values.tolist(),
                    }
                )
    # Shapes with one sampling or a sampling-only parameter.
    for beta in [4.0, 9.0]:
        for length in [2, 64]:
            cases.append(
                {
                    "shape": {"kaiserBesselDerived": {"beta": beta}},
                    "sampling": "symmetric",
                    "length": length,
                    "values": windows.kaiser_bessel_derived(length, beta).tolist(),
                }
            )
    for length in [31, 64]:
        cases.append(
            {
                "shape": {"exponential": {"tau": 3.0, "center": 5.0}},
                "sampling": "periodic",
                "length": length,
                "values": windows.exponential(length, 5.0, 3.0, sym=False).tolist(),
            }
        )
    out = {"scipy_version": scipy.__version__, "cases": cases}
    path = write_reference(__file__, "window_reference_scipy.json", out)
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
