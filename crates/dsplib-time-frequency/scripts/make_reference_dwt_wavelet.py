"""
###########################################################################
Writes the filter bank of every discrete wavelet in PyWavelets.

The output is
``crates/dsplib-time-frequency/tests/data/dwt_wavelet_reference_pywt.json``. It also
holds ``wavedec`` and ``waverec`` results with every biorthogonal, reverse biorthogonal
and discrete Meyer wavelet in each signal extension mode. Each wavelet is in the crate's
``DwtWavelet`` form.

    python crates/dsplib-time-frequency/scripts/make_reference_dwt_wavelet.py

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
import pywt

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

ORTHOGONAL = {"db": "daubechies", "sym": "symlet", "coif": "coiflet"}
BIORTHOGONAL = {"bior": "biorthogonal", "rbio": "reverse_biorthogonal"}
MODES = pywt.Modes.modes
LENGTH = 37
LEVEL = 2


def crate_form(name):
    """The crate's serde form of a PyWavelets wavelet name."""
    if name == "dmey":
        return "discrete_meyer"
    if name == "haar":
        return {"daubechies": 1}
    for family, variant in BIORTHOGONAL.items():
        if name.startswith(family):
            reconstruction, decomposition = name[len(family) :].split(".")
            return {variant: [int(reconstruction), int(decomposition)]}
    for family, variant in ORTHOGONAL.items():
        if name.startswith(family):
            return {variant: int(name[len(family) :])}
    raise ValueError(name)


def main():
    names = pywt.wavelist(kind="discrete")
    banks = [
        {
            "wavelet": crate_form(name),
            "filters": [list(f) for f in pywt.Wavelet(name).filter_bank],
        }
        for name in names
    ]
    index = np.arange(LENGTH)
    signal = np.sin(index * 0.37) + 0.01 * index + 0.3 * np.cos(index * 1.9)
    transforms = []
    for name in names:
        if not (name == "dmey" or name.startswith(tuple(BIORTHOGONAL))):
            continue
        for mode in MODES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                coefficients = pywt.wavedec(signal, name, mode=mode, level=LEVEL)
                restored = pywt.waverec(coefficients, name, mode=mode)
            transforms.append(
                {
                    "wavelet": crate_form(name),
                    "mode": mode,
                    "coefficients": [c.tolist() for c in coefficients],
                    "restored": restored.tolist(),
                }
            )
    out = {
        "pywt_version": pywt.__version__,
        "level": LEVEL,
        "signal": signal.tolist(),
        "banks": banks,
        "transforms": transforms,
    }
    path = write_reference(__file__, "dwt_wavelet_reference_pywt.json", out)
    print(f"wrote {len(banks)} banks and {len(transforms)} transforms to {path}")


if __name__ == "__main__":
    main()
