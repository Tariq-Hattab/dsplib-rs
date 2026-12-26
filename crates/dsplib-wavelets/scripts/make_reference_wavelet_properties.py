"""
###########################################################################
Writes the properties that PyWavelets lists for each of its wavelets.

The output is
``crates/dsplib-wavelets/tests/data/wavelet_properties_reference_pywt.json``. The
parameters of ``cmor``, ``shan`` and ``fbsp`` do not change the listed properties.

    python crates/dsplib-wavelets/scripts/make_reference_wavelet_properties.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import pywt

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

PARAMETERS = {"cmor": "cmor1.5-1.0", "shan": "shan1.5-1.0", "fbsp": "fbsp2-1.5-1.0"}


def main():
    discrete = []
    for name in pywt.wavelist(kind="discrete"):
        wavelet = pywt.Wavelet(name)
        discrete.append(
            {
                "name": name,
                "orthogonal": wavelet.orthogonal,
                "biorthogonal": wavelet.biorthogonal,
                "symmetry": wavelet.symmetry,
                "vanishing_moments": wavelet.vanishing_moments_psi,
                "filter_length": wavelet.dec_len,
            }
        )
    continuous = []
    for name in pywt.wavelist(kind="continuous"):
        wavelet = pywt.ContinuousWavelet(PARAMETERS.get(name, name))
        continuous.append(
            {
                "name": name,
                "complex": wavelet.complex_cwt,
                "symmetry": wavelet.symmetry,
            }
        )
    document = {
        "pywt_version": pywt.__version__,
        "discrete": discrete,
        "continuous": continuous,
    }
    path = "wavelet_properties_reference_pywt.json"
    print(write_reference(__file__, path, document), len(discrete), len(continuous))


if __name__ == "__main__":
    main()
