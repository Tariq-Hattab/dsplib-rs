"""
###########################################################################
Writes stationary wavelet transforms and wavelet packets of PyWavelets.

The output is
``crates/dsplib-time-frequency/tests/data/swt_packet_reference_pywt.json``. It covers
``swt``, ``iswt``, ``mra``, ``imra`` and the levels and reconstruction of the
one-dimensional ``WaveletPacket``. Wavelets are recorded as the crate's ``DwtWavelet``
values and modes as its ``DwtMode`` values.

    python crates/dsplib-time-frequency/scripts/make_reference_swt_packet.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np
import pywt

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

WAVELETS = [
    ("db1", {"daubechies": 1}),
    ("db4", {"daubechies": 4}),
    ("sym5", {"symlet": 5}),
    ("coif2", {"coiflet": 2}),
    ("bior2.4", {"biorthogonal": [2, 4]}),
    ("rbio3.1", {"reverse_biorthogonal": [3, 1]}),
]
MODES = [
    ("symmetric", "symmetric"),
    ("periodization", "periodization"),
    ("zero", "zero"),
    ("reflect", "reflect"),
]


def main():
    rng = np.random.default_rng(20261114)
    index = np.arange(96)
    x = np.sin(index * 0.31) + 0.01 * index + 0.3 * rng.standard_normal(96)
    odd = x[:75]

    swt = []
    for name, spec in WAVELETS:
        orthogonal = pywt.Wavelet(name).orthogonal
        for level, start_level, trim_approx, norm in [
            (None, 0, False, False),
            (3, 0, True, False),
            (2, 1, False, False),
            (3, 0, True, True),
            (4, 0, False, True),
        ]:
            if norm and not orthogonal:
                continue
            coeffs = pywt.swt(
                x,
                name,
                level=level,
                start_level=start_level,
                trim_approx=trim_approx,
                norm=norm,
            )
            if trim_approx:
                levels = [
                    {"approximation": coeffs[0].tolist(), "detail": coeffs[1].tolist()}
                ]
                levels += [
                    {"approximation": None, "detail": d.tolist()} for d in coeffs[2:]
                ]
            else:
                levels = [
                    {"approximation": a.tolist(), "detail": d.tolist()}
                    for a, d in coeffs
                ]
            case = {
                "wavelet": spec,
                "options": {
                    "level": level,
                    "start_level": start_level,
                    "trim_approx": trim_approx,
                    "norm": norm,
                },
                "levels": levels,
            }
            if start_level == 0:
                case["iswt"] = pywt.iswt(coeffs, name, norm=norm).tolist()
            swt.append(case)

    mra = []
    for name, spec in WAVELETS:
        if pywt.Wavelet(name).orthogonal:
            parts = pywt.mra(x, name, level=3, transform="swt")
            mra.append(
                {
                    "wavelet": spec,
                    "transform": "swt",
                    "level": 3,
                    "signal": "even",
                    "parts": [p.tolist() for p in parts],
                }
            )
        for mode, ours in MODES[:2]:
            for label, data in [("even", x), ("odd", odd)]:
                parts = pywt.mra(data, name, level=None, transform="dwt", mode=mode)
                mra.append(
                    {
                        "wavelet": spec,
                        "transform": {"dwt": ours},
                        "level": None,
                        "signal": label,
                        "parts": [p.tolist() for p in parts],
                    }
                )

    packets = []
    for name, spec in [WAVELETS[0], WAVELETS[1], WAVELETS[4]]:
        for mode, ours in MODES:
            for label, data in [("even", x), ("odd", odd)]:
                for level in [None, 2]:
                    tree = pywt.WaveletPacket(data, name, mode=mode)
                    depth = tree.maxlevel if level is None else level
                    if (
                        depth < 1
                        or depth > tree.maxlevel
                        or (level is None and depth == 2)
                    ):
                        continue
                    natural = tree.get_level(depth, order="natural")
                    freq = tree.get_level(depth, order="freq")
                    rebuilt = pywt.WaveletPacket(None, name, mode=mode, maxlevel=depth)
                    for node in natural:
                        rebuilt[node.path] = node.data
                    back = tree.reconstruct(update=False)
                    packets.append(
                        {
                            "wavelet": spec,
                            "mode": ours,
                            "signal": label,
                            "level": level,
                            "depth": depth,
                            "natural": [
                                {"path": n.path, "data": n.data.tolist()}
                                for n in natural
                            ],
                            "freq_paths": [n.path for n in freq],
                            "reconstructed": np.asarray(back).tolist(),
                        }
                    )

    out = {
        "pywt_version": pywt.__version__,
        "numpy_version": np.__version__,
        "even": x.tolist(),
        "odd": odd.tolist(),
        "swt": swt,
        "mra": mra,
        "packets": packets,
    }
    path = write_reference(__file__, "swt_packet_reference_pywt.json", out)
    print(path, path.stat().st_size, len(swt), len(mra), len(packets))


if __name__ == "__main__":
    main()
