"""
###########################################################################
Writes IIR designs, form conversions and frequency responses of SciPy.

The output is
``crates/dsplib-filter/tests/data/iir_design_and_response_reference_scipy.json``, for
``tests/iir_design_and_response_vs_scipy.rs``. It holds the analog prototypes,
the zero-pole-gain and transfer-function transforms, the bilinear map,
``iirfilter`` in every output form, ``zpk2sos`` with every pairing and the
form conversions. The responses come from ``freqz``, ``sosfreqz``,
``freqz_zpk``, ``freqs``, ``freqs_zpk`` and ``group_delay``. Complex values
are stored as ``[re, im]`` pairs.

    python crates/dsplib-filter/scripts/make_reference_iir_design_and_response.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import numpy as np
import scipy
from scipy import signal

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference


def cplx(values):
    return [[float(np.real(v)), float(np.imag(v))] for v in np.atleast_1d(values)]


def real(values):
    return [float(v) for v in np.atleast_1d(values)]


def zpk_json(z, p, k):
    return {"zeros": cplx(z), "poles": cplx(p), "gain": float(k)}


def prototypes():
    cases = []
    for order in range(1, 9):
        cases.append(
            {"kind": "butter", "order": order, "zpk": zpk_json(*signal.buttap(order))}
        )
        for rp in (0.5, 3.0):
            cases.append(
                {
                    "kind": "cheby1",
                    "order": order,
                    "rp": rp,
                    "zpk": zpk_json(*signal.cheb1ap(order, rp)),
                }
            )
        for rs in (20.0, 60.0):
            cases.append(
                {
                    "kind": "cheby2",
                    "order": order,
                    "rs": rs,
                    "zpk": zpk_json(*signal.cheb2ap(order, rs)),
                }
            )
        for rp, rs in ((0.5, 40.0), (1.0, 80.0)):
            cases.append(
                {
                    "kind": "ellip",
                    "order": order,
                    "rp": rp,
                    "rs": rs,
                    "zpk": zpk_json(*signal.ellipap(order, rp, rs)),
                }
            )
    for order in list(range(1, 13)) + [16, 24, 25, 30, 50, 84]:
        for norm in ("phase", "delay", "mag"):
            cases.append(
                {
                    "kind": "bessel",
                    "order": order,
                    "norm": norm,
                    "zpk": zpk_json(*signal.besselap(order, norm)),
                }
            )
    return cases


def transforms():
    sources = {
        "butter 4": signal.buttap(4),
        "cheby2 5": signal.cheb2ap(5, 40.0),
        "ellip 4": signal.ellipap(4, 1.0, 50.0),
        "bessel 3": signal.besselap(3),
    }
    cases = []
    for name, (z, p, k) in sources.items():
        b, a = signal.zpk2tf(z, p, k)
        cases.append(
            {
                "name": name,
                "zpk": zpk_json(z, p, k),
                "b": real(b),
                "a": real(a),
                "lp2lp_zpk": zpk_json(*signal.lp2lp_zpk(z, p, k, 2.5)),
                "lp2hp_zpk": zpk_json(*signal.lp2hp_zpk(z, p, k, 0.7)),
                "lp2bp_zpk": zpk_json(*signal.lp2bp_zpk(z, p, k, 1.3, 0.4)),
                "lp2bs_zpk": zpk_json(*signal.lp2bs_zpk(z, p, k, 1.3, 0.4)),
                "bilinear_zpk": zpk_json(*signal.bilinear_zpk(z, p, k, 10.0)),
                "lp2lp": [real(x) for x in signal.lp2lp(b, a, 2.5)],
                "lp2hp": [real(x) for x in signal.lp2hp(b, a, 0.7)],
                "lp2bp": [real(x) for x in signal.lp2bp(b, a, 1.3, 0.4)],
                "lp2bs": [real(x) for x in signal.lp2bs(b, a, 1.3, 0.4)],
                "bilinear": [real(x) for x in signal.bilinear(b, a, 10.0)],
            }
        )
    return cases


DESIGNS = [
    # name, function arguments, keyword arguments
    ("butter", (4, 0.2), {"btype": "low"}),
    ("butter", (5, 30.0), {"btype": "high", "fs": 1000.0}),
    ("butter", (3, [0.1, 0.3]), {"btype": "bandpass"}),
    ("butter", (4, [0.2, 0.25]), {"btype": "bandstop"}),
    ("butter", (4, 2.0), {"btype": "low", "analog": True}),
    ("cheby1", (5, 1.0, 0.3), {"btype": "low"}),
    ("cheby1", (4, 0.5, [50.0, 150.0]), {"btype": "bandpass", "fs": 1000.0}),
    ("cheby1", (3, 1.0, [1.0, 3.0]), {"btype": "bandpass", "analog": True}),
    ("cheby2", (6, 40.0, 0.4), {"btype": "high"}),
    ("cheby2", (5, 30.0, [0.3, 0.5]), {"btype": "bandstop"}),
    ("cheby2", (4, 50.0, 3.0), {"btype": "high", "analog": True}),
    ("ellip", (5, 0.5, 60.0, 0.25), {"btype": "low"}),
    ("ellip", (4, 1.0, 50.0, [0.2, 0.4]), {"btype": "bandpass"}),
    ("ellip", (3, 0.5, 40.0, [55.0, 65.0]), {"btype": "bandstop", "fs": 500.0}),
    ("ellip", (4, 1.0, 60.0, 5.0), {"btype": "high", "analog": True}),
    ("bessel", (4, 0.2), {"btype": "low"}),
    ("bessel", (5, 0.1), {"btype": "high", "norm": "mag"}),
    ("bessel", (3, [0.1, 0.4]), {"btype": "bandpass", "norm": "delay"}),
    ("bessel", (4, [0.2, 0.3]), {"btype": "bandstop", "norm": "phase"}),
    ("bessel", (5, 2.0), {"btype": "low", "analog": True, "norm": "mag"}),
]


def designs():
    cases = []
    for family, args, kwargs in DESIGNS:
        function = getattr(signal, family)
        z, p, k = function(*args, output="zpk", **kwargs)
        b, a = function(*args, output="ba", **kwargs)
        sos = function(*args, output="sos", **kwargs)
        cases.append(
            {
                "family": family,
                "args": [x if np.isscalar(x) else list(x) for x in args],
                "kwargs": kwargs,
                "zpk": zpk_json(z, p, k),
                "b": real(b),
                "a": real(a),
                "sos": [real(row) for row in sos],
            }
        )
    return cases


def pairing_sources():
    rng = np.random.default_rng(20261109)
    sources = []
    for family, args, kwargs in DESIGNS:
        z, p, k = getattr(signal, family)(*args, output="zpk", **kwargs)
        sources.append(
            (f"{family} {args} {kwargs}", z, p, k, bool(kwargs.get("analog")))
        )
    # Roots on and off the axis together, unequal counts and odd orders.
    for index in range(12):
        n_poles = int(rng.integers(1, 8))
        n_zeros = int(rng.integers(0, n_poles + 1))

        def roots(count, radius):
            out = []
            while len(out) < count:
                if count - len(out) >= 2 and rng.random() < 0.6:
                    r = radius * rng.uniform(0.2, 0.95)
                    t = rng.uniform(0.05, np.pi - 0.05)
                    out += [r * np.exp(1j * t), r * np.exp(-1j * t)]
                else:
                    out.append(complex(radius * rng.uniform(-0.95, 0.95), 0.0))
            return np.array(out)

        sources.append(
            (
                f"random {index}",
                roots(n_zeros, 1.5),
                roots(n_poles, 1.0),
                float(rng.uniform(0.1, 2.0)),
                False,
            )
        )
    return sources


def pairings():
    cases = []
    for name, z, p, k, analog in pairing_sources():
        entry = {"name": name, "analog": analog, "zpk": zpk_json(z, p, k)}
        if analog:
            entry["minimal"] = [real(r) for r in signal.zpk2sos(z, p, k, analog=True)]
        else:
            for pairing in ("nearest", "keep_odd", "minimal"):
                if pairing == "minimal" and len(z) > len(p):
                    continue
                entry[pairing] = [
                    real(r) for r in signal.zpk2sos(z, p, k, pairing=pairing)
                ]
        cases.append(entry)
    return cases


def conversions():
    cases = []
    # Distinct roots, so a root solve moves them by rounding only.
    polynomials = [
        ([1.0, -0.5], [1.0, -1.2, 0.5]),
        ([0.2, 0.3, -0.1], [1.0, 0.4, 0.3, -0.2]),
        ([0.0, 1.0, 2.0], [2.0, -1.0, 0.5]),
        ([1.0, 0.0, 0.0], [1.0, -0.9]),
        (real(signal.cheby1(4, 1.0, 0.3)[0]), real(signal.cheby1(4, 1.0, 0.3)[1])),
    ]
    for b, a in polynomials:
        z, p, k = signal.tf2zpk(b, a)
        cases.append({"kind": "tf2zpk", "b": b, "a": a, "zpk": zpk_json(z, p, k)})
    for family, args, kwargs in DESIGNS[:6]:
        z, p, k = getattr(signal, family)(*args, output="zpk", **kwargs)
        b, a = signal.zpk2tf(z, p, k)
        sos = getattr(signal, family)(*args, output="sos", **kwargs)
        sz, sp, sk = signal.sos2zpk(sos)
        sb, sa = signal.sos2tf(sos)
        cases.append(
            {
                "kind": "zpk",
                "zpk": zpk_json(z, p, k),
                "zpk2tf": [real(b), real(a)],
                "sos": [real(row) for row in sos],
                "sos2zpk": zpk_json(sz, sp, sk),
                "sos2tf": [real(sb), real(sa)],
            }
        )
    return cases


def responses():
    b, a = signal.ellip(5, 0.5, 60.0, 0.25)
    sos = signal.ellip(5, 0.5, 60.0, 0.25, output="sos")
    z, p, k = signal.ellip(5, 0.5, 60.0, 0.25, output="zpk")
    ab, aa = signal.cheby1(4, 1.0, [1.0, 3.0], btype="bandpass", analog=True)
    az, ap, ak = signal.cheby1(
        4, 1.0, [1.0, 3.0], btype="bandpass", analog=True, output="zpk"
    )
    hz = [0.0, 1.5, 12.0, 30.0, 61.25, 99.0, 125.0]
    fs = 250.0
    rad = [0.0, 0.3, 1.0, 2.2, 7.5]
    out = {
        "b": real(b),
        "a": real(a),
        "sos": [real(r) for r in sos],
        "zpk": zpk_json(z, p, k),
        "analog_b": real(ab),
        "analog_a": real(aa),
        "analog_zpk": zpk_json(az, ap, ak),
        "hz": hz,
        "fs": fs,
        "rad": rad,
        "cases": [],
    }

    def add(name, w, h):
        out["cases"].append({"name": name, "w": real(w), "h": cplx(h)})

    add("freqz count", *signal.freqz(b, a, worN=64))
    add("freqz whole", *signal.freqz(b, a, worN=64, whole=True))
    add("freqz nyquist", *signal.freqz(b, a, worN=65, include_nyquist=True))
    add("freqz hz", *signal.freqz(b, a, worN=hz, fs=fs))
    add("freqz fir", *signal.freqz([0.25, 0.5, 0.25], 1, worN=16))
    add("sosfreqz count", *signal.sosfreqz(sos, worN=64))
    add("sosfreqz whole hz", *signal.sosfreqz(sos, worN=33, whole=True, fs=fs))
    add("sosfreqz hz", *signal.sosfreqz(sos, worN=hz, fs=fs))
    add("freqz_zpk count", *signal.freqz_zpk(z, p, k, worN=64))
    add("freqz_zpk whole", *signal.freqz_zpk(z, p, k, worN=64, whole=True))
    add("freqz_zpk hz", *signal.freqz_zpk(z, p, k, worN=hz, fs=fs))
    add("freqs count", *signal.freqs(ab, aa, worN=50))
    add("freqs rad", *signal.freqs(ab, aa, worN=rad))
    add("freqs_zpk count", *signal.freqs_zpk(az, ap, ak, worN=50))
    add("freqs_zpk rad", *signal.freqs_zpk(az, ap, ak, worN=rad))
    delays = []
    for name, kwargs in (
        ("group_delay count", {"w": 64}),
        ("group_delay whole", {"w": 64, "whole": True}),
        ("group_delay hz", {"w": hz[:-1], "fs": fs}),
    ):
        w, gd = signal.group_delay((b, a), **kwargs)
        delays.append({"name": name, "w": real(w), "delay": real(gd)})
    out["group_delay"] = delays
    return out


def main():
    document = {
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "prototypes": prototypes(),
        "transforms": transforms(),
        "designs": designs(),
        "pairings": pairings(),
        "conversions": conversions(),
        "responses": responses(),
    }
    path = write_reference(
        __file__, "iir_design_and_response_reference_scipy.json", document
    )
    print(path)


if __name__ == "__main__":
    main()
