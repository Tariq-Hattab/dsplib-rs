"""
###########################################################################
Writes signals filtered by IIR designs above order 24.

The output is ``crates/dsplib-filter/tests/data/iir_high_order_reference_scipy.json``.
SciPy builds these designs from closed-form poles and ``sosfilt`` runs them forward from
rest. Each case records the design in the crate's ``IirDesign`` form and SciPy's output
on one signal. The check then does not depend on how the sections are paired.

Each case also holds the exact output. mpmath builds the same design at 60
digits, with SciPy's prototype formulas and transforms, and filters the
signal with it. At order 40 this output shows SciPy's own error.

    python crates/dsplib-filter/scripts/make_reference_iir_high_order.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import pathlib
import sys

import mpmath as mp
import numpy as np
import scipy
from scipy.signal import butter, cheby1, cheby2, ellip, sosfilt

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

RATE = 1000.0
mp.mp.dps = 60
# (the family in the crate's form, SciPy's design function and arguments)
FAMILIES = [
    (
        {"family": "butterworth"},
        lambda n, wn, kind: butter(n, wn, kind, fs=RATE, output="sos"),
    ),
    (
        {"family": "chebyshev_i", "ripple_db": 0.5},
        lambda n, wn, kind: cheby1(n, 0.5, wn, kind, fs=RATE, output="sos"),
    ),
    (
        {"family": "chebyshev_ii", "stop_db": 60.0},
        lambda n, wn, kind: cheby2(n, 60.0, wn, kind, fs=RATE, output="sos"),
    ),
    (
        {"family": "elliptic", "ripple_db": 0.5, "stop_db": 60.0},
        lambda n, wn, kind: ellip(n, 0.5, 60.0, wn, kind, fs=RATE, output="sos"),
    ),
]
# (the band in the crate's form, SciPy's edges and kind)
BANDS = [
    ({"band": "lowpass", "cutoff_hz": 120.0}, 120.0, "lowpass"),
    ({"band": "highpass", "cutoff_hz": 40.0}, 40.0, "highpass"),
    ({"band": "bandpass", "low_hz": 80.0, "high_hz": 200.0}, [80.0, 200.0], "bandpass"),
]
ORDERS = [25, 40]


def analog_prototype(family, order):
    """SciPy's ``buttap``, ``cheb1ap``, ``cheb2ap`` or ``ellipap`` zeros,
    poles and gain, in exact arithmetic."""
    n = order
    m = range(-n + 1, n, 2)
    kind = family["family"]
    if kind == "butterworth":
        return [], [-mp.exp(1j * mp.pi * k / (2 * n)) for k in m], mp.mpf(1)
    if kind == "chebyshev_i":
        eps = mp.sqrt(mp.power(10, mp.mpf(family["ripple_db"]) / 10) - 1)
        mu = mp.asinh(1 / eps) / n
        poles = [-mp.sinh(mu + 1j * mp.pi * k / (2 * n)) for k in m]
        gain = mp.re(mp.fprod([-p for p in poles]))
        if n % 2 == 0:
            gain /= mp.sqrt(1 + eps**2)
        return [], poles, gain
    if kind == "chebyshev_ii":
        de = 1 / mp.sqrt(mp.power(10, mp.mpf(family["stop_db"]) / 10) - 1)
        mu = mp.asinh(1 / de) / n
        zm = [k for k in m if k != 0]
        zeros = [mp.conj(-1j / mp.sin(k * mp.pi / (2 * n))) for k in zm]
        poles = []
        for k in m:
            base = -mp.exp(1j * mp.pi * k / (2 * n))
            poles.append(
                1 / (mp.sinh(mu) * mp.re(base) + 1j * mp.cosh(mu) * mp.im(base))
            )
        gain = mp.re(mp.fprod([-p for p in poles]) / mp.fprod([-z for z in zeros]))
        return zeros, poles, gain
    # Elliptic: the degree equation solved through the nome, then the zeros
    # and poles from Jacobi's functions.
    eps_p = mp.sqrt(mp.power(10, mp.mpf(family["ripple_db"]) / 10) - 1)
    eps_s = mp.sqrt(mp.power(10, mp.mpf(family["stop_db"]) / 10) - 1)
    k1 = eps_p / eps_s
    m1 = k1**2
    big_k1 = mp.ellipk(m1)
    q = mp.exp(-mp.pi * mp.ellipk(1 - m1) / big_k1 / n)
    modulus = (mp.jtheta(2, 0, q) / mp.jtheta(3, 0, q)) ** 2
    m_sq = modulus**2
    big_k = mp.ellipk(m_sq)
    zeros, poles = [], []
    r = mp.ellipf(mp.atan(1 / eps_p), 1 - m1)
    v0 = big_k * r / (n * big_k1)
    sv = mp.ellipfun("sn", v0, m=1 - m_sq)
    cv = mp.ellipfun("cn", v0, m=1 - m_sq)
    dv = mp.ellipfun("dn", v0, m=1 - m_sq)
    for j in range(1 - n % 2, n, 2):
        u = j * big_k / n
        s = mp.ellipfun("sn", u, m=m_sq)
        c = mp.ellipfun("cn", u, m=m_sq)
        d = mp.ellipfun("dn", u, m=m_sq)
        if j != 0:
            zero = 1j / (modulus * s)
            zeros += [zero, mp.conj(zero)]
        numerator = c * d * sv * cv + 1j * s * dv
        pole = -numerator / (1 - (d * sv) ** 2)
        poles += [pole] if j == 0 else [pole, mp.conj(pole)]
    gain = mp.re(mp.fprod([-p for p in poles]) / mp.fprod([-z for z in zeros]))
    if n % 2 == 0:
        gain /= mp.sqrt(1 + eps_p**2)
    return zeros, poles, gain


def exact_output(family, band, order, signal):
    """The design SciPy builds, in exact arithmetic, run forward from rest."""
    zeros, poles, gain = analog_prototype(family, order)
    fs2 = 2 * RATE

    def warp(frequency):
        return fs2 * mp.tan(mp.pi * mp.mpf(frequency) / RATE)

    degree = len(poles) - len(zeros)
    if band["band"] == "lowpass":
        wo = warp(band["cutoff_hz"])
        zeros = [z * wo for z in zeros]
        poles = [p * wo for p in poles]
        gain *= wo**degree
    elif band["band"] == "highpass":
        wo = warp(band["cutoff_hz"])
        gain *= mp.re(mp.fprod([-z for z in zeros]) / mp.fprod([-p for p in poles]))
        zeros = [wo / z for z in zeros] + [mp.mpc(0)] * degree
        poles = [wo / p for p in poles]
    else:
        low, high = warp(band["low_hz"]), warp(band["high_hz"])
        wo, bw = mp.sqrt(low * high), high - low

        def split(roots):
            scaled = [r * bw / 2 for r in roots]
            offsets = [mp.sqrt(s**2 - wo**2) for s in scaled]
            upper = [s + offset for s, offset in zip(scaled, offsets)]
            lower = [s - offset for s, offset in zip(scaled, offsets)]
            return upper + lower

        zeros = split(zeros) + [mp.mpc(0)] * degree
        poles = split(poles)
        gain *= bw**degree
    gain *= mp.re(
        mp.fprod([fs2 - z for z in zeros]) / mp.fprod([fs2 - p for p in poles])
    )
    at_nyquist = [mp.mpc(-1)] * (len(poles) - len(zeros))
    zeros = [(fs2 + z) / (fs2 - z) for z in zeros] + at_nyquist
    poles = [(fs2 + p) / (fs2 - p) for p in poles]
    values = [mp.mpc(float(x)) for x in signal]
    for z in zeros:
        delayed = [0] + values[:-1]
        values = [x - z * before for x, before in zip(values, delayed)]
    for p in poles:
        previous = mp.mpc(0)
        filtered = []
        for x in values:
            previous = x + p * previous
            filtered.append(previous)
        values = filtered
    return [float(mp.re(v) * gain) for v in values]


def main():
    rng = np.random.default_rng(20261108)
    signal = rng.standard_normal(500)
    cases = []
    for family, design in FAMILIES:
        for band, wn, kind in BANDS:
            for order in ORDERS:
                sos = design(order, wn, kind)
                case = {
                    "family": family,
                    "band": band,
                    "order": order,
                    "sections": len(sos),
                    "output": np.asarray(sosfilt(sos, signal)).tolist(),
                }
                case["exact"] = exact_output(family, band, order, signal)
                cases.append(case)
    document = {
        "scipy_version": scipy.__version__,
        "mpmath_version": mp.__version__,
        "rate": RATE,
        "signal": signal.tolist(),
        "cases": cases,
    }
    path = write_reference(__file__, "iir_high_order_reference_scipy.json", document)
    print(path, len(cases))


if __name__ == "__main__":
    main()
