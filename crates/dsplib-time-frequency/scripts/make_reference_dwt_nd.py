"""
###########################################################################
Writes two-dimensional and n-dimensional wavelet transforms of PyWavelets.

The output is ``crates/dsplib-time-frequency/tests/data/dwt_nd_reference_pywt.json``. It
covers ``dwtn``, ``dwt2``, ``wavedecn``, ``wavedec2``, their inverses, the
coefficient packing helpers, ``swtn``, ``swt2``, ``fswavedecn``,
``WaveletPacket2D``, ``WaveletPacketND``, ``mra2`` and ``mran``. Arrays are
recorded as the crate's ``NdArray`` (shape and row-major values), wavelets as
its ``DwtWavelet`` values and modes as its ``DwtMode`` values.

    python crates/dsplib-time-frequency/scripts/make_reference_dwt_nd.py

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

WAVELETS = {
    "db1": {"daubechies": 1},
    "db2": {"daubechies": 2},
    "db4": {"daubechies": 4},
    "sym5": {"symlet": 5},
    "coif2": {"coiflet": 2},
    "bior1.3": {"biorthogonal": [1, 3]},
    "bior2.4": {"biorthogonal": [2, 4]},
    "rbio3.1": {"reverse_biorthogonal": [3, 1]},
}
MODES = [
    "zero",
    "constant",
    "symmetric",
    "periodic",
    "smooth",
    "periodization",
    "reflect",
    "antisymmetric",
    "antireflect",
]


def arr(a):
    a = np.asarray(a, dtype=float)
    return {"shape": list(a.shape), "values": a.ravel().tolist()}


def bands(d):
    return {k: arr(v) for k, v in d.items()}


def specs(names):
    return [WAVELETS[n] for n in names]


def multilevel(coeffs):
    return {"approximation": arr(coeffs[0]), "details": [bands(d) for d in coeffs[1:]]}


def detail2(d):
    return {"horizontal": arr(d[0]), "vertical": arr(d[1]), "diagonal": arr(d[2])}


def wavedec2_list(coeffs):
    return {
        "approximation": arr(coeffs[0]),
        "details": [detail2(d) for d in coeffs[1:]],
    }


def ranges(slices, shape):
    return [
        span(s.start or 0, n if s.stop is None else s.stop)
        for s, n in zip(slices, shape)
    ]


def span(start, stop):
    return {"start": int(start), "end": int(stop)}


def one(items):
    """A one-item list as PyWavelets' single argument."""
    return items[0] if len(items) == 1 else list(items)


def make_inputs(rng):
    def field(shape):
        grid = np.indices(shape).astype(float)
        smooth = sum(np.sin(0.37 * (k + 1) * g + 0.5 * k) for k, g in enumerate(grid))
        return smooth + 0.02 * grid[0] + 0.4 * rng.standard_normal(shape)

    shapes = {
        "line": (11,),
        "odd2": (7, 9),
        "odd2b": (13, 11),
        "even2": (8, 12),
        "even2b": (16, 12),
        "odd3": (5, 6, 4),
        "even3": (4, 8, 4),
        "cube3": (4, 8, 8),
    }
    return {name: field(shape) for name, shape in shapes.items()}


def dwtn_cases(inputs):
    plan = []
    for mode in MODES:
        for name in ["db4", "bior2.4"]:
            plan.append(("odd2", [name], [mode], None))
    for name in ["db1", "sym5", "coif2"]:
        for mode in ["symmetric", "periodization"]:
            plan.append(("odd2", [name], [mode], None))
    plan += [
        ("even2", ["db2"], ["symmetric"], None),
        ("line", ["db4"], ["smooth"], None),
        (
            "odd3",
            ["db2", "db1", "bior1.3"],
            ["symmetric", "periodization", "reflect"],
            None,
        ),
        (
            "odd3",
            ["sym5", "coif2", "db4"],
            ["antisymmetric", "smooth", "constant"],
            None,
        ),
        ("odd3", ["rbio3.1", "db2", "db1"], ["zero", "periodic", "antireflect"], None),
        ("odd3", ["db2", "bior2.4"], ["reflect"], [0, 2]),
        ("odd3", ["db1", "db4"], ["periodization", "symmetric"], [2, 0]),
        ("odd3", ["db2"], ["symmetric"], [1, 1]),
    ]
    cases = []
    for label, names, modes, axes in plan:
        out = pywt.dwtn(inputs[label], one(names), one(modes), axes)
        back = pywt.idwtn(out, one(names), one(modes), axes)
        cases.append(
            {
                "input": label,
                "wavelets": specs(names),
                "modes": modes,
                "axes": axes,
                "bands": bands(out),
                "inverse_shape": list(back.shape),
            }
        )
    return cases


def idwtn_cases(inputs):
    cases = []
    plan = [
        (
            "odd3",
            ["db2", "db1", "bior1.3"],
            ["symmetric", "periodization", "reflect"],
            None,
            ["aaa", "dda"],
        ),
        ("odd2", ["sym5"], ["symmetric"], None, ["ad"]),
        ("odd3", ["db2", "bior2.4"], ["reflect"], [0, 2], ["da", "dd", "aa"]),
        ("even2", ["db4", "db1"], ["periodization"], [1, 0], ["dd"]),
    ]
    for label, names, modes, axes, keep in plan:
        full = pywt.dwtn(inputs[label], one(names), one(modes), axes)
        kept = {k: v for k, v in full.items() if k in keep}
        out = pywt.idwtn(kept, one(names), one(modes), axes)
        cases.append(
            {
                "wavelets": specs(names),
                "modes": modes,
                "axes": axes,
                "bands": bands(kept),
                "output": arr(out),
            }
        )
    return cases


def dwt2_cases(inputs):
    cases = []
    plan = [
        ("odd2", ["db2"], ["symmetric"], None, [True, True, True, True]),
        (
            "odd3",
            ["bior1.3", "db2"],
            ["reflect", "zero"],
            None,
            [True, False, True, False],
        ),
        ("odd3", ["db2"], ["periodization"], [0, 1], [False, True, True, True]),
        ("odd3", ["db1"], ["smooth"], [2, 0], [True, True, False, False]),
        ("odd2", ["db2"], ["symmetric"], [0, 0], [True, True, True, True]),
    ]
    for label, names, modes, axes, keep in plan:
        kwargs = {} if axes is None else {"axes": tuple(axes)}
        a, (h, v, d) = pywt.dwt2(inputs[label], one(names), one(modes), **kwargs)
        kept = [b if k else None for b, k in zip([a, h, v, d], keep)]
        out = pywt.idwt2((kept[0], tuple(kept[1:])), one(names), one(modes), **kwargs)
        cases.append(
            {
                "input": label,
                "wavelets": specs(names),
                "modes": modes,
                "axes": axes,
                "approximation": arr(a),
                "details": detail2((h, v, d)),
                "keep": keep,
                "inverse": arr(out),
            }
        )
    return cases


def wavedecn_cases(inputs):
    plan = [
        ("odd2b", ["db2"], ["symmetric"], 2, None),
        ("odd2b", ["db1"], ["periodization"], None, None),
        ("odd2b", ["sym5"], ["reflect"], 1, None),
        ("odd2b", ["bior2.4"], ["zero"], 2, None),
        ("odd2b", ["coif2"], ["smooth"], 1, None),
        ("odd2b", ["db2", "db1"], ["periodic", "antisymmetric"], 2, None),
        ("odd2b", ["db4"], ["constant"], 2, None),
        ("odd2b", ["db2"], ["antireflect"], 0, None),
        ("even2b", ["db2"], ["periodization"], None, None),
        ("cube3", ["db1"], ["periodization"], None, None),
        (
            "cube3",
            ["db2", "db1", "bior1.3"],
            ["symmetric", "periodization", "reflect"],
            1,
            None,
        ),
        ("cube3", ["db2"], ["symmetric"], 2, [0, 2]),
        ("odd3", ["db1", "db2"], ["smooth", "zero"], None, [2, 1]),
    ]
    cases, kept = [], []
    for label, names, modes, level, axes in plan:
        coeffs = pywt.wavedecn(inputs[label], one(names), one(modes), level, axes)
        back = pywt.waverecn(coeffs, one(names), one(modes), axes)
        shapes_axes = axes
        case = {
            "input": label,
            "wavelets": specs(names),
            "modes": modes,
            "level": level,
            "axes": axes,
            "coeffs": multilevel(coeffs),
            "reconstructed": arr(back),
            "max_level": int(
                pywt.dwtn_max_level(inputs[label].shape, one(names), shapes_axes)
            ),
        }
        shapes = pywt.wavedecn_shapes(
            inputs[label].shape, one(names), one(modes), level, axes
        )
        case["shapes"] = {
            "approximation": list(shapes[0]),
            "details": [{k: list(v) for k, v in d.items()} for d in shapes[1:]],
        }
        case["size"] = int(pywt.wavedecn_size(shapes))
        cases.append(case)
        kept.append((coeffs, axes))
    return cases, kept


def missing_band_cases(inputs):
    """``waverecn`` with a level that lacks bands, and with an empty level."""
    x = inputs["odd2b"]
    coeffs = pywt.wavedecn(x, "db2", "symmetric", 2)
    cases = []
    for drop in [(1, ["ad", "dd"]), (2, ["ad", "da", "dd"])]:
        trimmed = [coeffs[0]] + [dict(d) for d in coeffs[1:]]
        for key in drop[1]:
            del trimmed[drop[0]][key]
        out = pywt.waverecn(
            [trimmed[0]] + [dict(d) for d in trimmed[1:]], "db2", "symmetric"
        )
        cases.append(
            {
                "wavelets": specs(["db2"]),
                "modes": ["symmetric"],
                "coeffs": multilevel(trimmed),
                "output": arr(out),
            }
        )
    return cases


def wavedec2_cases(inputs):
    plan = [
        ("odd2b", ["db2"], ["symmetric"], 2, None),
        ("cube3", ["db1", "db2"], ["periodization"], None, None),
        ("odd2b", ["bior1.3", "db2"], ["zero", "reflect"], 1, [1, 0]),
    ]
    cases = []
    for label, names, modes, level, axes in plan:
        kwargs = {} if axes is None else {"axes": tuple(axes)}
        coeffs = pywt.wavedec2(inputs[label], one(names), one(modes), level, **kwargs)
        back = pywt.waverec2(coeffs, one(names), one(modes), **kwargs)
        cases.append(
            {
                "input": label,
                "wavelets": specs(names),
                "modes": modes,
                "level": level,
                "axes": axes,
                "coeffs": wavedec2_list(coeffs),
                "reconstructed": arr(back),
            }
        )
    return cases


def packing_cases(kept):
    """``coeffs_to_array`` and ``ravel_coeffs`` of chosen ``wavedecn`` cases."""
    cases = []
    for index, padding in [
        (0, 0.0),
        (1, 1.5),
        (5, 0.0),
        (7, 0.0),
        (8, None),
        (9, None),
        (11, -2.0),
        (12, 0.0),
    ]:
        coeffs, axes = kept[index]
        array, slices = pywt.coeffs_to_array(coeffs, padding=padding, axes=axes)
        case = {
            "case": index,
            "padding": padding,
            "axes": axes,
            "array": arr(array),
            "slices": {
                "approximation": ranges(slices[0], array.shape),
                "details": [
                    {k: ranges(v, array.shape) for k, v in d.items()}
                    for d in slices[1:]
                ],
            },
        }
        flat, flat_slices, flat_shapes = pywt.ravel_coeffs(coeffs, axes=axes)
        case["ravel_slices"] = {
            "approximation": span(0, flat_slices[0].stop),
            "details": [
                {k: span(v.start, v.stop) for k, v in d.items()}
                for d in flat_slices[1:]
            ],
        }
        case["ravel_head"] = flat[:8].tolist()
        case["ravel_sum"] = float(np.sum(np.abs(flat)))
        case["ravel_size"] = int(flat.size)
        cases.append(case)
    return cases


def loose_shape_cases():
    """``wavedecn_shapes`` at PyWavelets' own default level."""
    cases = []
    for shape, names, modes, axes in [
        ((64, 32), ["db1", "db4"], ["symmetric"], None),
        ((33, 20, 9), ["db2"], ["periodization", "symmetric", "reflect"], None),
        ((40, 7, 24), ["sym5", "db1"], ["zero"], [0, 2]),
    ]:
        shapes = pywt.wavedecn_shapes(shape, one(names), one(modes), None, axes)
        cases.append(
            {
                "shape": list(shape),
                "wavelets": specs(names),
                "modes": modes,
                "axes": axes,
                "shapes": {
                    "approximation": list(shapes[0]),
                    "details": [{k: list(v) for k, v in d.items()} for d in shapes[1:]],
                },
                "size": int(pywt.wavedecn_size(shapes)),
            }
        )
    return cases


def swtn_cases(inputs):
    plan = [
        ("even2", ["db1"], None, 2, 0, False, False),
        ("even2", ["db2"], None, 2, 0, True, False),
        ("even2", ["sym5"], None, 1, 0, False, False),
        ("even2", ["bior2.4"], None, 1, 1, False, False),
        ("even2", ["coif2"], None, 2, 0, True, True),
        ("even2", ["db2", "db1"], [1, 0], 2, 0, False, True),
        ("even3", ["db1"], None, 2, 0, True, False),
        ("even3", ["db2", "db1", "sym5"], None, 1, 0, False, True),
        ("even3", ["rbio3.1", "db2"], [0, 2], 1, 1, True, False),
    ]
    cases = []
    for label, names, axes, level, start_level, trim_approx, norm in plan:
        out = pywt.swtn(
            inputs[label],
            one(names),
            level,
            start_level=start_level,
            axes=axes,
            trim_approx=trim_approx,
            norm=norm,
        )
        ndim_transform = inputs[label].ndim if axes is None else len(axes)
        if trim_approx:
            levels = [bands(d) for d in out[1:]]
            levels[0]["a" * ndim_transform] = arr(out[0])
        else:
            levels = [bands(d) for d in out]
        case = {
            "input": label,
            "wavelets": specs(names),
            "axes": axes,
            "options": {
                "level": level,
                "start_level": start_level,
                "trim_approx": trim_approx,
                "norm": norm,
            },
            "levels": levels,
            "iswtn": None,
        }
        if start_level == 0:
            case["iswtn"] = arr(pywt.iswtn(out, one(names), axes=axes, norm=norm))
        cases.append(case)
    return cases


def swt2_cases(inputs):
    plan = [
        ("even2", ["db2"], None, 2, 0, False, False),
        ("even3", ["db1", "db2"], None, 1, 0, True, True),
        ("even2", ["bior1.3"], [1, 0], 2, 0, True, False),
    ]
    cases = []
    for label, names, axes, level, start_level, trim_approx, norm in plan:
        kwargs = {} if axes is None else {"axes": tuple(axes)}
        out = pywt.swt2(
            inputs[label],
            one(names),
            level,
            start_level=start_level,
            trim_approx=trim_approx,
            norm=norm,
            **kwargs,
        )
        if trim_approx:
            levels = [{"approximation": None, "details": detail2(d)} for d in out[1:]]
            levels[0]["approximation"] = arr(out[0])
        else:
            levels = [{"approximation": arr(a), "details": detail2(d)} for a, d in out]
        back = pywt.iswt2(out, one(names), norm=norm, **kwargs)
        cases.append(
            {
                "input": label,
                "wavelets": specs(names),
                "axes": axes,
                "options": {
                    "level": level,
                    "start_level": start_level,
                    "trim_approx": trim_approx,
                    "norm": norm,
                },
                "levels": levels,
                "iswt2": arr(back),
            }
        )
    return cases


def fswavedecn_cases(inputs):
    plan = [
        ("odd2b", ["db2"], ["symmetric"], [None], None, [(0, 0), (2, 1)]),
        ("odd2b", ["db1"], ["periodization"], [2, 1], None, [(2, 1), (0, 1)]),
        ("odd2b", ["sym5", "bior2.4"], ["reflect", "zero"], [1, None], None, [(1, 0)]),
        ("odd3", ["db1"], ["symmetric"], [None], None, [(1, 1, 1)]),
        (
            "odd3",
            ["db2", "db1"],
            ["smooth", "antisymmetric"],
            [1, 2],
            [2, 0],
            [(1, 2), (0, 0)],
        ),
    ]
    cases = []
    for label, names, modes, levels, axes, picks in plan:
        result = pywt.fswavedecn(
            inputs[label], one(names), one(modes), one(levels), axes
        )
        back = pywt.fswaverecn(result)
        cases.append(
            {
                "input": label,
                "wavelets": specs(names),
                "modes": modes,
                "levels": levels,
                "axes": axes,
                "coeffs": arr(result.coeffs),
                "coeff_slices": [
                    [span(s.start, s.stop) for s in axis]
                    for axis in result.coeff_slices
                ],
                "result_levels": list(result.levels),
                "detail_keys": [list(k) for k in result.detail_keys()],
                "picks": [{"levels": list(p), "band": arr(result[p])} for p in picks],
                "approx": arr(result.approx),
                "reconstructed": arr(back),
            }
        )
    return cases


def packet2d_cases(inputs):
    plan = [
        ("odd2b", "db1", ["symmetric"], None, None),
        ("odd2b", "db2", ["smooth"], None, None),
        ("odd2b", "db2", ["periodization"], 1, None),
        ("odd2b", "bior1.3", ["reflect"], None, None),
        ("even2b", "db2", ["symmetric", "periodization"], 2, None),
        ("odd3", "db1", ["zero"], 2, [2, 0]),
    ]
    cases = []
    for label, name, modes, level, axes in plan:
        kwargs = {} if axes is None else {"axes": tuple(axes)}
        tree = pywt.WaveletPacket2D(inputs[label], name, mode=one(modes), **kwargs)
        depth = tree.maxlevel if level is None else level
        natural = tree.get_level(depth, order="natural")
        freq = tree.get_level(depth, order="freq")
        back = tree.reconstruct(update=False)
        cases.append(
            {
                "input": label,
                "wavelet": WAVELETS[name],
                "modes": modes,
                "axes": axes,
                "level": level,
                "depth": depth,
                "natural": [{"path": n.path, "data": arr(n.data)} for n in natural],
                "freq_paths": [n.path for row in freq for n in row],
                "reconstructed": arr(back),
            }
        )
    return cases


def packetnd_cases(inputs):
    plan = [
        ("cube3", "db1", ["periodization"], None, None),
        ("odd3", "db1", ["symmetric"], 1, None),
        ("odd2b", "db2", ["symmetric"], 1, None),
        ("odd2b", "db1", ["smooth"], 2, [1]),
        ("even2b", "db2", ["reflect", "periodization"], 2, [1, 0]),
    ]
    cases = []
    for label, name, modes, level, axes in plan:
        tree = pywt.WaveletPacketND(inputs[label], name, mode=one(modes), axes=axes)
        depth = tree.maxlevel if level is None else level
        nodes = tree.get_level(depth)
        try:
            back = arr(tree.reconstruct(update=False))
        except IndexError:
            # PyWavelets indexes with a list of slices when the result needs a cut.
            back = None
        cases.append(
            {
                "input": label,
                "wavelet": WAVELETS[name],
                "modes": modes,
                "axes": axes,
                "level": level,
                "depth": depth,
                "nodes": [{"path": n.path, "data": arr(n.data)} for n in nodes],
                "reconstructed": back,
            }
        )
    return cases


def mra_cases(inputs):
    two = [
        ("even2", ["db1"], None, None, "swt", None),
        ("even2", ["db2"], 1, [1, 0], "swt", None),
        ("odd2", ["db2"], None, None, "dwt", ["symmetric"]),
        ("odd2b", ["db1", "db2"], 2, None, "dwt", ["periodization", "reflect"]),
    ]
    mra2 = []
    for label, names, level, axes, transform, modes in two:
        kwargs = {} if axes is None else {"axes": tuple(axes)}
        if transform == "swt":
            parts = pywt.mra2(
                inputs[label], one(names), level, transform="swt2", **kwargs
            )
        else:
            parts = pywt.mra2(
                inputs[label],
                one(names),
                level,
                transform="dwt2",
                mode=one(modes),
                **kwargs,
            )
        mra2.append(
            {
                "input": label,
                "wavelets": specs(names),
                "level": level,
                "axes": axes,
                "transform": "swt" if transform == "swt" else {"dwt": modes},
                "parts": wavedec2_list(parts),
            }
        )
    many = [
        ("even3", ["db1"], 1, None, "swt", None),
        ("even3", ["db2", "db1"], None, [0, 2], "swt", None),
        (
            "odd3",
            ["db2", "db1", "bior1.3"],
            1,
            None,
            "dwt",
            ["symmetric", "periodization", "reflect"],
        ),
        ("odd2b", ["db1"], None, [1], "dwt", ["smooth"]),
    ]
    mran = []
    for label, names, level, axes, transform, modes in many:
        if transform == "swt":
            parts = pywt.mran(inputs[label], one(names), level, axes, transform="swtn")
        else:
            parts = pywt.mran(
                inputs[label],
                one(names),
                level,
                axes,
                transform="dwtn",
                mode=one(modes),
            )
        mran.append(
            {
                "input": label,
                "wavelets": specs(names),
                "level": level,
                "axes": axes,
                "transform": "swt" if transform == "swt" else {"dwt": modes},
                "parts": multilevel(parts),
            }
        )
    return mra2, mran


def main():
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(20261112)
    inputs = make_inputs(rng)
    wavedecn, kept = wavedecn_cases(inputs)
    mra2, mran = mra_cases(inputs)
    out = {
        "pywt_version": pywt.__version__,
        "numpy_version": np.__version__,
        "inputs": {name: arr(x) for name, x in inputs.items()},
        "dwtn": dwtn_cases(inputs),
        "idwtn": idwtn_cases(inputs),
        "dwt2": dwt2_cases(inputs),
        "wavedecn": wavedecn,
        "missing_bands": missing_band_cases(inputs),
        "wavedec2": wavedec2_cases(inputs),
        "packing": packing_cases(kept),
        "loose_shapes": loose_shape_cases(),
        "swtn": swtn_cases(inputs),
        "swt2": swt2_cases(inputs),
        "fswavedecn": fswavedecn_cases(inputs),
        "packets2d": packet2d_cases(inputs),
        "packetsnd": packetnd_cases(inputs),
        "mra2": mra2,
        "mran": mran,
    }
    path = write_reference(__file__, "dwt_nd_reference_pywt.json", out)
    print(
        path,
        path.stat().st_size,
        {k: len(v) for k, v in out.items() if isinstance(v, list)},
    )


if __name__ == "__main__":
    main()
