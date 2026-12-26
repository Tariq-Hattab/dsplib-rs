"""
###########################################################################
The files of the test dataset: settings in JSON and long arrays in binary.

``reference.json`` goes with ``reference.f64``, which holds little-endian 64-bit
floating-point numbers without a header. In the JSON file, an array of more than
64 numbers is an object with two values. ``offset`` is the position of its first
number, and ``shape`` is its shape with the last axis contiguous. Equal arrays are
stored once.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

from pathlib import Path

import numpy as np
from reference_json import write_new

LIMIT = 64


def write_new_with_arrays(path, document):
    """Writes a document to a new JSON file and its long arrays to a new ``.f64`` file.

    Arrays can be NumPy arrays or lists of numbers. An existing file raises
    ``FileExistsError``. NaN and infinity raise ``ValueError``.
    """
    path = Path(path).with_suffix(".json")
    data = bytearray()
    offsets = {}
    placed = _place(document, data, offsets)
    binary = path.with_suffix(".f64")
    header = {"file": binary.name, "dtype": "<f8", "count": len(data) // 8}
    with binary.open("xb") as output:
        output.write(data)
    write_new(path, {"arrays": header} | placed)


def _place(value, data, offsets):
    """Moves the long arrays of a value to ``data`` and returns the rest."""
    if isinstance(value, dict):
        return {name: _place(item, data, offsets) for name, item in value.items()}
    if isinstance(value, list) and not _is_long(value):
        return [_place(item, data, offsets) for item in value]
    if not isinstance(value, (list, np.ndarray)):
        return value
    array = np.asarray(value, dtype="<f8")
    if array.size <= LIMIT:
        return array.tolist()
    if not np.isfinite(array).all():
        raise ValueError("a reference array has values that are not finite")
    raw = array.tobytes()
    if raw not in offsets:
        offsets[raw] = len(data) // 8
        data += raw
    return {"offset": offsets[raw], "shape": list(array.shape)}


def _is_long(values):
    return len(values) > LIMIT and all(type(item) in (int, float) for item in values)
