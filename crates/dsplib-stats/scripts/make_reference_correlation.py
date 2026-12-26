"""
###########################################################################
Writes row correlations of float32 rows, computed with NumPy.

The output is ``crates/dsplib-stats/tests/data/correlation_reference_numpy.json``. It
also holds the products of the correlations with matrices, their row
statistics and their largest edges.

There are two cases: unit rows, and rows with frame weights and row norms.
The generator draws seeds until no cut or edge limit lies within 1e-5 of a
correlation it does not choose. Float32 rounding then cannot change a count.

    python crates/dsplib-stats/scripts/make_reference_correlation.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import math
import pathlib
import sys

import numpy as np

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

ROWS = 300
FRAMES = 64
FACTORS = 6
CLAMP = 0.999999
EXACT_ABOVE = 0.7
KEEP = math.ceil(0.95 * ROWS)
GROUPS = 5
STATISTICS_CUT = 0.3
LARGEST = 10
EDGE_LIMIT = 0.4
MARGIN = 1e-5


def series(rng, weighted):
    """Float32 rows with shared factors. Returns values, weights and norms."""
    loadings = rng.normal(0.0, 1.5, (ROWS, FACTORS))
    factors = rng.normal(0.0, 1.0, (FRAMES, FACTORS))
    x = loadings @ factors.T + rng.normal(0.0, 1.0, (ROWS, FRAMES))
    if weighted:
        w = rng.integers(1, 4, FRAMES).astype(np.float32)
        x -= (x * w).sum(axis=1, keepdims=True) / w.sum()
        values = x.astype(np.float32)
        energy = (values.astype(np.float64) ** 2 * w).sum(axis=1)
        return values, w, np.sqrt(energy).astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float32), None, None


def correlations(values, weights, norms):
    x = values.astype(np.float64)
    w = np.ones(FRAMES) if weights is None else weights.astype(np.float64)
    r = (x * w) @ x.T
    if norms is not None:
        s = norms.astype(np.float64)
        r /= np.outer(s, s)
    np.fill_diagonal(r, 1.0)
    return r


def separated(r, groups):
    """True when every cut and limit keeps MARGIN from the values it leaves out."""
    off = ~np.eye(ROWS, dtype=bool)
    for a in range(ROWS):
        row = np.sort(r[a])
        if row[KEEP - 1] - row[KEEP - 2] < MARGIN:
            return False
        edges = np.sort(r[a][off[a]])[::-1]
        if edges[LARGEST - 1] - edges[LARGEST] < MARGIN:
            return False
    for limit in (STATISTICS_CUT, EDGE_LIMIT):
        if np.any(np.abs(r - limit) < MARGIN):
            return False
    return True


def projection(r, rng):
    terms = []
    z = np.arctanh(np.clip(r, -CLAMP, CLAMP))
    sources = {"Correlation": r, "Fisher": z, "FisherSquared": z * z}
    outputs = []
    scales = []
    for transform, columns in (("Correlation", 4), ("Fisher", 3), ("FisherSquared", 3)):
        m = rng.normal(0.0, 1.0, (ROWS, columns)).astype(np.float32)
        terms.append(
            {"transform": transform, "columns": columns, "matrix": m.T.ravel().tolist()}
        )
        t = sources[transform]
        outputs.append(t @ m.astype(np.float64))
        scales.append(np.abs(t) @ np.abs(m.astype(np.float64)))
    return {
        "terms": terms,
        "clamp": CLAMP,
        "exact_above": EXACT_ABOVE,
        "output": np.hstack(outputs).ravel().tolist(),
        "scale": np.hstack(scales).ravel().tolist(),
    }


def statistics(r, groups, exclude, cut):
    out = {"cut": [], "count": [], "sum": [], "group_counts": [], "group_sums": []}
    for a in range(ROWS):
        row = r[a]
        c = np.sort(row)[cut - 1] if isinstance(cut, int) else cut
        keep = row >= c
        keep[exclude[a]] = False
        out["cut"].append(float(c))
        out["count"].append(int(keep.sum()))
        out["sum"].append(float(row[keep].sum()))
        for j in range(GROUPS):
            member = keep & ((groups >> j) & 1).astype(bool)
            out["group_counts"].append(int(member.sum()))
            out["group_sums"].append(float(row[member].sum()))
    return out


def edges(r, rule):
    offsets, columns, values = [0], [], []
    for a in range(ROWS):
        cols = np.array([b for b in range(ROWS) if b != a])
        row = r[a][cols]
        if rule == "largest":
            order = np.lexsort((cols, -row))[:LARGEST]
            chosen = np.sort(cols[order])
        else:
            chosen = cols[row >= EDGE_LIMIT]
        columns.extend(int(b) for b in chosen)
        values.extend(float(r[a][b]) for b in chosen)
        offsets.append(len(columns))
    return {"offsets": offsets, "columns": columns, "values": values}


def case(seed, weighted):
    for attempt in range(1000):
        rng = np.random.default_rng(seed + attempt)
        values, weights, norms = series(rng, weighted)
        r = correlations(values, weights, norms)
        groups = rng.integers(0, 1 << GROUPS, ROWS).astype(np.uint32)
        if not separated(r, groups):
            continue
        exclude = []
        for a in range(ROWS):
            near = rng.choice(ROWS, 9, replace=False).tolist()
            exclude.append(sorted(set(near) | {a}))
        offsets = np.cumsum([0] + [len(e) for e in exclude]).tolist()
        return {
            "seed": seed + attempt,
            "frames": FRAMES,
            "values": values.ravel().tolist(),
            "weights": None if weights is None else weights.tolist(),
            "norms": None if norms is None else norms.tolist(),
            "projection": projection(r, rng),
            "groups": groups.tolist(),
            "group_count": GROUPS,
            "exclude_offsets": offsets,
            "exclude_members": [b for e in exclude for b in e],
            "smallest": KEEP,
            "statistics_smallest": statistics(r, groups, exclude, KEEP),
            "statistics_cut": STATISTICS_CUT,
            "statistics_at_least": statistics(
                r, groups, exclude, float(STATISTICS_CUT)
            ),
            "largest": LARGEST,
            "edges_largest": edges(r, "largest"),
            "edge_limit": EDGE_LIMIT,
            "edges_at_least": edges(r, "at_least"),
        }
    raise RuntimeError("no separated draw")


def main():
    out = {
        "numpy_version": np.__version__,
        "cases": {"unit": case(11, False), "weighted": case(5011, True)},
    }
    path = write_reference(__file__, "correlation_reference_numpy.json", out)
    print(f"wrote {path} seeds {[c['seed'] for c in out['cases'].values()]}")


if __name__ == "__main__":
    main()
