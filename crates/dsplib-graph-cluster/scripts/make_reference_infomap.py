"""
###########################################################################
Writes two-level partitions that Infomap finds.

The output is ``crates/dsplib-graph-cluster/tests/data/infomap_reference.json``. The
graphs are Zachary's karate club, an LFR benchmark graph, planted-partition graphs, and
harder graphs on which the trials disagree. Every graph comes from a seed in this file.

``cases`` holds the standard graphs. Each case has the graph or its recipe,
the shortest codelength, the codelength of each trial and the module of each
node in the best partition.

``hard_cases`` holds the graphs on which the trials differ. Each case has the
recipe, and the edge count and weight sum that check a rebuild. It has the
codelength of each of ``hard_trials`` trials, the modules of the shortest one
and Infomap's codelength of each planted labeling.

Notes:
    - The reference uses Infomap 2.16.1 on Windows. Its C++ library maps
      MT19937 draws to node indices with Lemire's method. A build with
      libc++ can visit nodes in a different order for the same seed.
    - Every recipe draws only ``RandomState(seed).random_sample`` and
      ``permutation`` and uses only exact arithmetic. The crate's
      ``MersenneTwister`` then rebuilds the same graph.
    - A planted graph draws one uniform ``u`` for each later node of each row.
      It keeps the edge when ``u < p``, where ``p`` is the probability of the
      pair. The weight is ``float32(0.5 + u / p)``.
    - An ``lfr_like`` graph follows the LFR recipe of Lancichinetti et al.
      2008 (Phys. Rev. E 78:046110) with independent edges. The degrees and
      the community sizes follow power laws. Each node has the share
      ``mixing_percent`` of its degree outside its community. NetworkX's LFR
      generator draws from Python's ``random``, which the crate cannot replay.
    - A ``correlation`` graph thresholds the correlation matrix of integer
      time series. Each series is a block signal plus a system signal plus
      noise.

    python crates/dsplib-graph-cluster/scripts/make_reference_infomap.py

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import bisect
import pathlib
import sys

import infomap
import networkx as nx
import numpy as np

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[3] / "scripts/references")
)
from reference_json import write_reference

TRIALS = 10
HARD_TRIALS = 100
SEED = 1
PLANTED = [
    # name | group sizes | p inside | p between | seed
    ("planted-1000", [40, 60, 80, 100, 120, 140, 160, 140, 90, 70], 0.15, 0.004, 1),
    ("planted-2000-mixed", [100] * 20, 0.12, 0.006, 2),
    ("planted-10000", [250] * 40, 0.06, 0.0006, 3),
]
# Planted graphs of 100 groups of 20 nodes with mean degree 20. Each value is
# the share of a node's edges inside its group. Below about 0.27 the planted
# groups no longer shorten the codelength.
SWEEP_GROUPS, SWEEP_SIZE, SWEEP_DEGREE = 100, 20, 20.0
SWEEP_INSIDE = [0.40, 0.35, 0.30, 0.25, 0.15, 0.08]
NESTED = [
    # name | group sizes | groups per super group | p inside | p super | p between
    ("nested-groups", [40] * 24, 4, 0.30, 0.03, 0.006),
    ("nested-mixed", [30] * 32, 4, 0.35, 0.05, 0.010),
]
LFR_LIKE = [
    {
        "nodes": 5000,
        "min_degree": 10,
        "max_degree": 50,
        "degree_exponent": 2,
        "min_size": 10,
        "max_size": 50,
        "size_exponent": 1,
        "mixing_percent": percent,
        "seed": seed,
    }
    for percent, seed in ((60, 31), (70, 32))
]
CORRELATION = {
    "blocks": [
        30,
        45,
        60,
        90,
        40,
        55,
        70,
        35,
        80,
        50,
        65,
        100,
        45,
        60,
        75,
        40,
        55,
        85,
        50,
        70,
    ],
    "systems": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4],
    "frames": 80,
    "block_gain": 1,
    "system_gain": 1,
    "noise_gain": 5,
    "threshold": 0.25,
    "seed": 41,
}


def planted_edges(sizes, p_in, p_out, seed, supers=None, p_super=None):
    group = np.repeat(np.arange(len(sizes)), sizes)
    above = group if supers is None else np.asarray(supers)[group]
    n = len(group)
    rs = np.random.RandomState(seed)
    edges = []
    for i in range(n - 1):
        u = rs.random_sample(n - i - 1)
        p = np.where(group[i + 1 :] == group[i], p_in, p_out)
        if supers is not None:
            apart = group[i + 1 :] != group[i]
            related = above[i + 1 :] == above[i]
            p = np.where(apart & related, p_super, p)
        keep = np.nonzero(u < p)[0]
        weights = (0.5 + u[keep] / p[keep]).astype(np.float32)
        edges.extend((i, i + 1 + int(j), float(w)) for j, w in zip(keep, weights))
    return n, edges, group


def power_table(low, high, exponent):
    """Running sums of ``x ** -exponent`` for ``x`` from ``low`` to ``high``."""
    table, total = [], 0.0
    for x in range(low, high + 1):
        power = 1.0
        for _ in range(exponent):
            power *= x
        total += 1.0 / power
        table.append(total)
    return table


def draw_from(table, u):
    return min(bisect.bisect_right(table, u * table[-1]), len(table) - 1)


def lfr_like_edges(recipe):
    n = recipe["nodes"]
    rs = np.random.RandomState(recipe["seed"])
    degrees = power_table(
        recipe["min_degree"], recipe["max_degree"], recipe["degree_exponent"]
    )
    degree = [
        recipe["min_degree"] + draw_from(degrees, rs.random_sample()) for _ in range(n)
    ]
    size_table = power_table(
        recipe["min_size"], recipe["max_size"], recipe["size_exponent"]
    )
    sizes, remaining = [], n
    while remaining > 0:
        size = remaining
        while remaining > recipe["max_size"]:
            size = recipe["min_size"] + draw_from(size_table, rs.random_sample())
            if remaining - size >= recipe["min_size"]:
                break
        sizes.append(size)
        remaining -= size
    inside = [(k * (100 - recipe["mixing_percent"]) + 50) // 100 for k in degree]
    order = sorted(rs.permutation(n).tolist(), key=lambda node: -inside[node])
    free = list(sizes)
    community = [0] * n
    for node in order:
        fits = [c for c in range(len(sizes)) if free[c] > 0 and sizes[c] > inside[node]]
        if not fits:
            fits = [c for c in range(len(sizes)) if free[c] > 0]
        c = fits[int(rs.random_sample() * len(fits))]
        community[node] = c
        free[c] -= 1
        inside[node] = min(inside[node], sizes[c] - 1)
    community = np.array(community)
    inside = np.array(inside, dtype=np.int64)
    outside = np.array(degree, dtype=np.int64) - inside
    inside_sum = np.bincount(community, weights=inside).astype(np.int64)
    outside_sum = int(outside.sum())
    edges = []
    for i in range(n - 1):
        u = rs.random_sample(n - i - 1)
        p = np.where(
            community[i + 1 :] == community[i],
            inside[i] * inside[i + 1 :] / inside_sum[community[i]],
            outside[i] * outside[i + 1 :] / outside_sum,
        )
        edges.extend((i, i + 1 + int(j), 1.0) for j in np.nonzero(u < p)[0])
    between = sum(1 for i, j, _ in edges if community[i] != community[j])
    return n, edges, community, between / len(edges)


def correlation_edges(recipe):
    rs = np.random.RandomState(recipe["seed"])
    frames = recipe["frames"]

    def levels(u):
        return np.floor(u * 17).astype(np.int64) - 8

    system_signal = [
        levels(rs.random_sample(frames)) for _ in range(max(recipe["systems"]) + 1)
    ]
    block_signal = [levels(rs.random_sample(frames)) for _ in recipe["blocks"]]
    rows = []
    for block, size in enumerate(recipe["blocks"]):
        shared = (
            recipe["block_gain"] * block_signal[block]
            + recipe["system_gain"] * system_signal[recipe["systems"][block]]
        )
        for _ in range(size):
            u = rs.random_sample(1 + frames)
            gain = 1 + int(u[0] * 3)
            noise = recipe["noise_gain"] * levels(u[1:])
            rows.append(gain * shared + noise)
    x = np.array(rows, dtype=np.int64)
    sums = x.sum(axis=1)
    covariance = frames * (x @ x.T) - np.outer(sums, sums)
    deviation = np.sqrt(np.diag(covariance).astype(np.float64))
    scale = deviation[:, None] * deviation[None, :]
    correlation = covariance.astype(np.float64) / scale
    low, high = np.nonzero(np.triu(correlation >= recipe["threshold"], k=1))
    weights = correlation[low, high].astype(np.float32)
    edges = [(int(i), int(j), float(w)) for i, j, w in zip(low, high, weights)]
    block = np.repeat(np.arange(len(recipe["blocks"])), recipe["blocks"])
    return len(x), edges, block


def loaded(n, edges, **options):
    im = infomap.Infomap(two_level=True, silent=True, **options)
    for node in range(n):
        im.add_node(node)
    for i, j, w in edges:
        im.add_link(i, j, w)
    return im


def run_infomap(n, edges, trials):
    im = loaded(n, edges, num_trials=trials, seed=SEED)
    result = im.run()
    modules = im.get_modules()
    return {
        "codelength": result.codelength,
        "one_level_codelength": result.one_level_codelength,
        "trial_codelengths": list(result.codelengths),
        "modules": [modules[node] - 1 for node in range(n)],
    }


def map_equation(n, edges, labels):
    """The two-level codelength of ``labels`` in bits.

    The formula is equation 5 of Rosvall et al. 2009.
    """
    strength = np.zeros(n)
    exit_weight = np.zeros(int(np.max(labels)) + 1)
    for i, j, w in edges:
        strength[i] += w
        strength[j] += w
        if labels[i] != labels[j]:
            exit_weight[labels[i]] += w
            exit_weight[labels[j]] += w

    def plogp(p):
        p = np.asarray(p, dtype=np.float64)
        return np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)

    total = strength.sum()
    flow = np.bincount(labels, weights=strength, minlength=len(exit_weight)) / total
    out = exit_weight / total
    return float(
        plogp(out.sum())
        - 2 * plogp(out).sum()
        + plogp(out + flow).sum()
        - plogp(strength / total).sum()
    )


def labeled(n, edges, labels):
    """Returns Infomap's codelength of ``labels`` and checks it against the formula."""
    im = loaded(n, edges)
    partition = {node: int(labels[node]) for node in range(n)}
    result = im.run(args="--no-infomap", initial_partition=partition)
    by_hand = map_equation(n, edges, labels)
    assert abs(result.codelength - by_hand) < 1e-11, (result.codelength, by_hand)
    return result.codelength


def hard_case(name, kind, recipe, n, edges, labelings, **extra):
    case = {
        "name": name,
        "kind": kind,
        "recipe": recipe,
        "nodes": n,
        "edge_count": len(edges),
        "weight_sum": float(
            np.sum(np.array([w for _, _, w in edges], dtype=np.float64))
        ),
        "planted_codelengths": {
            key: labeled(n, edges, labels) for key, labels in labelings.items()
        },
        **extra,
    }
    case.update(run_infomap(n, edges, HARD_TRIALS))
    lengths = np.array(case["trial_codelengths"])
    print(
        f"{name}: {n} nodes, {len(edges)} edges, "
        f"one level {case['one_level_codelength']:.6f}, "
        f"planted {case['planted_codelengths']}, trials best {lengths.min():.6f} "
        f"median {np.median(lengths):.6f} worst {lengths.max():.6f}, "
        f"{max(case['modules']) + 1} modules",
        flush=True,
    )
    return case


def main():
    cases = []
    karate = nx.karate_club_graph()
    edges = [
        (int(i), int(j), float(np.float32(d["weight"])))
        for i, j, d in karate.edges(data=True)
    ]
    cases.append({"name": "karate", "nodes": karate.number_of_nodes(), "edges": edges})
    lfr = nx.LFR_benchmark_graph(
        1000,
        3.0,
        1.5,
        0.3,
        average_degree=15,
        max_degree=50,
        min_community=20,
        max_community=100,
        seed=10,
    )
    edges = sorted((min(i, j), max(i, j), 1.0) for i, j in lfr.edges())
    cases.append({"name": "lfr-1000", "nodes": lfr.number_of_nodes(), "edges": edges})
    for case in cases:
        case.update(run_infomap(case["nodes"], case["edges"], TRIALS))
    for name, sizes, p_in, p_out, seed in PLANTED:
        n, edges, _ = planted_edges(sizes, p_in, p_out, seed)
        case = {
            "name": name,
            "nodes": n,
            "planted": {
                "sizes": sizes,
                "p_inside": p_in,
                "p_between": p_out,
                "seed": seed,
            },
            "edge_count": len(edges),
            "weight_sum": float(
                np.sum(np.array([w for _, _, w in edges], dtype=np.float64))
            ),
        }
        case.update(run_infomap(n, edges, TRIALS))
        cases.append(case)
    for case in cases:
        print(
            case["name"],
            case["nodes"],
            case["codelength"],
            max(case["modules"]) + 1,
            flush=True,
        )

    hard = []
    sizes = [SWEEP_SIZE] * SWEEP_GROUPS
    for index, inside in enumerate(SWEEP_INSIDE):
        others = SWEEP_SIZE * (SWEEP_GROUPS - 1)
        recipe = {
            "sizes": sizes,
            "p_inside": inside * SWEEP_DEGREE / (SWEEP_SIZE - 1),
            "p_between": (1 - inside) * SWEEP_DEGREE / others,
            "seed": 11 + index,
        }
        n, edges, group = planted_edges(
            sizes, recipe["p_inside"], recipe["p_between"], recipe["seed"]
        )
        hard.append(
            hard_case(
                f"sweep-inside-{inside:.2f}",
                "planted",
                recipe,
                n,
                edges,
                {"groups": group},
            )
        )
    for name, sizes, per_super, p_in, p_super, p_out in NESTED:
        recipe = {
            "sizes": sizes,
            "supers": [group // per_super for group in range(len(sizes))],
            "p_inside": p_in,
            "p_super": p_super,
            "p_between": p_out,
            "seed": 21,
        }
        n, edges, group = planted_edges(
            sizes, p_in, p_out, 21, recipe["supers"], p_super
        )
        labelings = {"groups": group, "supers": np.asarray(recipe["supers"])[group]}
        hard.append(hard_case(name, "planted", recipe, n, edges, labelings))
    for recipe in LFR_LIKE:
        n, edges, community, mixing = lfr_like_edges(recipe)
        name = f"lfr-like-5000-mixing-{recipe['mixing_percent']}"
        hard.append(
            hard_case(
                name,
                "lfr_like",
                recipe,
                n,
                edges,
                {"groups": community},
                realized_mixing=mixing,
            )
        )
    n, edges, block = correlation_edges(CORRELATION)
    labelings = {"groups": block, "supers": np.asarray(CORRELATION["systems"])[block]}
    hard.append(
        hard_case("correlation", "correlation", CORRELATION, n, edges, labelings)
    )

    out = {
        "infomap_version": infomap.__version__,
        "networkx_version": nx.__version__,
        "numpy_version": np.__version__,
        "trials": TRIALS,
        "hard_trials": HARD_TRIALS,
        "seed": SEED,
        "cases": cases,
        "hard_cases": hard,
    }
    path = write_reference(__file__, "infomap_reference.json", out)
    print(f"wrote {len(cases)} cases and {len(hard)} hard cases to {path}")


if __name__ == "__main__":
    main()
