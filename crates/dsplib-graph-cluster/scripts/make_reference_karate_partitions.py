"""
###########################################################################
Enumerates partitions of induced subgraphs of Zachary's karate club.

The script needs NetworkX 3.5. The sole argument is a new output file.
NetworkX scores weighted modularity. For the unweighted degree-corrected
block model its attribute mixing counts give the exact likelihood ordering.

License:
    SPDX-FileCopyrightText: 2026 Tariq Hattab
    SPDX-FileContributor: Tariq Hattab
    SPDX-License-Identifier: AGPL-3.0-or-later
###########################################################################
"""

import math
import sys
from fractions import Fraction
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/references"))
from reference_json import write_new


def partitions(n, labels=(0,)):
    """Number groups by first occurrence to visit each partition once."""
    if len(labels) == n:
        yield labels
        return
    for group in range(max(labels) + 2):
        yield from partitions(n, labels + (group,))


def modularity(graph, labels, resolution):
    groups = [set() for _ in range(max(labels) + 1)]
    for i, group in enumerate(labels):
        groups[group].add(i)
    return nx.community.modularity(
        graph, groups, weight="weight", resolution=resolution
    )


def likelihood(graph, labels):
    """Exponentiate twice the profile log likelihood, omitting fixed terms.

    NetworkX counts each undirected edge in both directions. With oriented
    block counts m_rs and row totals K_r the product of (m_rs / (K_r K_s))
    raised to m_rs is rational. Compare it exactly, including ties.
    """
    nx.set_node_attributes(graph, dict(enumerate(labels)), "block")
    counts = nx.attribute_mixing_dict(graph, "block")
    totals = {r: sum(row.values()) for r, row in counts.items()}
    assert sum(totals.values()) == 2 * graph.number_of_edges()
    return math.prod(
        Fraction(m, totals[r] * totals[s]) ** m
        for r, row in counts.items()
        for s, m in row.items()
        if m
    )


def neighbors(labels):
    """Move one node between the two nonempty groups."""
    for i, old in enumerate(labels):
        if labels.count(old) > 1:
            moved = labels[:i] + (1 - old,) + labels[i + 1 :]
            yield tuple(v ^ moved[0] for v in moved)


def case(nodes, resolution):
    subgraph = nx.karate_club_graph().subgraph(nodes)
    graph = nx.relabel_nodes(subgraph, {node: i for i, node in enumerate(nodes)})
    scores = {p: modularity(graph, p, resolution) for p in partitions(len(nodes))}
    optimum = max(scores.values())
    fits = {p: likelihood(graph, p) for p in scores if max(p) == 1}
    best = max(fits.values())
    local = [
        {"labels": p, "log_likelihood": math.log(float(score)) / 2}
        for p, score in fits.items()
        if all(score >= fits[q] for q in neighbors(p))
    ]
    return {
        "nodes": nodes,
        "edges": sorted(
            (min(a, b), max(a, b), w) for a, b, w in graph.edges.data("weight")
        ),
        "resolution": resolution,
        "modularity": optimum,
        "partitions": [p for p, score in scores.items() if score == optimum],
        "sbm_local": local,
        "sbm_optima": [p for p, score in fits.items() if score == best],
    }


if __name__ == "__main__":
    if nx.__version__ != "3.5":
        raise RuntimeError("This reference requires NetworkX 3.5")
    cases = [case([0, 1, 2, 8, 30, 32, 33], 1.0), case([0, 4, 5, 6, 10, 16], 1.25)]
    write_new(sys.argv[1], cases)
