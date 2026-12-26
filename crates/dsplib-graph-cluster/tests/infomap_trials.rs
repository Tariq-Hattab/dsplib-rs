// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compares two-level partitions and trial codelengths with a reference run of Infomap.
//! `crates/dsplib-graph-cluster/scripts/make_reference_infomap.py` records the version in
//! `tests/data/infomap_reference.json`.

#![cfg(feature = "infomap")]

use serde_json::Value;

use dsplib_core::WorkerPool;
use dsplib_graph_cluster::{InfomapOptions, UndirectedGraph, infomap};
use dsplib_utils::MersenneTwister;

type Edges = Vec<(u32, u32, f32)>;

/// A graph rebuilt from its recipe and each planted labeling of its nodes.
struct Built {
    edges: Edges,
    labelings: Vec<(&'static str, Vec<u32>)>,
}

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/infomap_reference.json"
    );
    serde_json::from_slice(&std::fs::read(path).expect("read the Infomap reference")).unwrap()
}

fn integers(list: &Value) -> Vec<usize> {
    list.as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap() as usize)
        .collect()
}

fn labels(list: &Value) -> Vec<u32> {
    integers(list).into_iter().map(|x| x as u32).collect()
}

/// Rebuilds the planted graph using the same random draws as the reference script.
fn planted(recipe: &Value) -> Built {
    let group: Vec<u32> = integers(&recipe["sizes"])
        .iter()
        .enumerate()
        .flat_map(|(group, &size)| std::iter::repeat_n(group as u32, size))
        .collect();
    let above: Option<Vec<u32>> = recipe["supers"].is_array().then(|| {
        let of_group = labels(&recipe["supers"]);
        group.iter().map(|&g| of_group[g as usize]).collect()
    });
    let inside = recipe["p_inside"].as_f64().unwrap();
    let between = recipe["p_between"].as_f64().unwrap();
    let mut random = MersenneTwister::new(recipe["seed"].as_u64().unwrap() as u32);
    let mut edges = Vec::new();
    for i in 0..group.len() {
        for j in i + 1..group.len() {
            let u = random.random_sample();
            let p = if group[i] == group[j] {
                inside
            } else if above.as_ref().is_some_and(|above| above[i] == above[j]) {
                recipe["p_super"].as_f64().unwrap()
            } else {
                between
            };
            if u < p {
                edges.push((i as u32, j as u32, (0.5 + u / p) as f32));
            }
        }
    }
    let mut labelings = vec![("groups", group)];
    labelings.extend(above.map(|above| ("supers", above)));
    Built { edges, labelings }
}

/// Running sums of `x` to the power `-exponent` for `x` from `low` to `high`.
fn power_table(low: usize, high: usize, exponent: usize) -> Vec<f64> {
    let mut total = 0.0;
    (low..=high)
        .map(|x| {
            let mut power = 1.0;
            for _ in 0..exponent {
                power *= x as f64;
            }
            total += 1.0 / power;
            total
        })
        .collect()
}

fn draw_from(table: &[f64], u: f64) -> usize {
    let scaled = u * table[table.len() - 1];
    table
        .partition_point(|&sum| sum <= scaled)
        .min(table.len() - 1)
}

/// Rebuilds the LFR-like graph using the same random draws as the reference script.
fn lfr_like(recipe: &Value) -> Built {
    let get = |key: &str| recipe[key].as_u64().unwrap() as usize;
    let nodes = get("nodes");
    let mut random = MersenneTwister::new(get("seed") as u32);
    let degrees = power_table(get("min_degree"), get("max_degree"), get("degree_exponent"));
    let degree: Vec<usize> = (0..nodes)
        .map(|_| get("min_degree") + draw_from(&degrees, random.random_sample()))
        .collect();
    let size_table = power_table(get("min_size"), get("max_size"), get("size_exponent"));
    let mut sizes = Vec::new();
    let mut remaining = nodes;
    while remaining > 0 {
        let mut size = remaining;
        while remaining > get("max_size") {
            size = get("min_size") + draw_from(&size_table, random.random_sample());
            if remaining - size >= get("min_size") {
                break;
            }
        }
        sizes.push(size);
        remaining -= size;
    }
    let mut inside: Vec<usize> = degree
        .iter()
        .map(|&k| (k * (100 - get("mixing_percent")) + 50) / 100)
        .collect();
    let mut order = random.permutation(nodes);
    order.sort_by_key(|&node| std::cmp::Reverse(inside[node]));
    let mut free = sizes.clone();
    let mut community = vec![0_usize; nodes];
    for node in order {
        let open = |c: &usize| free[*c] > 0;
        let mut fits: Vec<usize> = (0..sizes.len())
            .filter(|c| open(c) && sizes[*c] > inside[node])
            .collect();
        if fits.is_empty() {
            fits = (0..sizes.len()).filter(open).collect();
        }
        let chosen = fits[(random.random_sample() * fits.len() as f64) as usize];
        community[node] = chosen;
        free[chosen] -= 1;
        inside[node] = inside[node].min(sizes[chosen] - 1);
    }
    let outside: Vec<usize> = degree.iter().zip(&inside).map(|(k, d)| k - d).collect();
    let mut inside_sum = vec![0_usize; sizes.len()];
    for (&c, &d) in community.iter().zip(&inside) {
        inside_sum[c] += d;
    }
    let outside_sum: usize = outside.iter().sum();
    let mut edges = Vec::new();
    for i in 0..nodes {
        for j in i + 1..nodes {
            let u = random.random_sample();
            let p = if community[i] == community[j] {
                (inside[i] * inside[j]) as f64 / inside_sum[community[i]] as f64
            } else {
                (outside[i] * outside[j]) as f64 / outside_sum as f64
            };
            if u < p {
                edges.push((i as u32, j as u32, 1.0));
            }
        }
    }
    let community = community.into_iter().map(|c| c as u32).collect();
    Built {
        edges,
        labelings: vec![("groups", community)],
    }
}

/// Rebuilds the thresholded correlation graph with the same draws as the reference script.
fn correlation(recipe: &Value) -> Built {
    let blocks = integers(&recipe["blocks"]);
    let systems = labels(&recipe["systems"]);
    let frames = recipe["frames"].as_u64().unwrap() as usize;
    let gain = |key: &str| recipe[key].as_i64().unwrap();
    let threshold = recipe["threshold"].as_f64().unwrap();
    let mut random = MersenneTwister::new(recipe["seed"].as_u64().unwrap() as u32);
    let level = |random: &mut MersenneTwister| (random.random_sample() * 17.0) as i64 - 8;
    let mut signals = |count: usize| -> Vec<Vec<i64>> {
        (0..count)
            .map(|_| (0..frames).map(|_| level(&mut random)).collect())
            .collect()
    };
    let system_signal = signals(systems.iter().max().map_or(0, |&s| s as usize + 1));
    let block_signal = signals(blocks.len());
    let mut series = Vec::new();
    let mut block_of = Vec::new();
    for (block, &size) in blocks.iter().enumerate() {
        let shared: Vec<i64> = (0..frames)
            .map(|t| {
                gain("block_gain") * block_signal[block][t]
                    + gain("system_gain") * system_signal[systems[block] as usize][t]
            })
            .collect();
        for _ in 0..size {
            let loading = 1 + (random.random_sample() * 3.0) as i64;
            series.extend(
                shared
                    .iter()
                    .map(|&s| loading * s + gain("noise_gain") * level(&mut random)),
            );
            block_of.push(block as u32);
        }
    }
    let nodes = block_of.len();
    let row = |node: usize| &series[node * frames..(node + 1) * frames];
    let sums: Vec<i64> = (0..nodes).map(|node| row(node).iter().sum()).collect();
    let covariance = |i: usize, j: usize| {
        let dot: i64 = row(i).iter().zip(row(j)).map(|(a, b)| a * b).sum();
        frames as i64 * dot - sums[i] * sums[j]
    };
    let deviation: Vec<f64> = (0..nodes)
        .map(|node| (covariance(node, node) as f64).sqrt())
        .collect();
    let mut edges = Vec::new();
    for i in 0..nodes {
        for j in i + 1..nodes {
            let r = covariance(i, j) as f64 / (deviation[i] * deviation[j]);
            if r >= threshold {
                edges.push((i as u32, j as u32, r as f32));
            }
        }
    }
    let above = block_of.iter().map(|&b| systems[b as usize]).collect();
    Built {
        edges,
        labelings: vec![("groups", block_of), ("supers", above)],
    }
}

fn listed(edges: &Value) -> Edges {
    edges
        .as_array()
        .unwrap()
        .iter()
        .map(|edge| {
            (
                edge[0].as_u64().unwrap() as u32,
                edge[1].as_u64().unwrap() as u32,
                edge[2].as_f64().unwrap() as f32,
            )
        })
        .collect()
}

/// Checks a rebuilt graph against the edge count and weight sum of its case.
fn assert_rebuilt(case: &Value, edges: &Edges) {
    let name = case["name"].as_str().unwrap();
    assert_eq!(
        edges.len() as u64,
        case["edge_count"].as_u64().unwrap(),
        "{name} edges"
    );
    let sum: f64 = edges.iter().map(|&(_, _, w)| f64::from(w)).sum();
    let expected = case["weight_sum"].as_f64().unwrap();
    assert!((sum - expected).abs() <= 1e-12 * expected, "{name} weights");
}

/// Normalized mutual information with the arithmetic mean of the entropies.
fn normalized_mutual_information(a: &[u32], b: &[u32]) -> f64 {
    let n = a.len() as f64;
    let mut joint = std::collections::HashMap::new();
    let mut left = std::collections::HashMap::new();
    let mut right = std::collections::HashMap::new();
    for (&x, &y) in a.iter().zip(b) {
        *joint.entry((x, y)).or_insert(0.0) += 1.0;
        *left.entry(x).or_insert(0.0) += 1.0;
        *right.entry(y).or_insert(0.0) += 1.0;
    }
    let entropy = |counts: &std::collections::HashMap<u32, f64>| -> f64 {
        counts.values().map(|&c| -(c / n) * (c / n).ln()).sum()
    };
    let (h_left, h_right) = (entropy(&left), entropy(&right));
    if h_left + h_right == 0.0 {
        return 1.0;
    }
    let information: f64 = joint
        .iter()
        .map(|(&(x, y), &c)| (c / n) * (c * n / (left[&x] * right[&y])).ln())
        .sum();
    2.0 * information / (h_left + h_right)
}

/// Returns the minimum, median and maximum codelengths.
fn spread(lengths: &[f64]) -> [f64; 3] {
    let mut sorted = lengths.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[middle - 1] + sorted[middle])
    } else {
        sorted[middle]
    };
    [sorted[0], median, sorted[sorted.len() - 1]]
}

fn floats(list: &Value) -> Vec<f64> {
    list.as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .collect()
}

/// Whether two labelings split the nodes into the same groups under any numbering.
fn same_groups(a: &[u32], b: &[u32]) -> bool {
    let mut to = std::collections::HashMap::new();
    let mut from = std::collections::HashMap::new();
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| to.entry(x).or_insert(y) == &y && from.entry(y).or_insert(x) == &x)
}

fn assert_reference_partition(case: &Value, found: &dsplib_graph_cluster::InfomapPartition) {
    let name = case["name"].as_str().unwrap();
    // The reference comes from Windows. On Linux this sum differs by up to 1.3e-15.
    let expected = case["codelength"].as_f64().unwrap();
    assert!(
        (found.partition_codelength - expected).abs() <= 1e-14 * expected,
        "{name} returned partition"
    );
    let trials = floats(&case["trial_codelengths"]);
    assert_eq!(
        found.trial_codelengths.len(),
        trials.len(),
        "{name} trial count"
    );
    for (index, (&actual, expected)) in found.trial_codelengths.iter().zip(trials).enumerate() {
        assert_eq!(actual, expected, "{name} trial {} codelength", index + 1);
    }
    // On Linux, rounding swaps the numbers of a few modules.
    assert!(
        same_groups(&found.modules, &labels(&case["modules"])),
        "{name} modules"
    );
}

#[test]
fn seeded_partitions_match_infomap() {
    let reference = reference();
    assert_eq!(reference["infomap_version"], "2.16.1");
    let options = InfomapOptions {
        trials: reference["trials"].as_u64().unwrap() as usize,
        seed: u32::try_from(reference["seed"].as_u64().unwrap()).unwrap(),
        ..InfomapOptions::default()
    };
    let pool = WorkerPool::new(Some(2)).unwrap();
    let _entered = pool.entered();
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let nodes = case["nodes"].as_u64().unwrap() as usize;
        let edges = if case["planted"].is_object() {
            let edges = planted(&case["planted"]).edges;
            assert_rebuilt(case, &edges);
            edges
        } else {
            listed(&case["edges"])
        };
        let graph = UndirectedGraph::from_edges(nodes, &edges).unwrap();
        let found = infomap(&graph, &options).unwrap();
        assert_reference_partition(case, &found);
        let theirs = labels(&case["modules"]);
        let their_codelength = case["codelength"].as_f64().unwrap();
        let their_one_level = case["one_level_codelength"].as_f64().unwrap();
        let nmi = normalized_mutual_information(&found.modules, &theirs);
        let their_modules = theirs.iter().max().map_or(0, |&m| m as usize + 1);
        println!(
            "{name}: {nodes} nodes, {} edges, modules {} against {their_modules}, codelength {:.9} against {:.9} ({:+.2e} bits), NMI {nmi:.6}",
            edges.len(),
            found.module_count,
            found.codelength,
            their_codelength,
            found.codelength - their_codelength,
        );
        assert!(
            (found.one_level_codelength - their_one_level).abs() < 1e-12,
            "{name} one-level codelength"
        );
        assert_eq!(found.trial_codelengths.len(), options.trials);
        assert!(
            found.codelength <= their_codelength + 1e-9,
            "{name} codelength"
        );
        assert!(nmi >= 0.99, "{name} NMI {nmi}");
    }
}

#[test]
fn trial_codelengths_match_infomap_on_planted_graphs() {
    let reference = reference();
    let options = InfomapOptions {
        trials: reference["hard_trials"].as_u64().unwrap() as usize,
        seed: u32::try_from(reference["seed"].as_u64().unwrap()).unwrap(),
        ..InfomapOptions::default()
    };
    let pool = WorkerPool::new(Some(2)).unwrap();
    let _entered = pool.entered();
    println!(
        "case | nodes | edges | one level | planted | dsplib best median worst | reference best median worst | modules dsplib reference | NMI dsplib-reference dsplib-planted reference-planted"
    );
    for case in reference["hard_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let nodes = case["nodes"].as_u64().unwrap() as usize;
        let built = match case["kind"].as_str().unwrap() {
            "planted" => planted(&case["recipe"]),
            "lfr_like" => lfr_like(&case["recipe"]),
            "correlation" => correlation(&case["recipe"]),
            kind => panic!("{name} has the unknown kind {kind}"),
        };
        assert_rebuilt(case, &built.edges);
        let graph = UndirectedGraph::from_edges(nodes, &built.edges).unwrap();
        let found = infomap(&graph, &options).unwrap();
        assert_reference_partition(case, &found);
        let their_modules = labels(&case["modules"]);
        let their_one_level = case["one_level_codelength"].as_f64().unwrap();
        let planted_lengths = case["planted_codelengths"].as_object().unwrap();
        let planted_best = planted_lengths
            .values()
            .map(|length| length.as_f64().unwrap())
            .fold(f64::INFINITY, f64::min);
        let ours = spread(&found.trial_codelengths);
        let theirs = spread(&floats(&case["trial_codelengths"]));
        let groups = &built.labelings[0].1;
        println!(
            "{name} | {nodes} | {} | {their_one_level:.6} | {planted_best:.6} | {:.6} {:.6} {:.6} | {:.6} {:.6} {:.6} | {} {} | {:.4} {:.4} {:.4}",
            built.edges.len(),
            ours[0],
            ours[1],
            ours[2],
            theirs[0],
            theirs[1],
            theirs[2],
            found.module_count,
            their_modules.iter().max().map_or(0, |&m| m as usize + 1),
            normalized_mutual_information(&found.modules, &their_modules),
            normalized_mutual_information(&found.modules, groups),
            normalized_mutual_information(&their_modules, groups),
        );
        assert!(
            (found.one_level_codelength - their_one_level).abs() < 1e-12,
            "{name} one-level codelength"
        );
        assert_eq!(found.codelength, ours[0], "{name} keeps the shortest trial");
        assert!(
            ours[2] <= found.one_level_codelength,
            "{name}: a trial is above the one-level codelength"
        );
        // A planted partition can score better than every trial of the reference.
        // Compare the signed difference to the reference for the same graph.
        assert_eq!(
            found.codelength - planted_best,
            theirs[0] - planted_best,
            "{name} difference from the planted codelength"
        );
        for (which, (ours, theirs)) in ["best", "median", "worst"]
            .iter()
            .zip(ours.iter().zip(&theirs))
        {
            assert!(
                *ours <= theirs * (1.0 + 1e-3),
                "{name} {which} codelength {ours} against {theirs}"
            );
        }
    }
}

#[test]
fn a_seed_gives_the_same_partition() {
    let reference = reference();
    let case = &reference["cases"][0];
    assert_eq!(case["name"], "karate");
    let graph = UndirectedGraph::from_edges(34, &listed(&case["edges"])).unwrap();
    let options = InfomapOptions {
        trials: 4,
        seed: 11,
        ..InfomapOptions::default()
    };
    let first = infomap(&graph, &options).unwrap();
    let again = infomap(&graph, &options).unwrap();
    assert_eq!(first, again);
    let shortest = first
        .trial_codelengths
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    assert_eq!(first.codelength, shortest);
}

#[test]
fn the_worker_count_does_not_change_the_trials() {
    let reference = reference();
    let case = reference["hard_cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "nested-mixed")
        .expect("the nested-mixed case");
    let nodes = case["nodes"].as_u64().unwrap() as usize;
    let graph = UndirectedGraph::from_edges(nodes, &planted(&case["recipe"]).edges).unwrap();
    let options = InfomapOptions {
        trials: 8,
        seed: 3,
        ..InfomapOptions::default()
    };
    let with = |workers: usize| {
        let pool = WorkerPool::new(Some(workers)).unwrap();
        let _entered = pool.entered();
        infomap(&graph, &options).unwrap()
    };
    let one = with(1);
    let mut distinct = one.trial_codelengths.clone();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    assert!(distinct.len() > 1, "the trials must differ for this check");
    for workers in [2, 4] {
        assert_eq!(one, with(workers), "{workers} workers");
    }
}
