"""Compare the old cube-vig panel to the distribution of played unlimited positions."""
from collections import Counter, defaultdict
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from benchmark import DEFAULT_RUN, dump, sha


def records(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            yield json.loads(line)


def checker_key(row):
    return (tuple(row["parent_board"]), tuple(row["board"]), row["owner"], row["cube_value"],
            row["jacoby"], row["beaver"])


def audit(archive, population):
    roots = defaultdict(dict)
    rows_per_split = Counter()
    standard_labels = defaultdict(set)
    with np.load(archive / "network_routes.npz") as routes:
        ids, networks = routes["row_ids"], routes["network"]
    checker_parents = set()
    routed_children = defaultdict(Counter)
    for row, network, row_id in zip(records(archive / "dataset.jsonl"), networks, ids, strict=True):
        if row["id"] != row_id:
            raise ValueError("Unaligned historical route")
        routed_children[row["split"], row["root_id"]][str(network)] += 1
        split = row["split"]
        source = row["source"]
        roots[split][row["root_id"]] = source
        rows_per_split[split] += 1
        if row["kind"] == "checker":
            checker_parents.add(row["root_id"])
        if source == "standard" and row["kind"] == "checker":
            standard_labels[checker_key(row)].add(split)

    old_mix = {}
    for split, source_by_root in roots.items():
        counts = Counter(source_by_root.values())
        total = len(source_by_root)
        groups = {"standard": counts["standard"], "pasko": counts["pasko"],
                  "match5": counts["match5"], "specialist": sum(n for k,n in counts.items()
                                                               if k.startswith("special/"))}
        old_mix[split] = {"rows": rows_per_split[split], "parents": total,
                          "weight_by_source": {k:n/total for k,n in groups.items()},
                          "all_source_parent_counts": dict(sorted(counts.items()))}

    for split in old_mix:
        route_weights = Counter()
        checker_routes = Counter()
        for (partition, root_id), children in routed_children.items():
            if partition == split:
                size = sum(children.values())
                for network, n in children.items():
                    route_weights[network] += n / size
                    if root_id in checker_parents:
                        checker_routes[network] += n / size
        old_mix[split]["checker_specialist_network_share"] = (
            sum(v for k,v in checker_routes.items() if k.startswith("bg_")) / sum(checker_routes.values()))
        old_mix[split]["weighted_network_shares"] = {
            net: weight / len(roots[split]) for net, weight in sorted(route_weights.items())
        }

    raw_path = Path(__file__).resolve().parents[2] / "data/money_benchmark/benchmark.json.gz"
    with gzip.open(raw_path, "rt", encoding="utf-8-sig") as stream:
        ordinary_archive = json.load(stream)
    raw_states = set()
    for decision in ordinary_archive["decisions"]:
        if decision["kind"] == "checker" and decision["tier"] == "rollout":
            for move in decision["moves"]:
                if move["eval_level"] == "Rollout":
                    raw_states.add((tuple(decision["board"]), tuple(move["board"]),
                                    decision["cube_owner"], decision["cube_value"], True, True))
    result = {"archived_panel": old_mix, "played_checker_coverage": {}}
    # This is an exact-match coverage audit, not a complete-case performance score.
    for name in ("frame", "draw"):
        stats = defaultdict(Counter)
        observed_routes = defaultdict(Counter)
        for row in records(population / (name + ".jsonl")):
            key = checker_key(row)
            sources = standard_labels.get(key, set())
            for group in ("all", row["split"]):
                observed_routes[group][row["network"]] += 1
                stats[group]["occurrences"] += 1
                stats[group]["raw_standard_label"] += key in raw_states
                stats[group]["archived_standard_label"] += bool(sources)
                stats[group]["same_partition_label"] += row["split"] in sources
                stats[group]["no_archived_standard_label"] += not bool(sources)
        result["played_checker_coverage"][name] = {
            k:{**v, "observed_network_counts":dict(sorted(observed_routes[k].items())),
               "archived_label_share":v["archived_standard_label"]/v["occurrences"]}
            for k,v in stats.items()
        }
    result["input_hashes"] = {name:sha(path) for name,path in (
        ("legacy_dataset", archive/"dataset.jsonl"), ("raw_standard_archive", raw_path), ("frame", population/"frame.jsonl"),
        ("draw", population/"draw.jsonl"))}
    dump(population / "archive_coverage.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--population", type=Path, default=DEFAULT_RUN.with_name("cube_vig_population"))
    args = parser.parse_args()
    audit(args.archive, args.population)
