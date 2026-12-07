# SPDX-License-Identifier: MPL-2.0
"""Build a position- and game-separated benchmark from full-rollout records."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "logs/cube_vig"
SEED = "sage-cube-vig-v1"
BROAD = {
    "standard": "money_benchmark",
    "pasko": "pasko_money_benchmark",
    "match5": "match_benchmark/5pt",
}
ANCHORS = [f"{pair} backgame" for pair in (21, 31, 32, 41, 42, 43, 51, 52, 53, 54)]
OTHER_FAMILIES = ["containment", "massive backgame", "Positions XG gets wrong", "snake"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def engine():
    sys.path.insert(0, str(ROOT / "build"))
    if os.name == "nt" and os.environ.get("CUDA_PATH"):
        dll_dir = Path(os.environ["CUDA_PATH"]) / "bin/x64"
        if dll_dir.is_dir():
            global _cuda_dll_dir
            _cuda_dll_dir = os.add_dll_directory(str(dll_dir))
    import bgbot_cpp
    return bgbot_cpp


def split_clusters(clusters, n_val, n_test):
    ranked = sorted(clusters, key=lambda s: digest((SEED + s).encode()))
    return {k: ("test" if i < n_test else
                "validation" if i < n_test + n_val else "train")
            for i, k in enumerate(ranked)}


def board_identity(board):
    # Same physical board under the engine's perspective transform. Bar signs
    # stay positive, unlike the signs on the 24 playing points.
    flipped = [board[25], *(-i for i in board[24:0:-1]), board[0]]
    return bytes(v + 15 for v in min(board, flipped))


def families():
    return {"special/" + s: s for s in ANCHORS + OTHER_FAMILIES}


def repair_pasko_cube_pairs(archive, metadata):
    # The Pasko splice copied S11 ND/DT/DP but left S9 probabilities and
    # decision flags. Restore its matching raw run for retained rollout roots.
    rerolls = {}
    metadata["pasko"]["cube_pair_sources"] = []
    for name in ("refbias_s11_rollout.jsonl", "refbias_s11_12t_rollout.jsonl"):
        path = ROOT / "data/pasko_money_benchmark/build" / name
        raw = path.read_bytes()
        metadata["pasko"]["cube_pair_sources"].append(
            {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(raw)})
        for line in raw.splitlines():
            d = json.loads(line)
            if d["kind"] == "cube":
                rerolls[d["key"]] = d
    repaired = 0
    for d in archive["decisions"]:
        if d["kind"] != "cube" or d.get("reference_player") != "stage11":
            continue
        if d.get("eval_level") != "Rollout":
            continue
        raw = rerolls[d["key"]]
        if raw["eval_level"] != "Rollout" or any(
                abs(raw[f] - d[f]) > 1e-7 for f in ("equity_nd", "equity_dt", "equity_dp")):
            raise ValueError(f"Unmatched Pasko raw reroll at {d['key']}")
        for field in ("probs", "should_double_ref", "should_take_ref", "is_beaver",
                      "optimal_action", "rollout_se"):
            d[field] = raw[field]
        repaired += 1
    metadata["pasko"]["repaired_cube_roots_before_split_purge"] = repaired


def sources(metadata, assignments):
    for name, folder in BROAD.items():
        p = ROOT / "data" / folder / "benchmark.json.gz"
        raw = p.read_bytes()
        archive = json.loads(gzip.decompress(raw))
        metadata[name] = {"path": p.relative_to(ROOT).as_posix(),
                          "sha256": digest(raw), "archive_metadata": archive["meta"]}
        if name == "pasko":
            repair_pasko_cube_pairs(archive, metadata)
        clusters = {f"{name}/{r['seed']}" for r in archive["decisions"]}
        assignments.update(split_clusters(clusters, round(.15 * len(clusters)), round(.2 * len(clusters))))
        for r in archive["decisions"]:
            if r["tier"] == "rollout":
                yield name, f"{name}/{r['seed']}", r
    for subset, val, test in ((ANCHORS, 2, 2), (OTHER_FAMILIES, 1, 1)):
        assignments.update(split_clusters(["special/" + s for s in subset], val, test))
    for name, title in families().items():
        p = ROOT / "backgame_ref_positions/benchmark" / (title + " rollout.jsonl")
        raw = p.read_bytes()
        metadata[name] = {"path": p.relative_to(ROOT).as_posix(), "sha256": digest(raw)}
        for line in raw.splitlines():
            if line.strip():
                yield name, name, json.loads(line)


def unlimited_equity(p):
    return 2 * p[0] - 1 + p[1] + p[2] - p[3] - p[4]


def extract(native, source, cluster, split, d, excluded):
    cv = d["cube_value"]
    owner = d["cube_owner"]
    a1, a2 = d.get("away1", 0), d.get("away2", 0)
    craw = d.get("is_crawford", False)
    is_match = a1 > 0
    policy = d.get("reference_version", d.get("reference_player", "historical"))
    if source.startswith("special/"):
        expected = "s11r2b" if source == "special/snake" else "s11v2"
        if policy != expected or d["n_trials"] != 5184:
            raise ValueError(f"Unexpected specialist reference: {source} {d['key']} {policy}")
    root_id = source + "/" + d["key"]
    common = dict(source=source, group=cluster, cluster=cluster, split=split, root_id=root_id,
                  owner=owner, cube_value=cv, away1=a1, away2=a2, is_crawford=craw,
                  jacoby=not is_match, beaver=not is_match, n_trials=d.get("n_trials"),
                  reference_policy=policy, archive_game_plan=d.get("game_plan"))
    parent = d["board"]
    if d["kind"] == "checker":
        for m in d["moves"]:
            if m["eval_level"] != "Rollout":
                excluded["shallow_checker_candidate"] += 1
                continue
            yield dict(common, board=m["board"], parent_board=parent, kind="checker",
                       perspective="post_move", rollout_probs=m["probs"],
                       archive_cl=m["cubeless_equity"], target_cf=m["equity"],
                       cl_se=m.get("std_error"), cf_se=None)
        return
    if d["kind"] == "cube" and d["eval_level"] != "Rollout":
        excluded["shallow_cube"] += 1
        return
    if d["kind"] != "cube":
        raise ValueError(f"Unexpected cube record {root_id}")
    nd = dict(common, board=parent, parent_board=None, perspective="pre_roll",
              rollout_probs=d["probs"], archive_cl=None, cl_se=None, cf_se=None)
    yield dict(nd, kind="nd", target_cf=d["equity_nd"], cf_se=d.get("rollout_se"))
    if owner == "opponent" or d.get("is_beaver") or craw or (is_match and a1 <= cv):
        excluded["ineligible_dt"] += 1
        return
    if not is_match:
        dt = d["equity_dt"] / 2
    else:
        mwc = native.eq2mwc(d["equity_dt"], a1, a2, cv, craw)
        dt = native.mwc2eq(mwc, a1, a2, cv * 2, craw)
        if abs(mwc - native.eq2mwc(dt, a1, a2, cv * 2, craw)) > 1e-5:
            raise ValueError(f"DT MWC roundtrip failed at {root_id}")
    yield dict(nd, kind="dt", owner="opponent", cube_value=cv * 2, target_cf=dt)


def prepare(out):
    native = engine()
    metadata, assignments = {}, {}
    excluded, policy_counts, prob_audit = Counter(), Counter(), Counter()
    rows = []
    board_splits = defaultdict(set)
    for source, cluster, decision in sources(metadata, assignments):
        for r in extract(native, source, cluster, assignments[cluster], decision, excluded):
            p = r["rollout_probs"]
            if len(p) != 5 or not all(math.isfinite(v) for v in p):
                raise ValueError(f"Invalid rollout probabilities in {r['root_id']}")
            raw_cl = unlimited_equity(p)
            if r["archive_cl"] is not None:
                if abs(raw_cl - r["archive_cl"]) > 1e-4:
                    # Bearoff DB probabilities or probability clamps can differ from
                    # the saved scalar. Preserve both, and count the differences.
                    prob_audit["archive_unlimited_cl_differs_from_prob_formula"] += 1
                raw_cl = r["archive_cl"]
            r["target_cl_unlimited"] = raw_cl
            if r["away1"]:
                score = (r["away1"], r["away2"], r["cube_value"], r["is_crawford"])
                r["target_cl"] = native.mwc2eq(native.cubeless_mwc(p, *score), *score)
            else:
                r["target_cl"] = raw_cl
            if not all(math.isfinite(r[k]) for k in ("target_cl", "target_cf")):
                raise ValueError(f"Nonfinite equity in {r['root_id']}")
            r["id"] = f"{r['root_id']}/{r['kind']}/" + digest(json_bytes(r["board"]))[:16]
            parent_key = board_identity(r["parent_board"] or r["board"])
            endpoint_key = board_identity(r["board"])
            board_splits[parent_key].add(r["split"])
            board_splits[endpoint_key].add(r["split"])
            rows.append((parent_key, endpoint_key, r))
            policy_counts[source + ":" + r["reference_policy"]] += 1

    # Remove whole roots with a parent/rolled endpoint shared across ANY
    # two splits, even across rules, cube settings, sources or perspectives.
    blocked = {k for k, splits in board_splits.items() if len(splits) > 1}
    blocked_roots = {r["root_id"] for a, b, r in rows if a in blocked or b in blocked}
    dedup = set()
    clean = []
    for _, _, r in rows:
        if r["root_id"] in blocked_roots:
            excluded["cross_split_root_or_endpoint"] += 1
            continue
        identity = (tuple(r["board"]), r["perspective"], r["owner"], r["cube_value"],
                    r["away1"], r["away2"], r["is_crawford"])
        if identity in dedup:
            excluded["repeated_same_state"] += 1
            continue
        dedup.add(identity)
        clean.append(r)

    from audit_batches import audit_batches
    mixed, certified, batch_audit = audit_batches(ROOT, clean)
    # There are two decided positions with historical rollout values in place
    # of their known settlement. Treat them as outside this stochastic panel.
    def already_won(r):
        b = r["board"]
        return (not b[25] and max(b[1:25]) <= 0) or (not b[0] and min(b[1:25]) >= 0)
    terminals = {r["id"] for r in clean if already_won(r)}
    excluded["mixed_checker_batches"] = len(mixed)
    excluded["already_decided"] = len(terminals - mixed)
    clean = [r for r in clean if r["id"] not in mixed and r["id"] not in terminals]
    out.mkdir(parents=True, exist_ok=True)
    certified = certified.difference(terminals)
    certified_path = out / "certified_checker_ids.txt.gz"
    certified_path.write_bytes(gzip.compress(("\n".join(sorted(certified)) + "\n").encode(), mtime=0))
    batch_audit["certified_ids"] = {"file": certified_path.name, "rows": len(certified),
                                    "sha256": digest(certified_path.read_bytes())}
    batch_audit["excluded_mixed_row_ids"] = sorted(mixed)
    batch_audit["excluded_terminal_ids"] = sorted(terminals)
    (out / "batch_audit.json").write_text(json.dumps(batch_audit, indent=2), encoding="utf-8")

    data_file = out / "dataset.jsonl"
    tmp = data_file.with_suffix(".tmp")
    counts = Counter()
    roots, used_clusters = defaultdict(set), defaultdict(set)
    with tmp.open("wb") as stream:
        sha = hashlib.sha256()
        for r in clean:
            line = json_bytes(r) + b"\n"
            sha.update(line)
            stream.write(line)
            counts[(r["split"], r["source"], r["kind"])] += 1
            roots[r["split"]].add(r["root_id"])
            used_clusters[r["split"]].add(r["cluster"])
    tmp.replace(data_file)
    manifest = dict(
        split_seed=SEED, sha256=sha.hexdigest(), sources=metadata,
        native_math_extension_sha256=digest(Path(native.__file__).read_bytes()),
        rows=len(clean), roots={s: len(a) for s, a in roots.items()},
        clusters={s: len(a) for s, a in used_clusters.items()},
        counts=[dict(split=s, source=src, kind=k, n=n) for (s, src, k), n in sorted(counts.items())],
        excluded=excluded, probability_audit=prob_audit, prefilter_policy_counts=policy_counts,
        cross_split_physical_boards=len(blocked), purged_roots=len(blocked_roots),
        assignments=assignments, batch_audit_sha256=digest((out / 'batch_audit.json').read_bytes()),
    )
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print({k: manifest[k] for k in ("rows", "roots", "clusters", "sha256", "excluded")})


def pack_splits(out):
    """Write deterministic compressed splits without rerunning or reading source archives."""
    from contextlib import ExitStack
    names = {"train": "train.jsonl.gz", "validation": "validation.jsonl.gz",
             "test": "benchmark.jsonl.gz"}
    manifest_file = out / "dataset_manifest.json"
    manifest = json.loads(manifest_file.read_bytes())
    sha = hashlib.sha256()
    counts = Counter()
    with ExitStack() as stack:
        streams = {}
        for split, name in names.items():
            raw = stack.enter_context((out / (name + ".tmp")).open("wb"))
            streams[split] = stack.enter_context(gzip.GzipFile(
                filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=5))
        with (out / "dataset.jsonl").open("rb") as src:
            for line in src:
                sha.update(line)
                split = json.loads(line)["split"]
                streams[split].write(line)
                counts[split] += 1
    if sha.hexdigest() != manifest["sha256"] or sum(counts.values()) != manifest["rows"]:
        raise ValueError("Combined dataset differs from frozen manifest")
    products = {}
    for split, name in names.items():
        path = out / name
        path.with_suffix(path.suffix + ".tmp").replace(path)
        products[split] = {"file": name, "rows": counts[split],
                           "sha256": digest(path.read_bytes())}
    manifest["split_files"] = products
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(products)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pack-only", action="store_true")
    args = parser.parse_args()
    if not args.pack_only:
        prepare(args.out)
    pack_splits(args.out)
