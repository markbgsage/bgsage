# SPDX-License-Identifier: MPL-2.0
"""Verify historical checker means against surviving constituent batch records."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def batch_files(root, source):
    if source == "pasko":
        base = root / "data/pasko_money_benchmark/build"
        return [base / "stage3_batches.jsonl", base / "stage3_smart_batches.jsonl"]
    if not source.startswith("special/"):
        return []
    family = source.split("/", 1)[1]
    base = root / "backgame_ref_positions/benchmark"
    if family == "snake":
        return sorted(base.glob("snake r2b* rollout.batches.jsonl"))
    files = [base / (family + " s11v2 rollout.batches.jsonl")]
    # Extra candidate runs can be spliced onto the same reference. Require
    # agreement on both equities AND every outcome probability before using
    # any batch bundle as evidence of what went into a stored row.
    return files + sorted(base.glob(family + " cand* rollout.batches.jsonl"))


def signature(m):
    return [m["equity"], m["cubeless_equity"], *m["probs"]]


def audit_batches(root, rows):
    by_source = defaultdict(dict)
    for r in rows:
        if r["kind"] == "checker":
            root_key = r["root_id"].rsplit("/", 1)[1]
            by_source[r["source"]][root_key, tuple(r["board"])] = r
    certified, mixed = set(), set()
    inputs = {}
    unreadable_lines = Counter()
    pasko_path = root / "data/pasko_money_benchmark/build/stage3_rollout.jsonl"
    pasko_bytes = pasko_path.read_bytes()
    inputs[pasko_path.relative_to(root).as_posix()] = hashlib.sha256(pasko_bytes).hexdigest()
    pasko_batch_counts = {d["key"]: d["rollout_batches"] for d in
                          map(json.loads, pasko_bytes.splitlines()) if d["kind"] == "checker"}
    for src, reference in by_source.items():
        for p in batch_files(root, src):
            if not p.is_file():
                continue
            grouped = defaultdict(dict)
            sha = hashlib.sha256()
            with p.open("rb") as stream:
                for line in stream:
                    sha.update(line)
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        unreadable_lines[p.relative_to(root).as_posix()] += 1
                        continue
                    key = rec["key"]
                    root_key = key.split("|", 1)[0]
                    for m in rec.get("moves", []):
                        board = tuple(m["board"])
                        if (root_key, board) in reference:
                            grouped[key, board][rec["batch_idx"]] = (
                                rec.get("n_trials", 1), m["eval_level"], signature(m))
            inputs[p.relative_to(root).as_posix()] = sha.hexdigest()
            for (key, board), batches in grouped.items():
                r = reference[key.split("|", 1)[0], board]
                truth = [r["target_cf"], r["archive_cl"], *r["rollout_probs"]]
                vals = list(batches.values())
                # Match the full extent of the archive mean before identifying
                # its policy. Some older workers pooled equal batch means,
                # others pooled by path count.
                weights = [[n for n, _, _ in vals]]
                if len(set(weights[0])) > 1:
                    weights.append([1] * len(vals))
                for w in weights:
                    n = sum(w)
                    if all(abs(sum(x[2][i]*t for x,t in zip(vals,w))/n - v) <= 1e-7
                           for i,v in enumerate(truth)):
                        if all(level == "Rollout" for _,level,_ in vals):
                            # A reproduced mean alone does not prove that all
                            # constituent trials were recovered (e.g. constants).
                            complete = (len(batches) == pasko_batch_counts.get(key)
                                        if src == "pasko" and r["reference_policy"] == "historical"
                                        else sum(x[0] for x in vals) == r["n_trials"])
                            if complete:
                                certified.add(r["id"])
                        else:
                            mixed.add(r["id"])
                        break
    coverage = Counter()
    for src, group in by_source.items():
        for r in group.values():
            state = ("mixed" if r["id"] in mixed else
                     "all_batches_rollout" if r["id"] in certified else "archive_label_only")
            coverage[src, r["split"], state] += 1
    return mixed, certified - mixed, {"inputs": inputs, "unreadable_lines": unreadable_lines, "coverage": [
        dict(source=src, split=split, status=s, n=n)
        for (src,split,s),n in sorted(coverage.items())]}

