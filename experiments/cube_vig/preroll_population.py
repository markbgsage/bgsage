"""Map blinded checker occurrences to the same instant from the next roller's perspective.

Run 'python preroll_population.py freeze' once; 'assemble' joins completed labels.
The input census was reconstructed by population_sampling.py from the 500 seed games.
"""
import argparse
import gzip
import math
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "logs/cube_vig_population"
OUT = REPO / "logs/cube_vig_population_preroll"
TARGET_SIZES = {"train": 640, "validation": 192, "test": 320}
FLIP_OWNER = {"centered": "centered", "player": "opponent", "opponent": "player"}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_lines(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    tmp.replace(path)


def state_id(r):
    state = [r["board"], r["owner"], r["cube_value"], r["jacoby"], r["beaver"]]
    return hashlib.sha256(json.dumps(state, separators=(",", ":")).encode()).hexdigest()


def flipped(b):
    return [b[25], *(-x for x in b[24:0:-1]), b[0]]


def freeze(source, out):
    out.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((source / "manifest.json").read_bytes())
    for file in ("draw.jsonl", "frame.jsonl", "cube_frame.jsonl", "source_hashes.json"):
        if sha(source / file) != source_manifest["sha256"][file]:
            raise ValueError(f"Changed population input {file}")
    previous = {(r["seed"], r["turn"]): r for r in read(source / "frame.jsonl")}
    prior_draw = read(source / "draw.jsonl")
    before = read(source / "cube_frame.jsonl")
    pool = [r for r in before if r["turn"] > 0]
    frame_sizes = Counter(r["split"] for r in pool)
    game_sizes = Counter(r["group"] for r in pool)
    by_prior = {}
    frame = []
    for event in pool:
        r = dict(event)
        last = previous[r["seed"], r["turn"] - 1]
        assert r["board"] == flipped(last["board"])
        assert r["owner"] == FLIP_OWNER[last["owner"]] and r["cube_value"] == last["cube_value"]
        assert r["group"] == last["group"] and r["split"] == last["split"] and r["player"] == 3 - last["player"]
        assert (r["action"] == "double_pass") == last["followed_by_pass"]
        assert r["perspective"] == "pre_roll" and r["parent_board"] is None
        assert (r["away1"], r["away2"], r["is_crawford"], r["jacoby"], r["beaver"]) == (0, 0, False, True, True)
        r["cluster"] = r["group"]
        r["predecessor"] = {k: last[k] for k in ("id", "parent_board", "dice", "forced", "dance")}
        r["sampling_state_id"] = state_id(r)
        r["eligible_turns_in_game"] = game_sizes[r["group"]]
        r["inclusion_probability"] = TARGET_SIZES[r["split"]] / frame_sizes[r["split"]]
        r["inverse_probability_weight"] = frame_sizes[r["split"]] / TARGET_SIZES[r["split"]]
        frame.append(r)
        if last["id"] in by_prior:
            raise ValueError(f"Repeated predecessor {last['id']}")
        by_prior[last["id"]] = r
    assert len(frame) == len(previous) == len(by_prior)
    draw = [by_prior[r["id"]] for r in prior_draw]
    assert Counter(r["split"] for r in draw) == TARGET_SIZES
    assert len({r["id"] for r in draw}) == len(draw)
    states = defaultdict(list)
    for r in draw:
        states[r["split"], r["sampling_state_id"]].append(r)
    unique = []
    for members in states.values():
        r = dict(members[0])
        r["occurrence_ids"] = [s["id"] for s in members]
        r["multiplicity"] = len(members)
        unique.append(r)
    for name, rows in (("frame", frame), ("draw", draw), ("unique_states", unique)):
        write_lines(out / (name + ".jsonl"), rows)
    def census(rows):
        return dict(occurrences=len(rows), games=len({r["group"] for r in rows}),
                    states=len({r["sampling_state_id"] for r in rows}),
                    cube_owner=dict(Counter(r["owner"] for r in rows)),
                    observed_action=dict(Counter(r["action"] for r in rows)),
                    forced_predecessor=sum(r["predecessor"]["forced"] for r in rows),
                    dance_predecessor=sum(r["predecessor"]["dance"] for r in rows))
    def groups(rows):
        return {k: census([r for r in rows if k == "all" or r["split"] == k])
                for k in ("all", *TARGET_SIZES)}
    manifest = {
        "unit": "One visit to a nonterminal turn start before its cube decision, expressed from the roller's side.",
        "target": "Optimal preroll cubeful equity less true cubeless equity, both in units of the cube before the offer.",
        "source_policy": source_manifest["policy"],
        "rules": "Ordinary unlimited, Jacoby and beavers enabled. Historical trajectory execution only took or passed offers.",
        "opening": {"excluded_games_by_reason": source_manifest["excluded_reason_counts"],
                    "opening_contests_removed": len(before) - len(pool)},
        "method": "Exactly the existing label-blind draw of post-move occurrences transferred to the next roller. "
                  "No terminal checker play has a next turn. Retain positions preceding a drop and those where the roller cannot double.",
        "weighting": "Every occurrence has identical weight inside its partition. For pooled draw estimates, use inverse_probability_weight. "
                     "For an equal-game secondary estimand also divide by eligible_turns_in_game. Bootstrap whole games.",
        "deduplication": "Identical board, roller-relative stake/owner and rules share trial batches within a split; "
                         "predictions and scores retain all occurrences. Draws in other splits require independent seeds.",
        "inputs": {"manifest.json": sha(source/"manifest.json"), **source_manifest["sha256"]},
        "outputs": {n: sha(out/n) for n in ("frame.jsonl", "draw.jsonl", "unique_states.jsonl")},
        "frame": groups(frame), "draw": groups(draw),
        "split_unique_rollout_jobs": len(unique),
        "state_key_across_draw_splits": len({r["sampling_state_id"] for r in draw}),
        "inclusion_probability": {k: TARGET_SIZES[k] / frame_sizes[k] for k in TARGET_SIZES},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"frame": len(frame), "draw": len(draw), "split_state_jobs": len(unique),
                      "sha256": manifest["outputs"]}))


def assemble(out, label_path):
    manifest = json.loads((out/"manifest.json").read_bytes())
    if sha(out/"draw.jsonl") != manifest["outputs"]["draw.jsonl"]:
        raise ValueError("Draw hash differs from freeze")
    draw = read(out/"draw.jsonl")
    split_counts = Counter(r["split"] for r in draw)
    population_count = len({(r["split"], r["sampling_state_id"]) for r in draw})
    reference_path = label_path.with_name("manifest.json")
    reference = json.loads(reference_path.read_bytes())
    protocol = reference["protocol"]
    if (protocol["draw_sha256"] != manifest["outputs"]["draw.jsonl"]
            or reference["complete_states"] != population_count
            or reference["completed_batches"] != reference["planned_batches"]):
        raise ValueError("Label run is incomplete or uses a different draw")
    labels = {}
    for row in read(label_path):
        if row["id"] in labels:
            raise ValueError(f"Duplicate label {row['id']}")
        labels[row["id"]] = row
    if set(labels) != {r["id"] for r in draw}:
        raise ValueError(f"Expected exactly {len(draw)} unique drawn occurrence labels, received {len(labels)}")
    dataset = []
    per_state = {}
    for r in draw:
        label = labels[r["id"]]
        if label["split"] != r["split"] or abs(label["target_cf"]-label["target_cl"]-label["target_vig"]) > 1e-8:
            raise ValueError(f"Misaligned label {r['id']}")
        key = [r["split"], r["board"], r["owner"], r["cube_value"], r["jacoby"], r["beaver"]]
        key = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        if label["state_key"] != key:
            raise ValueError(f"Label is for a different roller or cube state at {r['id']}")
        expected_batches = protocol["test_batches"] if r["split"] == "test" else protocol["batches"]
        if label["n_batches"] != expected_batches or label["n_trials"] != expected_batches * protocol["config"]["n_trials"]:
            raise ValueError(f"Unexpected number of paths for {r['id']}")
        fields = ("target_cf", "target_cl", "target_vig", "cf_se", "cl_se", "vig_se", "equity_nd")
        if not all(math.isfinite(label[f]) for f in fields) or any(label[k] < 0 for k in ("cf_se", "cl_se", "vig_se")):
            raise ValueError(f"Invalid estimate for {r['id']}")
        nd, dt = label["equity_nd"], label["equity_dt"]
        if r["can_offer"]:
            assert label["equity_dp"] == 1. and dt is not None
            response = min(dt, 2 * dt) if r["beaver"] else dt
            expected_cf = max(nd, min(response, 1.))
        else:
            assert dt is None and label["equity_dp"] is None
            expected_cf = nd
        if abs(label["target_cf"] - expected_cf) > 1e-7:
            raise ValueError(f"Stored branch aggregation disagrees for {r['id']}")
        signature = {k:v for k,v in label.items() if k != "id"}
        if key in per_state and per_state[key] != signature:
            raise ValueError(f"Inconsistent repeated-state label for {r['id']}")
        per_state[key] = signature
        for key in label.keys() & r.keys():
            if r[key] != label[key]:
                raise ValueError(f"Conflicting {key} for {r['id']}")
        dataset.append({**r, **label})
    write_lines(out / "dataset.jsonl", dataset)
    paths = ["dataset.jsonl"]
    for partition in split_counts:
        name = ("benchmark" if partition == "test" else partition) + ".jsonl.gz"
        tmp = (out/name).with_suffix(".tmp")
        with tmp.open("wb") as file:
            with gzip.GzipFile(fileobj=file, filename="", mode="wb", mtime=0, compresslevel=6) as packed:
                for r in dataset:
                    if r["split"] == partition:
                        packed.write((json.dumps(r, separators=(",",":"), allow_nan=False)+"\n").encode())
        tmp.replace(out/name)
        paths.append(name)
    (out / "label_manifest.json").write_text(json.dumps({
        "draw_sha256": manifest["outputs"]["draw.jsonl"], "label_sha256": sha(label_path),
        "reference_manifest_sha256": sha(reference_path), "reference_protocol": protocol,
        "rows": len(dataset), "unique_state_jobs": len(per_state), "split_counts": split_counts,
        "outputs": {p: sha(out/p) for p in paths}, "assembly_sha256": sha(Path(__file__)),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "assemble"))
    p.add_argument("--source", type=Path, default=SOURCE)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--labels", type=Path)
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a.source, a.out)
    else:
        assemble(a.out, a.labels or a.out/"labels"/"labels.jsonl")

