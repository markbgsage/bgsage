"""Compare rule-transfer predictions with independently played match cube branches.

The audit uses one of the four paired rollout replicates per sampled live board.
Run after rule_transfer_forced_take_audit.py and collection of the main rollouts.
"""
from collections import defaultdict
import json
import gzip
from pathlib import Path
from statistics import fmean

RUN = Path(__file__).resolve().parents[2]/"logs/cube_vig_rule_transfer"


def read_lines(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def key(row):
    return row["scenario"], row["state"]


def rmse(values):
    return fmean(x*x for x in values)**.5


def compute():
    rows = read_lines(RUN/"native/forced_take_audit.jsonl")
    assert len(rows) == len(set(map(key, rows))) == 96
    wanted = set(map(key, rows))
    dataset = RUN.parents[1]/"experiments/cube_vig/artifacts/cube_vig_population_bounded_refresh/test/benchmark.jsonl.gz"
    with gzip.open(dataset, "rt", encoding="utf8") as stream:
        states = {r["id"]:r["state_key"] for r in (json.loads(line) for line in stream)}
    fc = {(r["scenario"], states[r["id"]]):r for r in read_lines(RUN/"predictions/test.jsonl")}
    ref = {}
    for shard in (RUN/"aws/results").glob("*.json"):
        for r in json.loads(shard.read_bytes())["rows"]:
            if key(r) in wanted and r["rep"] == 0:
                if key(r) in ref:
                    raise ValueError("Duplicate paired audit trial")
                ref[key(r)] = r["payload"]
    if set(ref) != wanted:
        raise ValueError(f"Collected {len(ref)} of {len(wanted)} paired pilot seeds")
    panels = defaultdict(list)
    for r in rows:
        tag = key(r)
        assert r["seed"] == ref[tag]["seed"]
        panels[r["scenario"]].append(r)
        panels["all"].append(r)
    result = {}
    for name, panel in sorted(panels.items()):
        displacement = {}
        for branch, left, right in (("nd","separate_nd","nd"), ("dt","separate_dt","fused_dt"),
                                    ("optimal","separate_opt","fused_opt")):
            diff = [r[left]-r[right] for r in panel]
            displacement[branch] = {"mean":fmean(diff), "rmse":rmse(diff)}
        prediction_error = {}
        for policy, cf in (("published","fused_opt"),("independent","separate_opt")):
            prediction_error[policy] = {
                m:rmse([fc[key(r)][m]["vig"] - (r[cf] - ref[key(r)]["cl"]) for r in panel])
                for m in ("static","roll21")
            }
        result[name] = dict(n=len(panel),policy_difference=displacement,prediction_rmse=prediction_error,
                            offer_disagreements=sum((r["separate_opt"]>r["separate_nd"]) !=
                                                    (r["fused_opt"]>r["nd"]) for r in panel))
    return result


if __name__ == "__main__":
    result = compute()
    out = RUN/"native/forced_take_summary.json"
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(out)
    print(json.dumps(result["all"],indent=2))
