"""Training-only audit of the Jacoby adjustment and admissible ranges."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


def audit(run):
    rows = [json.loads(line) for line in (run / "dataset.jsonl").read_text(
        encoding="utf-8-sig").splitlines()]
    train = np.array([r["split"] == "train" for r in rows])
    with np.load(run / "features.npz") as z:
        assert z["row_ids"].tolist() == [r["id"] for r in rows]
        f = {key: z[key][train] for key in ("oracle_dead", "oracle_live", "baseline",
             "cubeless", "probs", "absolute_lower", "absolute_upper", "hard_lower", "hard_upper")}
    rows = [r for r in rows if r["split"] == "train"]
    counts = Counter(r["root_id"] for r in rows)
    weights = np.array([1/counts[r["root_id"]] for r in rows])
    cf = np.array([r["target_cf"] for r in rows])
    cl = np.array([r["target_cl"] for r in rows])
    jacoby = np.array([r["away1"] == 0 and r["jacoby"] and r["owner"] == "centered" for r in rows])
    pre = np.array([r["perspective"] == "pre_roll" for r in rows])
    standard = np.array([r["source"] == "standard" for r in rows])
    p = f["probs"][:,0]
    vig = cf-cl
    dead = f["oracle_dead"]
    lo = np.minimum(dead, f["oracle_live"])
    hi = np.maximum(dead, f["oracle_live"])
    result = {}
    for label, mask in {"all":np.ones(len(rows), bool), "center_jacoby":jacoby,
            "center_jacoby_pre":jacoby&pre, "center_jacoby_post":jacoby&~pre,
            "standard_center_pre":standard&jacoby&pre, "standard_center_post":standard&jacoby&~pre,
            "center_jacoby_win_45_55":jacoby&(abs(p-.5)<.05),
            "center_jacoby_win_over_75":jacoby&(p>.75)}.items():
        def mean(a):
            return float(np.average(a[mask], weights=weights[mask]))
        result[label] = dict(rows=int(mask.sum()), root_weight=float(weights[mask].sum()),
                mean_vig=mean(vig), mean_abs_vig=mean(abs(vig)),
                mean_dead_minus_cl=mean(dead-cl), mean_abs_dead_minus_cl=mean(abs(dead-cl)),
                mean_cf_minus_dead=mean(cf-dead), mean_abs_cf_minus_dead=mean(abs(cf-dead)),
                oracle_interval_exit_01=mean((cf < lo-.01) | (cf > hi+.01)),
                absolute_exit_01=mean((cf < f["absolute_lower"]-.01) | (cf > f["absolute_upper"]+.01)))
    violation = np.maximum(f["absolute_lower"]-f["baseline"], f["baseline"]-f["absolute_upper"])
    i = int(np.argmax(violation))
    result["largest_baseline_payout_exit"] = dict(row=rows[i]["id"], board=rows[i]["board"],
          p=f["probs"][i].tolist(), cubeless=float(f["cubeless"][i]), baseline=float(f["baseline"][i]),
          payout_interval=[float(f["absolute_lower"][i]), float(f["absolute_upper"][i])],
          rollout_cf=float(cf[i]), rollout_cl=float(cl[i]))
    return result


if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/"logs"/"cube_vig"
    (run / "bounds_train.json").write_text(json.dumps(audit(run), indent=2), encoding="utf-8")

