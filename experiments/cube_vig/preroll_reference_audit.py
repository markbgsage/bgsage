"""Quantify precision and root-action uncertainty for the frozen pre-roll rollout labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

import numpy as np


def magnitude(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=float(x.mean()),rms=float(np.mean(x*x)**.5),
                median_abs=float(np.median(abs(x))),p90_abs=float(np.quantile(abs(x),.9)),
                max_abs=float(max(abs(x))))


def summarize(rows, raw):
    unique = {r["state_key"] for r in rows}
    db = np.array([r["half_vigs"][0]-r["half_vigs"][1] for r in rows])
    # Halves have equal independent path counts. For a locally fixed root
    # action, variance of their difference is 4 times pooled-label variance.
    # Keep this empirical check separate from the nonlinear jackknife.
    unrelated_variance = []
    fixed_variance = []
    for r in rows:
        nd, dt, cl = raw[r["state_key"]].T
        chosen = {"nd":nd,"dt":dt,"beaver":2*dt,"dp":np.ones_like(nd)}[r["root_action"]]
        n = len(cl)
        unrelated_variance.append((chosen.var(ddof=1)+cl.var(ddof=1))/n)
        fixed_variance.append((chosen-cl).var(ddof=1)/n)
    return dict(occurrences=len(rows),split_states=len(unique),
                root_actions=dict(Counter(r["root_action"] for r in rows)),
                root_half_disagreements=sum(r["half_actions"][0]!=r["half_actions"][1] for r in rows),
                vig_precision_jackknife=magnitude([r["vig_se"] for r in rows]),
                cl_precision_jackknife=magnitude([r["cl_se"] for r in rows]),
                cf_precision_jackknife=magnitude([r["cf_se"] for r in rows]),
                split_half_noise_rms_for_pooled_vig=(float(np.mean(db**2))**.5)/2,
                mean_mc_variance_fixed_action_paired=float(np.mean(fixed_variance)),
                mean_mc_variance_fixed_action_independent_dice=float(np.mean(unrelated_variance)),
                crossfit_minus_pooled_vig=magnitude([r["crossfit_vig"]-r["target_vig"] for r in rows]),
                cf_paths_proxy_cl_minus_true_cubeless=magnitude([r["cubeful_policy_cl"]-r["target_cl"]
                                                                  for r in rows]))


def run(directory):
    meta = json.loads((directory/"manifest.json").read_text())
    if meta["complete_states"]!=meta["n_states"]: raise ValueError("Await full label output")
    labels = [json.loads(s) for s in (directory/"labels.jsonl").read_text().splitlines()]
    if len(labels)!=meta["n_occurrences"] or len({r["id"] for r in labels})!=len(labels):
        raise ValueError("Incomplete or duplicated occurrences")
    db = sqlite3.connect(directory/"batches.sqlite")
    raw = {}
    seeds = set()
    for k,rep,payload in db.execute("SELECT state,rep,payload FROM batches ORDER BY state,rep"):
        b = json.loads(payload)
        if b["seed"] in seeds: raise ValueError("Replicate seeds collided")
        seeds.add(b["seed"])
        raw.setdefault(k,[]).append([b["nd"],b["dt"],b["cl"]])
    db.close()
    if len(seeds)!=meta["planned_batches"]: raise ValueError("Missing replicate")
    raw = {k:np.array(v) for k,v in raw.items()}
    splits={r["split"] for r in labels}
    result = {s:summarize([r for r in labels if r["split"]==s],raw)
              for s in ("train","validation","test") if s in splits}
    result["settings"] = dict(replicates=len(seeds),seed_collisions=0,
                              per_rep_paths=meta["protocol"]["config"]["n_trials"],
                              comments="Occurrence-weighted within each partition. Precision uses independent "
                                       "batches. The two policies share a dice stream within each batch.")
    out=directory/"reference_quality.json"
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels",type=Path)
    run(parser.parse_args().labels)

