"""Post-hoc sensitivity to provably lost single games in the locked cube-vig benchmark."""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from population_large_score import RUN, metrics, read, sha, vector
from preroll_sample_audit import race


def forced_single_loss(board):
    if not race(board):
        return False
    roller = sum(max(0, p) for p in board[1:25])
    other = sum(max(0, -p) for p in board[1:25])
    return 4 < roller < 15 and 1 <= other <= 2 and -board[24] == other


def rms(x):
    return float(np.mean(x**2)**.5)


def diagnose(run):
    lockfile = run/"models/lock.json"
    lock = json.loads(lockfile.read_bytes())
    formal = json.loads((run/"scores.json").read_bytes())
    models = lock["models"]
    winner = lock["winner"]
    if formal["lock_sha256"] != sha(lockfile):
        raise ValueError("Official scores and lock differ")
    draw = {s:read(run/s/"draw.jsonl") for s in ("train","validation","test")}
    mask = {s:np.array([forced_single_loss(r["board"]) for r in rows]) for s,rows in draw.items()}
    sample = draw["test"]
    labels = read(run/"test/labels/labels.jsonl")
    pred = read(run/"models/test_predictions.jsonl")
    if [r["id"] for r in labels] != [r["id"] for r in pred]:
        raise ValueError("Unaligned held-out labels")
    targets = {k:vector([r[k] for r in labels]) for k in ("target_cl","target_cf","target_vig","crossfit_vig")}
    cl = vector([r["cubeless"] for r in pred])
    raw = vector([r["raw_cubeless"] for r in pred])
    vig, cf = (vector([[r["models"][n][k] for n in models] for r in pred]) for k in ("vig","cf"))
    flags = mask["test"]
    physical = np.array([r["race"] for r in pred], dtype=bool)
    all_rows = np.ones(len(pred), dtype=bool)
    base_errors = vig - targets["target_vig"][:,None]
    excess = base_errors[:,models.index(winner)]**2 - base_errors[:,models.index("janowski")]**2
    ranked = np.flatnonzero(physical)
    ranked = ranked[np.argsort(-excess[ranked])]
    with np.load(run/"test/features/features.npz",allow_pickle=False) as features:
        if list(features["row_ids"]) != [r["id"] for r in pred]:
            raise ValueError("Features and forecasts differ")
        records = []
        for i in ranked[:5]:
            r = sample[i]
            records.append(dict(id=r["id"],board=r["board"],owner=r["owner"],cube=r["cube_value"],network=r["network"],
                                raw_cubeless=raw[i], probs=features["probs"][i].tolist(),
                                bounded_probs=features["bounded_probs"][i].tolist(),
                                analytical_loss=bool(flags[i]), original_exact_rule=pred[i]["exact"],
                                target={k:labels[i][k] for k in ("target_cl","target_cf","target_vig","vig_se","half_vigs")},
                                predictions=pred[i]["models"], excess_squared_error=float(excess[i]),
                                share_of_race_excess=float(excess[i]/excess[physical].sum())))
    recalc = {str(n):{m:rms(base_errors[ranked[n:],i]) for i,m in enumerate(models)} for n in (0,1,2)}
    vig[flags]=0.
    cf[flags]=-1.
    cl[flags]=-1.
    frame = sorted(json.loads((run/"test/manifest.json").read_bytes())["eligible_turns_by_game"])
    sensitivity = {name:metrics(sample,models,(cl,raw,vig,cf),targets,row_mask,frame,winner)
                   for name,row_mask in (("all",all_rows),("race",physical))}
    max_cf = float(np.max(abs(targets["target_cf"][flags]+1)))
    max_cl = float(np.max(abs(targets["target_cl"][flags]+1)))
    report = dict(analysis="Post-hoc sensitivity after opening the test. Retain the locked 4,000-turn scores as primary.",
                  reason="In a physical race, more than four men left prevents the roller finishing now. "
                         "The opponent has only one or two men on its ace point and always finishes next turn. "
                         "Both have borne off, so rolling loses exactly a single. Doubling cannot improve that outcome.",
                  target_splits={s:int(flags.sum()) for s,flags in mask.items()},
                  benchmark_ids=[r["id"] for r,f in zip(sample,flags) if f],
                  max_rollout_cf_error=max_cf,max_rollout_cl_error=max_cl,
                  top_race_cases=records,leave_top_worst_by_squared_excess_for_validation_winner=recalc,
                  metrics_after_joint_exact_override=sensitivity,
                  primary_scores_sha256=sha(run/"scores.json"),lock_sha256=sha(lockfile))
    path=run/"race_diagnostic.json"
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(path, report["target_splits"], "max exact reference error", max(max_cf,max_cl))


if __name__=="__main__":
    with threadpool_limits(1):
        diagnose(RUN)
