"""Refit locked model recipes on revised cubeless targets and the frozen bounded S11 features.

Run with `pooled` for the projection-only sensitivity or `refresh` after new
rollout train/validation labels are published. Held-out pooled labels are
created and scored only after the frozen forecasts have been written.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from bounded_population_fit import ORIGINAL, OUT, NATIVE_SHA, copy_verified
from bounded_label_audit import final_projection
from large_population_fit import PLAN_FILE, SPLITS, lock, save_json, sha, threadpool_limits
from population_model_inputs import read_rows


def prepare_inputs(run, previous):
    if sha(PLAN_FILE) != previous["plan_sha256"]:
        raise ValueError("Unexpected candidate or selection grid")
    for split in SPLITS:
        directory = Path(split)
        for filename, checksum in (("draw.jsonl", previous["draw_sha256"][split]),
                                   ("features/features.npz", previous["feature_sha256"][split])):
            path = directory/filename
            copy_verified(OUT/path, run/path, checksum)
        meta = directory/"features/features.json"
        copy_verified(OUT/meta, run/meta, sha(OUT/meta))


def pooled_labels(run, split):
    rows = read_rows(run/split/"draw.jsonl")
    source = ORIGINAL/split/"labels/labels.jsonl"
    folder = run/split/"labels"
    folder.mkdir(exist_ok=True)
    target = folder/"labels.jsonl"
    temp = folder/"labels.tmp"
    changes = []
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for row, label in zip(rows, read_rows(source), strict=True):
            if label["id"] != row["id"] or label["split"] != split:
                raise ValueError("Draw and reference IDs differ")
            bounded = final_projection(row["board"], label["rollout_probs"])
            p, g, b, l, k = bounded
            cl = 2*p - 1 + g - l + b - k
            changes.append(cl - label["target_cl"])
            label.update(rollout_probs=bounded, target_cl=cl, target_vig=label["target_cf"]-cl,
                         crossfit_vig=label["crossfit_cf"]-cl)
            stream.write(json.dumps(label, allow_nan=False, separators=(",", ":")) + "\n")
    if target.exists() and sha(target) != sha(temp):
        raise ValueError("Existing projection-only reference differs")
    temp.replace(target)
    shifts = np.array(changes)
    save_json(folder/"pooled_projection.json", dict(n=len(rows), source_sha256=sha(source),
              labels_sha256=sha(target), max_abs=float(np.abs(shifts).max()),
              rms=float(np.mean(shifts**2)**.5), above_1e_6=int((np.abs(shifts)>1e-6).sum()),
              raw_diagnostics="SE, covariance, half-batch vigs and cubeful-policy CL retain their original estimates."))


def score_pooled(run, previous):
    fixed = OUT/"models"
    fitted = run/"models"
    fitted_lock = json.loads((fitted/"lock.json").read_bytes())
    scores = {}
    for split in ("validation", "test"):
        labels = read_rows(run/split/"labels/labels.jsonl")
        scores[split] = {}
        for key, folder, meta in (("fixed_bounded_input_fit", fixed, previous),
                                  ("refit", fitted, fitted_lock)):
            path = folder/f"{split}_predictions.jsonl"
            if sha(path) != meta["predictions_sha256"][split]:
                raise ValueError("Frozen predictions changed")
            forecasts = read_rows(path)
            if [r["id"] for r in labels] != [r["id"] for r in forecasts]:
                raise ValueError("Prediction IDs and labels differ")
            race = np.array([r["race"] for r in forecasts])
            truth = np.array([r["target_vig"] for r in labels])
            errors = {m:np.array([r["models"][m]["vig"] for r in forecasts])-truth for m in meta["models"]}
            scores[split][key] = {
                name:dict(n=int(mask.sum()), rmse={m:float(np.mean(e[mask]**2)**.5) for m,e in errors.items()})
                for name, mask in (("all",np.ones(len(truth),bool)), ("race",race), ("contact",~race))}
    output = dict(fixed_lock_sha256=sha(fixed/"lock.json"), refit_lock_sha256=sha(fitted/"lock.json"),
                  test_labels_sha256=sha(run/"test/labels/labels.jsonl"), scores=scores)
    save_json(run/"pooled_sensitivity.json", output)
    print(json.dumps(scores["test"]["refit"]["all"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["pooled", "refresh"])
    target = parser.parse_args().target
    run = OUT.with_name(OUT.name+"_"+target)
    previous = json.loads((OUT/"models/lock.json").read_bytes())
    prepare_inputs(run, previous)
    # Freeze the exact experiment specification before seeing revised labels.
    specification = dict(source_sha256=sha(Path(__file__)), primary_lock_sha256=sha(OUT/"models/lock.json"),
                         candidate_plan_sha256=sha(PLAN_FILE), feature_sha256=previous["feature_sha256"],
                         label_policy=("project archived 576-trial mean cubeless probabilities once; "
                                       "retain original cubeful equity and branches" if target == "pooled" else
                                       "replay both rollout policies with the bounded native engine"),
                         selection="Select within and across families by validation vig RMSE; score test after lock.")
    plan_path = run/"refit_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_bytes()) != specification:
        raise ValueError("Frozen revised-target experiment specification differs")
    save_json(plan_path, specification)
    for split in ("train", "validation"):
        if target == "pooled":
            pooled_labels(run, split)
        else:
            # Labels are published atomically by the rollout assembler. Verify
            # every expected occurrence instead of fitting an incomplete split.
            rows, labels = [read_rows(run/split/path) for path in ("draw.jsonl", "labels/labels.jsonl")]
            if [r["id"] for r in rows] != [r["id"] for r in labels]:
                raise ValueError("Fresh reference lacks complete draw coverage")
    with threadpool_limits(1):
        lock(run, native_sha=NATIVE_SHA, previous_run=ORIGINAL)
    if target == "pooled":
        pooled_labels(run, "test")
        score_pooled(run, previous)
