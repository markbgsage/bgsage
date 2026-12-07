"""Frozen split training, reconstruction, and held-out scoring for cube vig."""
from __future__ import annotations

import argparse
import gzip
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

from models import select_models
import jump_model

HERE = Path(__file__).resolve().parent
DEFAULT_RUN = HERE.parents[1] / "logs" / "cube_vig"


def sha(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False,
                               default=lambda x: x.item() if isinstance(x, np.generic)
                               else x.tolist()), encoding="utf-8")


def load(run):
    rows = [json.loads(line) for line in (run / "dataset.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    manifest = json.loads((run / "dataset_manifest.json").read_text())
    assert sha(run / "dataset.jsonl") == manifest["sha256"]
    with np.load(run / "features.npz", allow_pickle=False) as z:
        f = {k: z[k] for k in z.files}
    if "row_ids" in f:
        assert f["row_ids"].tolist() == [r["id"] for r in rows]
    cl = f["cubeless"]
    assert len(rows) == len(cl)
    for name in ("small", "board_inputs", "cubeless", "dead", "live", "baseline", "hard_lower", "hard_upper"):
        assert np.isfinite(f[name]).all(), name
    assert np.all(f["hard_lower"] <= f["hard_upper"] + 1e-6)
    counts = Counter((r["split"], r["root_id"]) for r in rows)
    w = np.array([1 / counts[r["split"], r["root_id"]] for r in rows])
    vig = np.array([r["target_cf"] - r["target_cl"] for r in rows])
    assert np.isfinite(vig).all()
    return rows, f, cl + vig, w


def subset(rows, f, mask):
    ix = np.flatnonzero(mask)
    return ([rows[i] for i in ix],
            {k: np.asarray(v)[ix] for k, v in f.items()
             if np.asarray(v).ndim and len(v) == len(rows)})


def fit(run):
    rows, f, y, w = load(run)
    develop = np.array([r["split"] in ("train", "validation") for r in rows])
    rows, f = subset(rows, f, develop)
    w, y = w[develop], y[develop]
    train = np.array([r["split"] == "train" for r in rows])
    valid = ~train
    with threadpool_limits(limits=3):
        models, choices = select_models(rows, f, y, train, valid, w)
        _, choices["jump"], jump_state = jump_model.fit_predict(rows, f, y, train, valid, w)
    with (run / "models.pkl").open("wb") as fh:
        pickle.dump(models, fh, protocol=5)
    dump(run / "jump.json", jump_state)
    freeze = {name: sha(run / name) for name in ("dataset.jsonl", "features.npz", "models.pkl", "jump.json")}
    dump(run / "fit.json", {"artifacts": freeze, "choices": choices})
    print("Model selection complete.", flush=True)


def summary(a, w):
    return float(np.average(a, weights=w))


def metrics(cf, y, ref_cf, w):
    error = cf - y
    return {"vig_rmse": np.sqrt(summary(error ** 2, w)), "vig_mae": summary(abs(error), w),
            "vig_bias": summary(error, w), "cf_rmse": np.sqrt(summary((cf - ref_cf) ** 2, w))}


def paired_ci(base, pred, y, w, clusters, seed=9001):
    # Paired resampling of whole lineage clusters. Keep all sibling outcomes
    # and the original per-root weights in each sampled unit.
    ids, inv = np.unique(clusters, return_inverse=True)
    if len(ids) < 2:
        return None
    stats = np.stack([np.bincount(inv, weights=a) for a in (
        w, w * (base - y) ** 2, w * (pred - y) ** 2)], axis=1)
    rng = np.random.default_rng(seed)
    ix = rng.integers(len(ids), size=(3000, len(ids)))
    totals = stats[ix].sum(axis=1)
    delta = np.sqrt(totals[:, 2] / totals[:, 0]) - np.sqrt(totals[:, 1] / totals[:, 0])
    return np.quantile(delta, [.025, .975]).tolist()


def score(run):
    fit_record = json.loads((run / "fit.json").read_text())
    freeze = fit_record["artifacts"]
    for name, digest in freeze.items():
        assert sha(run / name) == digest, name
    rows, f, y, w = load(run)
    test = np.array([r["split"] == "test" for r in rows])
    rows, f = subset(rows, f, test)
    y, w = y[test], w[test]
    with (run / "models.pkl").open("rb") as fh:
        models = pickle.load(fh)
    with threadpool_limits(limits=3):
        predictions = {"janowski": f["baseline"],
                       "learned_life": models["learned_life"].predict(rows, f),
                       "jump": jump_model.predict(rows, f, json.loads((run / "jump.json").read_text())),
                       "board_net": models["board_net"].predict(rows, f),
                       "analogue": models["analogue"].predict(rows, f)}
    predictions["guard_only"] = np.clip(f["baseline"], f["hard_lower"], f["hard_upper"])
    constant = fit_record["choices"]["jump"]["constant_ablation_state"]
    predictions["constant_jump"] = jump_model.predict(rows, f, constant)
    conditioned = fit_record["choices"]["jump"]["conditioned_ablation_state"]
    predictions["conditioned_jump"] = jump_model.predict(rows, f, conditioned)
    predictions["janowski_response"] = jump_model.native_response(rows, f)
    ref_cf = np.array([r["target_cf"] for r in rows])
    ref_vig = y - f["cubeless"]
    clusters = np.array([r.get("cluster", r["group"]) for r in rows])
    root_ids = np.array([r["root_id"] for r in rows])
    away = np.array([r["away1"] for r in rows])
    plans = np.asarray(f.get("plan_name", f["plan"])).astype(str)
    source = np.array([r["source"] for r in rows])
    owners = np.array([r["owner"] for r in rows])
    timing = np.array([r["perspective"] for r in rows])
    kind = np.array([r["kind"] for r in rows])
    live = abs(f["hard_upper"] - f["hard_lower"]) > 1e-7
    groups = {"all": np.ones(len(rows), bool), "unlimited": away == 0, "match": away > 0,
              "active": live, "dead_or_terminal": ~live, "race": f["race"].astype(bool),
              "contact": ~f["race"].astype(bool)}
    special = np.array([s.startswith("special/") for s in source])
    groups.update(broad=~special, specialist=special,
                  standard_unlimited=(source == "standard"),
                  unlimited_active=(away == 0) & live, match_active=(away > 0) & live)
    # This diagnostic retains the primary weights and unchanged estimates.
    # Use payout limits independent of 1P CL to flag large reference excursions.
    groups["reference_inside_payout_0.01"] = ((ref_cf >= f["absolute_lower"] - .01)
                                               & (ref_cf <= f["absolute_upper"] + .01))
    cert = run / "certified_checker_ids.txt.gz"
    if cert.exists():
        with gzip.open(cert, "rt", encoding="utf-8") as stream:
            ids = {line.strip() for line in stream}
        groups["verified_all_batches_checker"] = np.array([r["id"] in ids for r in rows])
    for label, values in (("source", source), ("plan", plans), ("owner", owners),
                          ("timing", timing), ("kind", kind)):
        for v in sorted(set(values)):
            groups[label + "/" + v] = values == v
    for m, mask in (("unlimited", away == 0), ("match", away > 0)):
        for v in sorted(set(owners)):
            groups[m + "/" + v] = mask & (owners == v)
    probs = f["probs"]
    for lo in (0., .2, .4, .6, .8):
        groups[f"win/{lo:.1f}"] = (probs[:, 0] >= lo) & (probs[:, 0] < (lo + .2 if lo < .8 else 1.00001))
    scores = {}
    for name, mask in groups.items():
        if not np.any(mask):
            continue
        ww = w[mask]
        # Compare additive estimates with unmodified rollout labels. Envelope
        # exits here can reflect 1P probability error or a genuine model limit.
        lower = np.minimum(f["dead"], f["live"])
        upper = np.maximum(f["dead"], f["live"])
        out = {"rows": int(mask.sum()), "roots": len(set(root_ids[mask])),
               "clusters": len(set(clusters[mask])), "weight": ww.sum(),
               "mean_vig": summary(ref_vig[mask], ww), "mean_abs_vig": summary(abs(ref_vig[mask]), ww),
               "outside_1p_envelope": summary(((y < lower - 1e-6) | (y > upper + 1e-6))[mask], ww),
               "models": {}}
        if "oracle_dead" in f and "oracle_live" in f:
            lo = np.minimum(f["oracle_dead"], f["oracle_live"])
            hi = np.maximum(f["oracle_dead"], f["oracle_live"])
            ok = mask & np.isfinite(lo) & np.isfinite(hi)
            if np.any(ok):
                out["outside_rollout_envelope"] = summary(((ref_cf < lo - .001) | (ref_cf > hi + .001))[ok], w[ok])
        out["outside_payout_0.01"] = summary(((ref_cf < f["absolute_lower"] - .01)
                                           | (ref_cf > f["absolute_upper"] + .01))[mask], ww)
        oracle_guard = np.clip(y, f["hard_lower"], f["hard_upper"])
        out["guard_floor_vig_rmse"] = np.sqrt(summary((oracle_guard[mask] - y[mask]) ** 2, ww))
        for model, pred in predictions.items():
            assert np.isfinite(pred).all(), model
            lower_violation = pred < f["hard_lower"] - 2e-5
            upper_violation = pred > f["hard_upper"] + 2e-5
            out["models"][model] = metrics(pred[mask], y[mask], ref_cf[mask], ww)
            out["models"][model]["guard_violations"] = int(((lower_violation | upper_violation) & mask).sum())
            if model != "janowski":
                assert out["models"][model]["guard_violations"] == 0, (model,name)
            if model != "janowski" and name in ("all", "match", "unlimited", "active", "standard_unlimited", "broad", "specialist", "unlimited_active", "match_active"):
                out["models"][model]["paired_rmse_delta_ci95"] = paired_ci(
                    f["baseline"][mask], pred[mask], y[mask], ww, clusters[mask])
        scores[name] = out
    # This ablation isolates the value of conditioning jump volatility beyond
    # selecting the best constant-volatility version on validation.
    scores["all"]["jump_minus_constant_ci95"] = paired_ci(
        predictions["constant_jump"], predictions["jump"], y, w, clusters)
    scores["all"]["conditioned_minus_constant_ci95"] = paired_ci(
        predictions["constant_jump"], predictions["conditioned_jump"], y, w, clusters)
    scores["all"]["board_net_minus_learned_life_ci95"] = paired_ci(
        predictions["learned_life"], predictions["board_net"], y, w, clusters)
    dump(run / "scores.json", scores)
    with (run / "test_predictions.jsonl").open("w", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            item = {"id": row["id"], "root_id": row["root_id"], "weight": w[i], "rollout_vig": ref_vig[i],
                    "one_ply_cubeless": f["cubeless"][i], "rollout_cf": ref_cf[i],
                    "vig": {m: float(v[i] - f["cubeless"][i]) for m, v in predictions.items()}}
            fh.write(json.dumps(item, default=float, allow_nan=False) + "\n")
    print(json.dumps(scores["all"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "score"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    (fit if args.command == "fit" else score)(args.run)

