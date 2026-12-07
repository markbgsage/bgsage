"""Apply frozen archive models to canonical pre-roll branches and fit a population calibration."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import DEFAULT_RUN, dump, sha
from features import SMALL_NAMES
from population_model_inputs import aggregate, read_rows


def archive_heads(inputs, historical_run):
    """Predict no-double and accepted-double at the applicable cube stake."""
    fit_path = historical_run / "models.pkl"
    expected = json.loads((historical_run / "fit.json").read_bytes())["artifacts"]["models.pkl"]
    if sha(fit_path) != expected:
        raise ValueError("Archived model checksum differs from the recorded fit")
    with fit_path.open("rb") as stream:
        fits = pickle.load(stream)
    return branch_heads(inputs, fits)


def branch_heads(inputs, fits):
    """Only the supplied frozen estimators are needed at inference."""
    heads = {}
    for branch in ("nd", "take"):
        taken = branch == "take"
        dead = inputs["bounded_take_dead" if taken else "bounded_dead"]
        span = inputs["bounded_take_live" if taken else "bounded_live"] - dead
        lo = inputs["take_lo" if taken else "lo"]
        hi = inputs["take_hi" if taken else "hi"]
        small = inputs["small"].copy()
        if taken:
            for field, value in (("centered", 0), ("player_owns", 0), ("opponent_owns", 1),
                                 ("centered_jacoby", 0), ("dead", dead), ("live", dead + span),
                                 ("live_minus_dead", span)):
                small[:, SMALL_NAMES.index(field)] = value
            small[:, SMALL_NAMES.index("log2_cube")] += 1
        base = dead + inputs["cube_x"] * span
        f = dict(small=small, baseline=base, board_inputs=inputs["board_inputs"],
                 hard_lower=lo, hard_upper=hi)
        heads["base_" + branch] = np.clip(base, lo, hi)
        if "learned_life" in fits:
            x = np.clip(fits["learned_life"].model.predict(small), 0., 1.)
            heads["life_" + branch] = np.clip(dead + x * span, lo, hi)
            heads["life_index_" + branch] = x
        if "board_net" in fits:
            heads["net_" + branch] = fits["board_net"].predict(None, f)
    return heads


def prediction(inputs, heads, method, alpha):
    nd = heads["base_nd"] + alpha * (heads[method + "_nd"] - heads["base_nd"])
    take = heads["base_take"] + alpha * (heads[method + "_take"] - heads["base_take"])
    cf = aggregate(nd, take, inputs["can_offer"], inputs["beaver"])
    return dict(cf=cf, vig=cf-inputs["cl"], nd=nd, dt=2*take)


def fit(rows, labels, inputs, heads):
    # Only training IDs have responses here. Each realized turn has weight one.
    target = {r["id"]: r["target_vig"] for r in labels if r["split"] == "train"}
    ids = [i for i,r in enumerate(rows) if r["split"] == "train"]
    if set(target) != {rows[i]["id"] for i in ids}:
        raise ValueError("Incomplete training references")
    y = np.array([target[rows[i]["id"]] for i in ids])
    settings = {}
    for method in ("life", "net"):
        grid = np.linspace(0., 1., 201)
        errors = [np.mean((prediction(inputs, heads, method, a)["vig"][ids] - y)**2) for a in grid]
        settings[method] = float(grid[np.argmin(errors)])
    return settings


def run(args):
    out = args.run / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.run / "draw.jsonl")
    feature_path = args.run / "models" / "features.npz"
    with np.load(feature_path, allow_pickle=False) as z:
        inputs = dict(z)
    if inputs["row_ids"].tolist() != [r["id"] for r in rows]:
        raise ValueError("Feature and draw orders differ")
    with threadpool_limits(1):
        import torch
        torch.set_num_threads(1)
        heads = archive_heads(inputs, args.archive)
    if args.prepare_only:
        print("Verified frozen branch predictors for", len(rows), "unlabelled positions")
        return
    labels = read_rows(args.run / "labels" / "labels.jsonl")
    alphas = fit(rows, labels, inputs, heads)
    predictions = {"transfer_" + m:prediction(inputs, heads, m, a) for m,a in alphas.items()}
    valid = {r["id"]:r["target_vig"] for r in labels if r["split"] == "validation"}
    ids = [i for i,r in enumerate(rows) if r["split"] == "validation"]
    if set(valid) != {rows[i]["id"] for i in ids}:
        raise ValueError("Incomplete validation references")
    y = np.array([valid[rows[i]["id"]] for i in ids])
    validation = {k:float(np.sqrt(np.mean((p["vig"][ids]-y)**2))) for k,p in predictions.items()}
    dump(out/"fit.json", dict(archive_sha256=sha(args.archive/"models.pkl"), features_sha256=sha(feature_path),
         alphas=alphas, validation_rmse=validation, validation_choice=min(validation,key=validation.get),
         formula="Blend each bounded ND and take value with bounded Janowski, then apply the legal cube decision.",
         alpha_grid="0 to 1 inclusive by .005, fitted on training occurrences"))
    with (out/"predictions.jsonl").open("w",encoding="utf-8",newline="\n") as stream:
        for i,r in enumerate(rows):
            line = dict(id=r["id"], split=r["split"], group=r["group"], cubeless=float(inputs["cl"][i]),
                        models={k:{v:float(a[i]) for v,a in p.items()} for k,p in predictions.items()})
            stream.write(json.dumps(line,allow_nan=False)+"\n")
    print(alphas, validation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN.parent/"cube_vig_population_preroll")
    parser.add_argument("--archive",type=Path,default=DEFAULT_RUN)
    parser.add_argument("--prepare-only",action="store_true")
    run(parser.parse_args())
