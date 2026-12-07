"""Fit Janowski cube-life constants using the production evaluator's network routes."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import DEFAULT_RUN, dump, load, metrics, paired_ci, sha, subset
from constant_index import fit_index
from features import build_features


def training_constants(rows, f, labels, target, w, eligible):
    def fit(mask):
        args = (f["dead"], f["live"], target, w, f["hard_lower"], f["hard_upper"])
        result = fit_index(*(a[mask] for a in args))
        result["parent_decisions"] = len({row["root_id"] for row, take in zip(rows, mask) if take})
        return result

    return {
        "pooled": fit(eligible),
        **{
            field: {str(name): fit(eligible & (labels[field] == name))
                    for name in np.unique(labels[field][eligible])}
            for field in ("network", "route_name")
        },
    }


def contact_prediction(f, labels, constants, field):
    # Contact-to-race transitions already use native pip-count life on the endpoint.
    pred = f["baseline"].copy()
    contact = (labels["route"] > 0) & ~f["race"].astype(bool)
    if field == "pooled":
        index = constants["pooled"]["x"]
    else:
        index = np.array([constants[field][str(name)]["x"] for name in labels[field][contact]])
    pred[contact] = f["dead"][contact] + index * (f["live"][contact] - f["dead"][contact])
    return np.clip(pred, f["hard_lower"], f["hard_upper"])


def correct_race_inputs(rows, f):
    race = f["race"].astype(bool)
    if race.any():
        corrected = build_features([r for r, take in zip(rows, race) if take], bound_probabilities=True)
        for key in ("cubeless", "dead", "live", "hard_lower", "hard_upper", "small", "baseline"):
            f[key][race] = corrected[key]
    return race


def predict_positions(path, run):
    from network_routes import build_routes

    with path.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        return
    constants = json.loads((run / "network_life_fit.json").read_text())["constants"]
    f = build_features(rows)
    correct_race_inputs(rows, f)
    labels = build_routes(rows)
    predictions = contact_prediction(f, labels, constants, "network")
    for row, network, cl, cf in zip(rows, labels["network"], f["cubeless"], predictions):
        print(json.dumps({"id": row["id"], "network": str(network),
                          "cubeless": float(cl), "vig": float(cf - cl), "cubeful": float(cf)}))


def study(run):
    frozen = json.loads((run / "fit.json").read_text())["artifacts"]
    for name in ("features.npz", "models.pkl"):
        if sha(run / name) != frozen[name]:
            raise ValueError(f"Frozen archive has changed: {name}")
    rows, f, target, w = load(run)
    with np.load(run / "network_routes.npz") as z:
        if not np.array_equal(z["row_ids"], f["row_ids"]):
            raise ValueError("Routed rows differ from the frozen feature archive")
        labels = {key: z[key] for key in ("route", "route_name", "network")}
    audit = json.loads((run / "network_routes.json").read_text())
    if audit["routes_sha256"] != sha(run / "network_routes.npz") or audit["features_sha256"] != frozen["features.npz"]:
        raise ValueError("Routing audit does not match the frozen experiment")
    split = np.array([r["split"] for r in rows])
    train = split == "train"
    eligible = (labels["route"] > 0) & ~f["race"].astype(bool)
    constants = training_constants(rows, f, labels, target, w, train & eligible)
    fit_path = run / "network_life_fit.json"
    dump(fit_path, {"frozen_features": frozen["features.npz"],
                    "routing_sha256": sha(run / "network_routes.npz"),
                    "fit_split": "train", "constants": constants})
    # Score using the serialized train-only fit. Race inputs follow the benchmark's
    # board-valid probability correction. Contact inputs match the frozen features.
    constants = json.loads(fit_path.read_text())["constants"]
    with (run / "models.pkl").open("rb") as stream:
        prior_models = pickle.load(stream)
    scores = {}
    for part in ("validation", "test"):
        keep = split == part
        part_rows, pf = subset(rows, f, keep)
        pw = w[keep]
        part_labels = {key: values[keep] for key, values in labels.items()}
        race = correct_race_inputs(part_rows, pf)
        ref_cf = np.array([r["target_cf"] for r in part_rows])
        vig = ref_cf - np.array([r["target_cl"] for r in part_rows])
        expected = pf["cubeless"] + vig
        preds = {
            "current": pf["baseline"],
            "current_with_guards": np.clip(pf["baseline"], pf["hard_lower"], pf["hard_upper"]),
            **{field: contact_prediction(pf, part_labels, constants, field)
               for field in ("pooled", "network", "route_name")},
            **{name: prior_models[name].predict(part_rows, pf) for name in ("learned_life", "board_net")},
        }
        if not np.array_equal(preds["network"][race], preds["current_with_guards"][race]):
            raise AssertionError("Network constants changed the race calculation")
        if not np.all((preds["network"] >= pf["hard_lower"]) & (preds["network"] <= pf["hard_upper"])):
            raise AssertionError("Network estimate outside hard equity bounds")
        sources = np.array([r["source"] for r in part_rows])
        groups = {"all": np.ones(len(part_rows), bool), "race": race, "contact": ~race,
                  "specialist": np.array([s.startswith("special/") for s in sources])}
        groups.update({str(s): sources == s for s in np.unique(sources)})
        groups.update({"network/" + str(n): part_labels["network"] == n
                       for n in np.unique(part_labels["network"])})
        scores[part] = {
            group: {"rows": int(mask.sum()), "weight": float(pw[mask].sum()),
                    **{name: metrics(pred[mask], expected[mask], ref_cf[mask], pw[mask])
                       for name, pred in preds.items()}}
            for group, mask in groups.items() if mask.any()
        }
        clusters = np.array([r["cluster"] for r in part_rows])
        scores[part]["all"]["rmse_improvement_over_control_ci95"] = {
            name: paired_ci(preds["network"], preds[name], expected, pw, clusters)
            for name in ("current", "current_with_guards", "pooled")
        }
        # Replay the literal production race evaluation for comparison with the
        # original raw-input archive, including its impossible backgammon outputs.
        raw_cl = f["cubeless"][keep]
        raw_vig_pred = preds["network"] - pf["cubeless"]
        raw_vig_pred[race] = f["baseline"][keep][race] - raw_cl[race]
        scores[part]["all"]["original_raw_race_control"] = metrics(
            raw_cl + raw_vig_pred, raw_cl + vig, ref_cf, pw)
        scores[part]["all"]["max_race_difference_from_native_cf"] = float(
            np.max(np.abs(preds["network"][race] - pf["baseline"][race])))
    dump(run / "network_life_scores.json", scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--positions", type=Path, help="Predict new JSONL positions with the frozen constants")
    args = parser.parse_args()
    with threadpool_limits(limits=3):
        if args.positions:
            predict_positions(args.positions, args.run)
        else:
            study(args.run)
