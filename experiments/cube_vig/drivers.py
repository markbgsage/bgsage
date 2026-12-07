"""Describe the development data, including paired branches on the same board."""
import argparse
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from benchmark import DEFAULT_RUN, load, dump


def study(run):
    rows, f, target, w = load(run)
    train = np.array([r["split"] == "train" for r in rows])
    valid = np.array([r["split"] == "validation" for r in rows])
    vig = target - f["cubeless"]
    names = list(f["small_names"])
    # Ordered, nested groups; no native CL/CF/Janowski output enters this
    # diagnostic. Inputs are added to describe predictive associations.
    blocks = [
        ("win", ["win"]),
        ("gammon_and_bg", ["gammon_win", "bg_win", "gammon_loss", "bg_loss"]),
        ("cube_rights_score_timing", ["centered", "player_owns", "opponent_owns", "log2_cube",
          "away1", "away2", "crawford", "centered_jacoby", "pre_roll"]),
        ("race_pips", ["race", "player_pips", "opponent_pips", "pip_lead"]),
        ("game_plans_structure", [col for col in names if
          any(k in col for k in ("bar", "off", "shots", "back_checker", "backgame_", "containment",
              "snake", "massive", "purerace", "racing", "attacking", "priming", "anchoring"))])]
    driver = {}
    cols = []
    for name, extra in blocks:
        cols.extend(extra)
        x = f["small"][:, [names.index(c) for c in cols]]
        model = HistGradientBoostingRegressor(learning_rate=.08, max_leaf_nodes=23,
            max_iter=140, min_samples_leaf=50, early_stopping=False, random_state=931)
        model.fit(x[train], vig[train], sample_weight=w[train] / w[train].mean())
        err = model.predict(x[valid]) - vig[valid]
        driver[name] = np.sqrt(np.average(err ** 2, weights=w[valid]))
    pairs = defaultdict(dict)
    for i in np.flatnonzero(train):
        r = rows[i]
        if r["kind"] in ("nd", "dt") and not r["away1"]:
            pairs[r["root_id"]][r["kind"]] = i
    same_board = defaultdict(list)
    for pair in pairs.values():
        if len(pair) == 2:
            a, b = pair["nd"], pair["dt"]
            same_board[rows[a]["owner"]].append(vig[a] - vig[b])
    matched = {k: {"n":len(vals), "mean_nd_minus_dt_vig":np.mean(vals),
                   "median_nd_minus_dt_vig":np.median(vals)}
               for k, vals in same_board.items()}
    # Fit x in the units of the objective (no unstable division by the
    # spread per sample). These are descriptive training fits.
    life = {}
    for regime in ("standard", "pasko", "match5", "special"):
        source = np.array([r["source"].split("/")[0] == regime for r in rows])
        for owner in ("player", "centered", "opponent"):
            active = train & source & np.array([r["owner"] == owner for r in rows])
            for plan in ["all", *sorted(set(f["plan_name"]))]:
                mask = active if plan == "all" else active & (f["plan_name"] == plan)
                d = (f["live"] - f["dead"])[mask]
                den = np.dot(w[mask], d ** 2)
                if den < .001 or mask.sum() < 30:
                    continue
                best_x = np.dot(w[mask] * d, (target - f["dead"])[mask]) / den
                life[f"{regime}/{owner}/{plan}"] = {"n":int(mask.sum()), "x":np.clip(best_x, 0., 1.)}
    dump(run / "drivers.json", {"validation_rmse_nested_inputs":driver,
         "unlimited_training_matched_branches":matched,"train_best_x_by_group":life})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=type(DEFAULT_RUN),default=DEFAULT_RUN)
    with threadpool_limits(limits=3):
        study(p.parse_args().run)

