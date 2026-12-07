"""Compare forced no-double and optimal immediate cube response at identical 1P probabilities.

The research panel contains legacy unlimited post-move checker outcomes.
Run from any directory: python perspective_timing.py
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

from benchmark import DEFAULT_RUN, dump, load, metrics, paired_ci, sha, summary
from features import native, OWNERS

CARDS = {
    "heldout_massive": "special/massive backgame/9a4d162d2f19dd7c1e7f6a08572b1cfc/checker/f1afe96772d4d2ee",
    "training_snake": "special/snake/5b0f0231de90bf7b6058751808fe1eba/checker/a64ddda716662b4d",
}
FLIP = {"centered": "centered", "player": "opponent", "opponent": "player"}


def roller_action(p, owner, row, x):
    """Roller-perspective branch values in units of the current cube."""
    # The native primitive takes no beaver argument. Its DT is the *unbeavered*
    # forced take. Apply the identical optional beaver decision as production.
    cd = native.cube_decision_1ply(p, row["cube_value"], OWNERS[owner], x,
                                  jacoby=row["jacoby"])
    nd, dt, dp = float(cd.equity_nd), float(cd.equity_dt), float(cd.equity_dp)
    beaver = row["beaver"] and dt < 0.
    effective_take = 2*dt if beaver else dt
    option = min(effective_take, dp)
    if owner == "opponent" or option <= nd:
        return nd, nd, "no_double", dt, dp
    if dp < effective_take:
        return nd, option, "double_pass", dt, dp
    return nd, option, "double_beaver" if beaver else "double_take", dt, dp


def counterfactual(row, p, x, baseline):
    # Do not reroute the network after flipping. The retained post-move
    # probabilities must be identical inputs to both sides of this comparison.
    inv = native.invert_probs_py(p)
    owner = row["owner"]
    next_nd, next_opt, action, dt, dp = roller_action(inv, FLIP[owner], row, x)
    own_nd, own_opt, own_action, _, _ = roller_action(p, owner, row, x)
    assert abs(next_nd + baseline) < 2e-6 and abs(own_nd - baseline) < 2e-6
    # Use the raw baseline on unchanged states, avoiding an artificial
    # one-float-roundoff perturbation on every forced no-double.
    return {
        "raw": baseline, "next_roller_optimal": baseline - (next_opt - next_nd),
        "fictitious_mover_option": baseline + (own_opt - own_nd), "action": action,
        "fictitious_action": own_action, "next_roller_no_double": next_nd,
        "next_roller_double_take_before_beaver": dt, "next_roller_double_pass": dp,
        "flip_error": abs(next_nd + baseline),
    }


def score(run=DEFAULT_RUN):
    rows, f, y, w = load(run)
    chosen = [i for i, r in enumerate(rows) if r["kind"] == "checker" and r["away1"] == 0
              and (r["split"] == "test" or r["id"] in CARDS.values())]
    cf = {i:counterfactual(rows[i], f["probs"][i], f["cube_x"][i], f["baseline"][i])
          for i in chosen}
    test = np.array([i for i in chosen if rows[i]["split"] == "test"])
    source = np.array([rows[i]["source"] for i in test])
    own = np.array([rows[i]["owner"] for i in test])
    action = np.array([cf[i]["action"] for i in test])
    clusters = np.array([rows[i]["cluster"] for i in test])
    ref = np.array([rows[i]["target_cf"] for i in test])
    masks = {"all": np.ones(len(test), bool), "standard_unlimited": source == "standard",
             "pasko": source == "pasko", "specialists": np.char.startswith(source,"special/"),
             "any_legal_offer": own != "player", "opponent_doubles": action != "no_double",
             "centered": own == "centered", "mover_owns": own == "player", "opponent_owns": own == "opponent"}
    names = ("raw","next_roller_optimal","fictitious_mover_option")
    predictions = {k:np.array([cf[i][k] for i in test]) for k in names}
    groups = {}
    for name, mask in masks.items():
        idx = test[mask]
        if not len(idx):
            continue
        ww = w[idx]
        event = action[mask]
        raw = predictions["raw"][mask]
        entry = dict(rows=len(idx), roots=len({rows[i]["root_id"] for i in idx}),
                     clusters=len(set(clusters[mask])), root_weight=ww.sum(),
                     action_frequency={key:summary(event == key, ww) for key in
                                       ("no_double","double_pass","double_take","double_beaver")},
                     raw_action_counts=dict(Counter(event.tolist())), models={})
        for model in names:
            pred = predictions[model][mask]
            result = metrics(pred, y[idx], ref[mask], ww)
            result["mean_change_from_raw"] = summary(pred - raw, ww)
            if model != "raw":
                result["vig_rmse_delta"] = result["vig_rmse"]-entry["models"]["raw"]["vig_rmse"]
                result["cf_rmse_delta"] = result["cf_rmse"]-entry["models"]["raw"]["cf_rmse"]
                result["vig_rmse_delta_ci95"] = paired_ci(raw,pred,y[idx],ww,clusters[mask])
                result["cf_rmse_delta_ci95"] = paired_ci(raw,pred,ref[mask],ww,clusters[mask])
            entry["models"][model] = result
        groups[name] = entry
    cards = {}
    for label, key in CARDS.items():
        i = next(i for i in chosen if rows[i]["id"] == key)
        r = rows[i]
        cards[label] = dict(id=key, split=r["split"], cube=r["cube_value"], owner=r["owner"],
                            p=f["probs"][i], x=f["cube_x"][i],
                            one_ply_cl=f["cubeless"][i], rollout_vig=r["target_cf"]-r["target_cl"],
                            rollout_cf=r["target_cf"], rollout_cl=r["target_cl"], equity=cf[i],
                            vig={k:cf[i][k]-f["cubeless"][i] for k in names})
        p = r["rollout_probs"]
        nd = native.cl2cf_money(p, OWNERS[r["owner"]], f["cube_x"][i], jacoby_active=True)
        cards[label]["rollout_probability_check"] = counterfactual(r, p, f["cube_x"][i], nd)
    return {"panel":"held-out unlimited checker rows with exact shared production 1P probabilities",
            "cf_unit":"current-cube units, mover perspective", "response":"both alternatives use native ND/DT/DP with beaver",
            "controls":"fictitious_mover_option incorrectly gives mover a second immediate opportunity after checker play",
            "time":"post-move before opponent's cube decision; all results use raw 1P inputs and no final guard",
            "dataset_sha256":sha(run/"dataset.jsonl"), "features_sha256":sha(run/"features.npz"),
            "max_flip_error":max(v["flip_error"] for v in cf.values()),
            "groups":groups,"prior_examples":cards}


if __name__ == "__main__":
    result = score()
    dump(DEFAULT_RUN / "perspective_timing.json", result)
    for k in ("all","standard_unlimited","specialists","pasko"):
        z=result["groups"][k]
        print(k,z["rows"],z["action_frequency"],z["models"]["raw"],z["models"]["next_roller_optimal"])
    for k,e in result["prior_examples"].items():
        print(k,e["equity"]["action"],e["vig"],e["rollout_vig"])
