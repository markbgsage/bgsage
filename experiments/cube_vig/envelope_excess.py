"""Distance from rollout vig to the Janowski dead/live interval per active cube."""
from collections import Counter
import gzip
import json
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import DEFAULT_RUN, dump, load, metrics, paired_ci, subset
from features import build_features

CUTS = (1e-6,.001,.005,.01,.025,.05,.1,.2)


def weighted_quantile(x, w, probabilities):
    order = np.argsort(x)
    cumulative = np.cumsum(w[order])
    return x[order][np.searchsorted(cumulative, probabilities * cumulative[-1])]


def analyze(target, dead, live, w, roots):
    low, high = np.minimum(dead,live), np.maximum(dead,live)
    below, above = low-target, target-high
    gap = np.maximum(0, np.maximum(below,above))
    ans = {"rows":len(gap), "weight":float(w.sum()), "roots":len(np.unique(roots)),
           "max":gap.max(), "oracle_rmse_floor":np.sqrt(np.average(gap**2,weights=w)),
           "mean_gap_all":np.average(gap,weights=w), "thresholds":{}}
    for cut in CUTS:
        out = gap > cut
        mass = w[out].sum()
        result = {"rows":int(out.sum()), "roots":len(np.unique(roots[out])),
                  "share":mass/w.sum(), "above":w[above>cut].sum()/w.sum(),
                  "below":w[below>cut].sum()/w.sum()}
        if mass:
            result["quantiles_50_75_90_95_99"] = weighted_quantile(gap[out],w[out],np.array([.5,.75,.9,.95,.99]))
            result["mean"] = np.average(gap[out],weights=w[out])
            beyond_live = ((live>dead)&(above>cut))|((live<dead)&(below>cut))
            beyond_dead = ((live<dead)&(above>cut))|((live>dead)&(below>cut))
            result["beyond_live_share_all"] = w[beyond_live].sum()/w.sum()
            result["beyond_dead_share_all"] = w[beyond_dead].sum()/w.sum()
        ans["thresholds"][str(cut)] = result
    return ans


def main(run):
    rows,f,_,w = load(run)
    cf = np.array([r["target_cf"] for r in rows])
    cl = np.array([r["target_cl"] for r in rows])
    roots = np.array([r["root_id"] for r in rows])
    split = np.array([r["split"] for r in rows])
    test = split=="test"
    oracle = {}
    for name in ("train","validation","test"):
        mask = split==name
        oracle[name] = analyze(cf[mask],f["oracle_dead"][mask],f["oracle_live"][mask],w[mask],roots[mask])
    rows, f = subset(rows,f,test)
    cf, cl, w, roots = (v[test] for v in (cf,cl,w,roots))
    race = f["race"].astype(bool)
    races = build_features([r for i,r in enumerate(rows) if race[i]],bound_probabilities=True)
    for key in ("dead","live","cubeless","small","hard_lower","hard_upper","baseline"):
        f[key][race] = races[key]
    # Comparing vig requires using each evaluation's own cubeless base.
    # With rollout inputs the same rollout CL cancels on both sides.
    vig = cf-cl
    lower = np.minimum(f["oracle_dead"],f["oracle_live"])
    upper = np.maximum(f["oracle_dead"],f["oracle_live"])
    out = np.maximum(0.,np.maximum(lower-cf,cf-upper))
    one_p = analyze(vig,f["dead"]-f["cubeless"],f["live"]-f["cubeless"],w,roots)
    owner = np.array([r["owner"] for r in rows])
    away = np.array([r["away1"] for r in rows])
    source = np.array([r["source"] for r in rows])
    kind = np.array([r["kind"] for r in rows])
    with gzip.open(run/"certified_checker_ids.txt.gz", "rt", encoding="utf-8") as stream:
        certified = set(x.strip() for x in stream)
    certified = np.array([r["id"] in certified for r in rows])
    legal = (cf >= f["absolute_lower"] - 1e-6) & (cf <= f["absolute_upper"] + 1e-6)
    active = f["hard_upper"]-f["hard_lower"]>1e-6
    groups = {"race":race,"contact":~race,"inside_physical_payout":legal,
              "certified":certified,"certified_and_inside_payout":certified & legal,
              "unlimited":away==0,"match":away>0}
    for field, values in (("owner",owner),("source",source),("kind",kind)):
        for value in set(values):
            groups[f"{field}/{value}"] = values==value
    for mode,mask in (("unlimited",away==0),("active_match",(away>0)&active)):
        for label in set(owner):
            groups[f"{mode}/{label}"] = mask & (owner==label)
    by_group = {name:analyze(cf[m], f["oracle_dead"][m], f["oracle_live"][m],w[m],roots[m])
                for name,m in sorted(groups.items()) if m.any()}
    biggest, seen = [], set()
    for i in np.argsort(-out):
        root = roots[i]
        if root in seen:
            continue
        r = rows[i]
        biggest.append({"id":r["id"],"root":root,"owner":r["owner"],"board":r["board"],
                        "kind":r["kind"],"source":r["source"],"cube_value":r["cube_value"],
                        "away":[r["away1"],r["away2"]],"rollout_cf":cf[i],"rollout_cl":cl[i],
                        "vig":vig[i],"vig_lower":lower[i]-cl[i],"vig_upper":upper[i]-cl[i],
                        "gap":out[i],"certified":certified[i],"inside_payout":legal[i]})
        seen.add(root)
        if len(biggest)==10:break
    # Hold one predictor fixed to isolate the effect of the Janowski range in practice.
    with (run/"models.pkl").open("rb") as stream:
        model = pickle.load(stream)["board_net"]
    direct = model.predict(rows, f)
    clipped = np.clip(direct, np.minimum(f["dead"],f["live"]), np.maximum(f["dead"],f["live"]))
    clipped = np.clip(clipped,f["hard_lower"],f["hard_upper"])
    y = f["cubeless"]+vig
    control = {}
    for k,m in {"all":np.ones(len(rows),bool),"material_oracle_gap":out>.005,
                "other":out<=.005,"centered":owner=="centered"}.items():
        control[k] = {"free":metrics(direct[m],y[m],cf[m],w[m]),
                      "restricted":metrics(clipped[m],y[m],cf[m],w[m])}
    clusters = np.array([r["cluster"] for r in rows])
    control["restricted_minus_free_rmse_ci95"] = paired_ci(direct,clipped,y,w,clusters)
    result = {"rollout_endpoints":oracle,"one_ply_vig_interval":one_p,"test_by_group":by_group,
              "examples_one_per_root":biggest,"board_net_interval_control":control}
    dump(run/"envelope_excess.json",result)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main(DEFAULT_RUN)

