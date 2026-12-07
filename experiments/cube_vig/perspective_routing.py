"""Measure cube timing and a change of neural-network route on the same checker endpoints."""
import numpy as np

from benchmark import DEFAULT_RUN, dump, load, metrics, paired_ci
from features import BgBotAnalyzer, OWNERS, native
from perspective_timing import counterfactual


def study(run):
    rows, f, target, w = load(run)
    ids = [i for i,r in enumerate(rows) if r["split"]=="test" and r["kind"]=="checker" and r["away1"]==0]
    strategy = BgBotAnalyzer(eval_level="1ply",cubeful=False)._analyzer._strategy_1ply
    predictions = {name:[] for name in ("parent_nd", "parent_opt", "endpoint_nd", "endpoint_opt")}
    endpoint_cl, rerouted = [], []
    for i in ids:
        r = rows[i]
        b = r["board"]
        p = strategy.evaluate_board(b,b)["probs"]
        x = f["cube_x"][i]
        nd = native.cl2cf_money(p,OWNERS[r["owner"]],x,r["jacoby"] and r["owner"]=="centered")
        ep = counterfactual(r,p,x,nd)
        original = counterfactual(r,f["probs"][i],x,f["baseline"][i])
        predictions["endpoint_opt"].append(ep["next_roller_optimal"])
        predictions["endpoint_nd"].append(nd)
        predictions["parent_opt"].append(original["next_roller_optimal"])
        predictions["parent_nd"].append(original["raw"])
        endpoint_cl.append(2*p[0]-1 + p[1]+p[2]-p[3]-p[4])
        rerouted.append(np.max(np.abs(np.asarray(p)-f["probs"][i]))>1.e-6)
    predictions = {k:np.array(v) for k,v in predictions.items()}
    own_cl = f["cubeless"][ids]
    endpoint_cl = np.array(endpoint_cl)
    w=w[ids]; y=target[ids]
    cf=np.array([rows[i]["target_cf"] for i in ids])
    source=np.array([rows[i]["source"] for i in ids])
    clusters=np.array([rows[i]["cluster"] for i in ids])
    mask_change=np.array(rerouted)
    groups={"all":np.ones(len(ids),bool),"ordinary":source=="standard","pasko":source=="pasko",
            "specialist":np.char.startswith(source,"special/"),"changed":mask_change}
    out={}
    for group,mask in groups.items():
        out[group]={"rows":int(mask.sum()),"rows_with_probability_change_gt_1e_6":int(mask_change[mask].sum()),
                    "weight_fraction_changed":float(np.average(mask_change[mask],weights=w[mask]))}
        for name,pr in predictions.items():
            cl=endpoint_cl if name.startswith("endpoint") else own_cl
            stats=metrics(pr[mask],y[mask],cf[mask],w[mask])
            stats["vig_rmse_with_own_cl"]=metrics(pr[mask],(y+cl-own_cl)[mask],cf[mask],w[mask])["vig_rmse"]
            out[group][name]=stats
        out[group]["endpoint_vs_parent_opt_cf_rmse_delta_ci95"]=paired_ci(
            predictions["parent_opt"][mask],predictions["endpoint_opt"][mask],cf[mask],w[mask],clusters[mask])
    dump(run/"perspective_routing.json",out)
    for g in out:
        print(g,out[g]["rows"],out[g]["weight_fraction_changed"],
              [(n,round(out[g][n]["vig_rmse_with_own_cl"],6),round(out[g][n]["cf_rmse"],6))
               for n in predictions],out[g]["endpoint_vs_parent_opt_cf_rmse_delta_ci95"])


if __name__=="__main__":
    study(DEFAULT_RUN)
