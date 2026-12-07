"""Post-selection rule checks and position-level loss attribution on frozen predictions."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

os.environ.setdefault("BGSAGE_BUILD_DIR",str(Path(__file__).resolve().parents[2]/"build"))
from benchmark import dump, sha
from features import native
from population_compare import package
from population_exact import forced_settlement
from population_inference import winner_cf
from population_model_inputs import build_inputs, read_rows
from population_models import RUN, data, predict
from population_transfer import branch_heads, prediction


def action(owner, nd, dt, beaver):
    if owner=="opponent":
        return "no right to double"
    effective=min(dt,2*dt) if beaver else dt
    if nd>=min(1.,effective):
        return "nd"
    if effective>1:
        return "dp"
    return "beaver" if beaver and dt<0 else "dt"


def forecasts(rows, panel, main):
    selection=json.loads((main/"selection/selection.json").read_bytes())
    names=tuple(selection["validation_rmse"])
    if (panel/"forecasts.json").is_file():
        fore=json.loads((panel/"forecasts.json").read_bytes())
        assert fore["selection_sha256"]==sha(main/"selection/selection.json")
        assert [r["id"] for r in rows]==[r["id"] for r in fore["rows"]]
        saved={name:np.array([r["cf"][name] for r in fore["rows"]]) for name in names}
    else:
        assert panel.resolve()==main.resolve()
        saved={}
        for folder in ("models","transfer","optimal_net"):
            rec=read_rows(panel/folder/"predictions.jsonl")
            assert [r["id"] for r in rows]==[r["id"] for r in rec]
            for name in rec[0]["models"]:
                saved[name]=np.array([r["models"][name]["cf"] for r in rec])
    f=data(panel,panel/"models")[1] if (panel/"models/features.json").exists() else build_inputs(rows)
    heads={}
    for name in names:
        model=package(main,name)
        if model["kind"]=="transfer":
            h=branch_heads(f,{model["archive_key"]:model["model"]})
            v=prediction(f,h,model["method"],model["alpha"])
            nd,dt,cf=v["nd"],v["dt"],v["cf"]
        elif model["kind"]=="optimal_net":
            nd,dt,cf=None,None,winner_cf(model,f)
        else:
            nd,take,cf=predict(model["model"],f)
            dt=2*take
        assert np.allclose(cf,saved[name],rtol=0,atol=2e-6), name
        heads[name]=dict(cf=saved[name],nd=nd,dt=dt)
    return heads,f,selection


def audit(panel,main,with_labels):
    rows=read_rows(panel/"draw.jsonl")
    heads,f,sel=forecasts(rows,panel,main)
    cl=f["cl"]; winner=sel["winner"]
    exact=[forced_settlement(r["board"],r["owner"],r["jacoby"]) for r in rows]
    exact_ids=[i for i,v in enumerate(exact) if v is not None]
    exact_table={rows[i]["id"]:dict(split=rows[i]["split"],owner=rows[i]["owner"],cube=rows[i]["cube_value"],
                                   true=exact[i],estimated_cl=cl[i]) for i in exact_ids}
    def check(name,ids):
        gaps=[heads[name]["cf"][i]-exact[i]["cf"] for i in ids]
        vig_gaps=[heads[name]["cf"][i]-cl[i]-exact[i]["vig"] for i in ids]
        return dict(n=len(ids),cf_nonzero=sum(abs(x)>1e-6 for x in gaps),
                    vig_nonzero=sum(abs(x)>1e-6 for x in vig_gaps),
                    max_abs_cf_error=max(map(abs,gaps),default=0.),
                    max_abs_vig_error=max(map(abs,vig_gaps),default=0.))
    scopes={"all":exact_ids}
    scopes.update({s:[i for i in exact_ids if rows[i]["split"]==s] for s in sorted({r["split"] for r in rows})})
    result=dict(draw_sha256=sha(panel/"draw.jsonl"),selection_sha256=sha(main/"selection/selection.json"),
                n=len(rows),winner=winner,forced_settlements=exact_table,
                guaranteed_settlement_check={scope:{name:check(name,ids) for name in heads} for scope,ids in scopes.items()})
    if with_labels:
        # Review test errors only after model selection and complete fresh labels.
        test=np.array([i for i,r in enumerate(rows) if r["split"]=="test"])
        loc=panel/"labels/labels.jsonl"
        labels={r["id"]:r for r in read_rows(loc)}
        if not all(rows[i]["id"] in labels for i in test):
            raise ValueError("Awaiting complete held-out rollout labels")
        obs={i:labels[rows[i]["id"]] for i in test}
        for i in test:
            if exact[i] is not None:
                exact_table[rows[i]["id"]]["rollout"]={k:obs[i][q] for k,q in
                    (("cl","target_cl"),("cf","target_cf"),("vig","target_vig"),("vig_se","vig_se"))}
        residual={name:h["cf"][test]-cl[test]-[obs[i]["target_vig"] for i in test] for name,h in heads.items()}
        squared={name:x**2 for name,x in residual.items()}
        def position(i):
            r=rows[i]; y=obs[i]
            dead=(2*y["rollout_probs"][0]-1 if r["jacoby"] and r["owner"]=="centered" else y["target_cl"])
            ds=dict(id=r["id"],owner=r["owner"],cube=r["cube_value"],network=r.get("network"),
                    race=bool(f["race"][i]),pips=list(native.pip_counts(r["board"])),forced_settlement=exact[i],
                    has_cube_right=r["owner"]!="opponent",beaver_rule=r["beaver"],
                    label={k:y.get(k) for k in ("target_vig","target_cf","target_cl","vig_se","cf_se","cl_se",
                        "equity_nd","equity_dt","root_action","half_actions","half_vigs","n_batches","n_trials","rollout_probs")},
                    rollout_vig_components=dict(dead_minus_cl=dead-y["target_cl"],nd_minus_dead=y["equity_nd"]-dead,
                                                optimal_minus_nd=y["target_cf"]-y["equity_nd"]),
                    production_cl=cl[i],production_probs=f["probs"][i].tolist(),predictions={})
            for name,h in heads.items():
                v=h["cf"][i]
                z=dict(vig=v-cl[i],cf=v,error=v-cl[i]-y["target_vig"])
                if h["nd"] is not None:
                    nd,dt=h["nd"][i],h["dt"][i]
                    z.update(nd=nd,dt_before_beaver=dt,would_beaver_if_offered=bool(r["beaver"] and dt<0 and r["can_offer"]),
                             optimal_action=action(r["owner"],nd,dt,r["beaver"]))
                ds["predictions"][name]=z
            return ds
        details={}
        for name,a in squared.items():
            order=np.argsort(-a)[:3]
            delta=a-squared["production"]
            worse=np.argsort(-delta)[:3]
            details[name]=dict(top_three_abs_error_ids=[rows[test[j]]["id"] for j in order],
                               top_three_fraction_of_sse=float(a[order].sum()/a.sum()) if a.sum() else 0,
                               largest_excess_sse_vs_production_ids=[rows[test[j]]["id"] for j in worse] if name!="production" else [],
                               largest_three_excess_sse=float(delta[worse].sum()),total_excess_sse=float(delta.sum()))
        err_id={rid for d in details.values() for key in ("top_three_abs_error_ids","largest_excess_sse_vs_production_ids") for rid in d[key]}
        result.update(heldout_occurrences=len(test),labels_sha256=sha(loc),per_model_loss_concentration=details,
                      example_positions={rows[i]["id"]:position(i) for i in test if rows[i]["id"] in err_id})
    dump(panel/"settlement_and_errors.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main",type=Path,default=RUN)
    p.add_argument("--panel",type=Path,default=RUN)
    p.add_argument("--with-labels",action="store_true")
    args=p.parse_args()
    with threadpool_limits(1):
        res=audit(args.panel,args.main,args.with_labels)
    print(len(res["forced_settlements"]),"certified one-turn settlements in",res["n"],"occurrences")
