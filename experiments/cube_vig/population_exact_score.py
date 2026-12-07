"""Apply the same analytical one-turn settlement rule to every frozen candidate."""
import argparse
import json
from pathlib import Path

import numpy as np

from population_compare import RUN, forecasts, ordered_labels, paired_interval, rms
from population_exact import forced_settlement
from population_inference import FLIP_OWNER, evaluate, native
from population_model_inputs import read_rows
from benchmark import dump, sha


def original(panel, main):
    rows=read_rows(panel/"draw.jsonl")
    if panel.resolve()==main.resolve():
        all_models,hashes=forecasts(main,rows)
        use=np.array([r["split"]=="test" for r in rows])
        as_test=[r for r in rows if r["split"]=="test"]
        with np.load(main/"models"/"features.npz",allow_pickle=False) as f:
            cl=f["cl"][use]
        return as_test,cl,{name:model["cf"][use] for name,model in all_models.items()},hashes
    forecast=json.loads((panel/"forecasts.json").read_bytes())
    saved=forecast["rows"]
    assert [r["id"] for r in rows]==[r["id"] for r in saved]
    return (rows,np.array([r["cl"] for r in saved]),
            {name:np.array([r["cf"][name] for r in saved]) for name in saved[0]["cf"]},
            {"forecasts":sha(panel/"forecasts.json")})


def freeze(panel, main):
    rows,_,_,hashes=original(panel,main)
    exact={}
    for r in rows:
        result=forced_settlement(r["board"],r["owner"],r["jacoby"])
        if result is None:
            continue
        exact[r["id"]]=result
        post=dict(r,perspective="post_move",board=native.flip_board(r["board"]),owner=FLIP_OWNER[r["owner"]])
        pre,previous=evaluate([r,post],{},settle_certain=True)
        for field,key in (("cubeless","cl"),("cubeful","cf"),("vig","vig")):
            assert pre[field]==result[key] and previous[field]==-result[key]
    record=dict(original_sha256=hashes,draw_sha256=sha(panel/"draw.jsonl"),overrides=exact)
    path=panel/"exact_forecasts.json"
    if path.exists() and json.loads(path.read_bytes())!=record:
        raise ValueError("Analytical overrides changed")
    dump(path,record)
    print("Frozen exact settlements:",len(exact),"of",len(rows))


def score(panel, main):
    rows,cl,orig,hashes=original(panel,main)
    record=json.loads((panel/"exact_forecasts.json").read_bytes())
    if record["original_sha256"]!=hashes or record["draw_sha256"]!=sha(panel/"draw.jsonl"):
        raise ValueError("Underlying forecasts changed")
    targets=ordered_labels(panel,rows,"test")
    y,cf,ref_cl=(np.array([r[k] for r in targets]) for k in ("target_vig","target_cf","target_cl"))
    affected=np.array([r["id"] in record["overrides"] for r in rows])
    corrected_cl=cl.copy()
    exact=[record["overrides"][r["id"]] for r in rows if r["id"] in record["overrides"]]
    corrected_cl[affected]=[r["cl"] for r in exact]
    exact_cf=np.array([r["cf"] for r in exact])
    values={}
    for name,raw in orig.items():
        value=raw.copy()
        value[affected]=exact_cf
        values[name]=value
    games=[r["group"] for r in rows]
    frame=[r["group"] for r in read_rows(panel/"frame.jsonl") if r["split"]=="test"]
    base=values["production"]-corrected_cl-y
    errors={k:v-corrected_cl-y for k,v in values.items()}
    scores={k:dict(vig_rmse=rms(err),vig_mae=np.abs(err).mean(),joint_cf_rmse=rms(values[k]-cf),
                   cf_rmse_if_added_to_original_cl=rms(values[k]-corrected_cl+cl-cf),
                   improvement_vs_exact_production_ci95=paired_interval(games,frame,base,err),
                   excess_over_exact_transfer_life_ci95=paired_interval(games,frame,err,errors["transfer_life"]))
            for k,err in errors.items()}
    race=np.array([native.is_race(r["board"]) for r in rows])
    groups={}
    for field,mask in (("race",race),("contact",~race)):
        groups[field]={"n":int(mask.sum()),"scores":{
            name:dict(vig_rmse=rms(err[mask]),improvement_vs_production_ci95=paired_interval(
                      np.asarray(games)[mask],frame,base[mask],err[mask]))
            for name,err in errors.items()}}
    dump(panel/"exact_scores.json",dict(n=len(rows),n_exact=int(affected.sum()),scores=scores,
         groups=groups,
         max_exact_cl_minus_rollout=abs(corrected_cl[affected]-ref_cl[affected]).max(initial=0.),
         max_exact_cf_minus_rollout=abs(exact_cf-cf[affected]).max(initial=0.),
         label_sha256=sha(panel/"labels"/"labels.jsonl"),exact_forecast_sha256=sha(panel/"exact_forecasts.json")))
    print("Vig RMSE with exact settlements:",{k:round(v["vig_rmse"],5) for k,v in scores.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","score"))
    p.add_argument("--panel",type=Path,default=RUN)
    p.add_argument("--main",type=Path,default=RUN)
    args=p.parse_args()
    (freeze if args.command=="freeze" else score)(args.panel,args.main)
