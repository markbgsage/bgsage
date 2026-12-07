"""Lock one model on validation, then compare the locked predictions on held-out games."""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle

import numpy as np

from benchmark import DEFAULT_RUN, dump, sha
from population_inference import winner_cf
from population_model_inputs import read_rows

SOURCES = ("models","transfer","optimal_net")
RUN = DEFAULT_RUN.parent/"cube_vig_population_preroll"


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def forecasts(run,rows):
    predictions,hashes = {},{}
    for source in SOURCES:
        path=run/source/"predictions.jsonl"
        entries=read_rows(path)
        if [r["id"] for r in entries]!=[r["id"] for r in rows]:
            raise ValueError(f"Draw or order mismatch in {path}")
        hashes[source]=sha(path)
        for name in entries[0]["models"]:
            if name in predictions:
                raise ValueError("Overlapping model names")
            predictions[name]={k:np.array([r["models"][name][k] for r in entries])
                               for k in entries[0]["models"][name]}
    return predictions,hashes


def package(run, name):
    if name.startswith("transfer_"):
        method=name.split("_")[1]
        archive_key={"life":"learned_life","net":"board_net"}[method]
        cfg=json.loads((run/"transfer"/"fit.json").read_bytes())
        if sha(DEFAULT_RUN/"models.pkl")!=cfg["archive_sha256"]:
            raise ValueError("Historical models changed")
        with (DEFAULT_RUN/"models.pkl").open("rb") as stream:
            model=pickle.load(stream)[archive_key]
        result=dict(kind="transfer",method=method,archive_key=archive_key,alpha=cfg["alphas"][method],model=model)
    elif name=="optimal_net":
        with (run/"optimal_net"/"fit.pkl").open("rb") as stream:
            result=dict(kind=name,model=pickle.load(stream))
    else:
        with (run/"models"/"fit.pkl").open("rb") as stream:
            result=dict(kind="structured",model=pickle.load(stream)["models"][name])
    info=json.loads((run/"models"/"features.json").read_bytes())
    return dict(result,version=1,name=name,native_sha256=info["binary_sha256"],asset_sha256=info["assets"])


def ordered_labels(run, rows, part):
    ids=[r["id"] for r in rows if r["split"]==part]
    lookup={r["id"]:r for r in read_rows(run/"labels"/"labels.jsonl") if r["split"]==part}
    if set(ids)!=set(lookup):
        raise ValueError(f"Incomplete {part} labels")
    return [lookup[k] for k in ids]


def lock(run):
    rows=read_rows(run/"draw.jsonl")
    models,hashes=forecasts(run,rows)
    mask=np.array([r["split"]=="validation" for r in rows])
    val=ordered_labels(run,rows,"validation")
    y=np.array([r["target_vig"] for r in val])
    scores={k:rms(p["vig"][mask]-y) for k,p in models.items()}
    best=min(scores,key=scores.get)
    fit=package(run,best)
    with np.load(run/"models"/"features.npz",allow_pickle=False) as z:
        cf=winner_cf(fit,dict(z))
    if not np.allclose(models[best]["cf"],cf,atol=2e-7,rtol=0):
        raise ValueError("Packaged predictor failed to reproduce frozen predictions")
    record=dict(metric="minimum validation per-occurrence vig RMSE across all candidates and controls",
                winner=best,validation_rmse=scores,prediction_sha256=hashes,draw_sha256=sha(run/"draw.jsonl"))
    out=run/"selection"
    out.mkdir(exist_ok=True)
    if (out/"selection.json").exists():
        saved=json.loads((out/"selection.json").read_bytes())
        if any(saved[k]!=v for k,v in record.items()) or sha(out/"winner.pkl")!=saved["package_sha256"]:
            raise ValueError("Choice or inputs differ from the frozen selection")
        print("Verified frozen validation choice:",best)
        return
    tmp=out/"winner.tmp.pkl"
    with tmp.open("wb") as handle:
        pickle.dump(fit,handle,protocol=5)
    tmp.replace(out/"winner.pkl")
    record["package_sha256"]=sha(out/"winner.pkl")
    dump(out/"selection.json",record)
    print("Validation choice:",best,scores)


def paired_interval(games, frame_games, err1, err2):
    """Positive means the first model has larger RMSE. Include unsampled frame games."""
    group=np.unique(frame_games)
    offsets={k:i for i,k in enumerate(group)}
    ix=np.array([offsets[g] for g in games])
    sums=np.stack([np.bincount(ix,weights=a,minlength=len(group)) for a in
                   (np.ones(len(ix)),err1*err1,err2*err2)],axis=1)
    rng=np.random.default_rng(81861)
    t=sums[rng.integers(0,len(group),size=(10000,len(group)))].sum(axis=1)
    t=t[t[:,0]>0]
    diff=np.sqrt(t[:,1]/t[:,0])-np.sqrt(t[:,2]/t[:,0])
    return np.quantile(diff,[.025,.975]).tolist()


def export_direct(run):
    """Package the direct regression alongside the original validation selection."""
    out=run/"selection"
    choice=json.loads((out/"selection.json").read_bytes())
    rows=read_rows(run/"draw.jsonl")
    predictions,hashes=forecasts(run,rows)
    if hashes!=choice["prediction_sha256"]:
        raise ValueError("Prediction files differ from those frozen on validation")
    model=package(run,"direct")
    with np.load(run/"models"/"features.npz",allow_pickle=False) as pack:
        cf=winner_cf(model,dict(pack))
    if not np.allclose(cf,predictions["direct"]["cf"],rtol=0,atol=2e-7):
        raise ValueError("Packaged regression differs from the frozen forecasts")
    with (out/"direct_branch.pkl").open("wb") as stream:
        pickle.dump(model,stream,protocol=5)
    print("Exported frozen direct branch model",sha(out/"direct_branch.pkl"))


def score(run):
    rows=read_rows(run/"draw.jsonl")
    models,hashes=forecasts(run,rows)
    out=run/"selection"
    choice=json.loads((out/"selection.json").read_bytes())
    if hashes!=choice["prediction_sha256"] or sha(out/"winner.pkl")!=choice["package_sha256"]:
        raise ValueError("Selection inputs changed")
    best=choice["winner"]
    with (out/"winner.pkl").open("rb") as handle:
        fit=pickle.load(handle)
    mask=np.array([r["split"]=="test" for r in rows])
    test=[r for r in rows if r["split"]=="test"]
    games=np.array([r["group"] for r in test])
    frame_games=[r["group"] for r in read_rows(run/"frame.jsonl") if r["split"]=="test"]
    labels=ordered_labels(run,rows,"test")
    y,cf,cl,mc,xc=(np.array([r[k] for r in labels]) for k in
                   ("target_vig","target_cf","target_cl","vig_se","crossfit_vig"))
    if not np.allclose(y,cf-cl):
        raise ValueError("Inconsistent target orientation or units")
    halves=np.array([r["half_vigs"] for r in labels])
    base=models["production"]["vig"][mask]-y
    winner=models[best]["vig"][mask]-y
    scores={}
    for name,p in models.items():
        pred=p["vig"][mask]
        err=pred-y
        scores[name]=dict(vig_rmse=rms(err),vig_mae=np.abs(err).mean(),vig_bias=err.mean(),
                          cf_rmse=rms(p["cf"][mask]-cf),crossfit_vig_rmse=rms(pred-xc),
                          split_half_error_product=np.mean((pred-halves[:,0])*(pred-halves[:,1])),
                          improvement_vs_production_ci95=paired_interval(games,frame_games,base,err),
                          excess_rmse_over_winner_ci95=paired_interval(games,frame_games,err,winner))
    with np.load(run/"models"/"features.npz",allow_pickle=False) as pack:
        f=dict(pack)
    with np.load(run/"checker_view"/"features.npz",allow_pickle=False) as pack:
        parent=dict(pack)
    train_states={r["sampling_state_id"] for r in rows if r["split"]=="train"}
    subgroup={"race":f["race"][mask].astype(bool),"contact":~f["race"][mask].astype(bool),
              "unseen_in_training":np.array([r["sampling_state_id"] not in train_states for r in test]),
              "specialist":np.array([r["route_slot"]>=17 for r in test]),
              "parent_uses_different_weights":(parent["network"]!=f["network"])[mask]}
    archive=read_rows(run/"old_archive_test_membership.jsonl")
    if [r["id"] for r in archive]!=[r["id"] for r in test]:
        raise ValueError("Historical occurrence audit differs from the test draw")
    subgroup["unseen_in_old_archive"]=np.array([not any(r["old_"+s] for s in ("train","validation","test"))
                                                 for r in archive])
    subgroup["old_test_overlap"]=np.array([r["old_test"] for r in archive])
    for owner in ("centered","player","opponent"):
        subgroup[owner]=np.array([r["owner"]==owner for r in test])
    cuts={}
    for name,use in subgroup.items():
        if use.any():
            cuts[name]=dict(n=int(use.sum()),games=len(set(games[use])),
                            production_vig_rmse=rms(base[use]),winner_vig_rmse=rms(winner[use]),
                            improvement_ci95=paired_interval(games[use],frame_games,base[use],winner[use]))
    parent_cf=winner_cf(fit,parent)[mask]
    parent_cl=parent["cl"][mask]
    historical={r["id"]:r["deeper_cf"] for r in read_rows(run/"deeper_reference_overlap.jsonl")
                if r["split"]=="test"}
    overlap=np.array([r["id"] in historical for r in test])
    stronger_cf=np.array([historical[r["id"]] for r in test if r["id"] in historical])
    mixed_vig=stronger_cf-cl[overlap]
    depth=dict(n=int(overlap.sum()),games=len(set(games[overlap])),models={})
    for name,p in models.items():
        pcf,pvig=p["cf"][mask][overlap],p["vig"][mask][overlap]
        depth["models"][name]=dict(primary_vig_rmse=rms(pvig-y[overlap]),
                                    deeper_cf_rmse=rms(pcf-stronger_cf),
                                    mixed_reference_vig_rmse=rms(pvig-mixed_vig))
    with np.errstate(invalid="raise"):
        repeat=np.array([r["eligible_turns_in_game"] for r in test])
        aux=dict(parent_routed_checker_winner_vig_rmse=rms(parent_cf-parent_cl-y),
                 parent_routed_checker_production_vig_rmse=rms(parent["raw_cf"][mask]-parent_cl-y),
                 parent_routed_checker_winner_cf_rmse=rms(parent_cf-cf),
                 parent_routed_checker_production_cf_rmse=rms(parent["raw_cf"][mask]-cf),
                 equal_game_weight_winner_vig_rmse=np.sqrt(np.average(winner**2,weights=1/repeat)),
                 equal_game_weight_production_vig_rmse=np.sqrt(np.average(base**2,weights=1/repeat)))
    dump(out/"test_scores.json",dict(n=len(test),games=len(set(games)),winner=best,scores=scores,
         groups=cuts,ancillary=aux,depth_sensitivity=depth,mean_vig=y.mean(),mean_abs_vig=np.abs(y).mean(),
         rms_label_se=rms(mc),median_label_se=np.median(mc),production_cl_rmse=rms(f["cl"][mask]-cl),
         half_action_disagreements=sum(r["half_actions"][0]!=r["half_actions"][1] for r in labels),
         root_actions=dict(Counter(r["root_action"] for r in labels)),reference_sha256=sha(run/"labels"/"labels.jsonl")))
    print("Held-out results:",{n:round(v["vig_rmse"],6) for n,v in scores.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("lock","score","export-direct"))
    parser.add_argument("--run",type=Path,default=RUN)
    args=parser.parse_args()
    {"lock":lock,"score":score,"export-direct":export_direct}[args.command](args.run)
