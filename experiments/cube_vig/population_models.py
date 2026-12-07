"""Fit regularized pre-roll cube-vig models and score frozen predictions by whole games."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit, logit
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from benchmark import dump, paired_ci, sha
from jump_model import linear_jump
from population_model_inputs import REPO, aggregate, build_inputs, freeze, read_rows

RUN = REPO / "logs/cube_vig_population_preroll"
SPLITS = ("train", "validation", "test")
SEED = 36379
COMPACT_NAMES = ("win", "win_times_loss", "any_gammon", "net_gammon", "any_backgammon",
                 "race", "player_pips", "opponent_pips", "pip_lead", "player_bar", "opponent_bar",
                 "player_off", "opponent_off", "player_hit_shots", "opponent_hit_shots",
                 "player_back_checker", "opponent_back_checker")


def subset(f, mask):
    return {k:v[mask] for k,v in f.items()}


def guarded(f, nd, take):
    """ND and forced take use their own legal continuation bounds."""
    nd = np.clip(nd, f["lo"], f["hi"])
    take = np.clip(take, f["take_lo"], f["take_hi"])
    cf = aggregate(nd, take, f["can_offer"], f["beaver"])
    if np.any((cf < f["lo"]-2e-6) | (cf > f["hi"]+2e-6)):
        raise ValueError("Inconsistent optimal value or physical bounds")
    return nd, take, cf


def janowski(f, x):
    nd = f["bounded_dead"] + x*(f["bounded_live"]-f["bounded_dead"])
    take = f["bounded_take_dead"] + x*(f["bounded_take_live"]-f["bounded_take_dead"])
    return guarded(f, nd, take)


def jump(f, alpha):
    p,gw,bw,gl,bl = f["bounded_probs"].T
    w = 1+np.divide(gw+bw,p,out=np.zeros_like(p),where=p>1e-7)
    l = 1+np.divide(gl+bl,1-p,out=np.zeros_like(p),where=1-p>1e-7)
    nd = linear_jump(p,w,l,alpha,f["owner"],f["jacoby"] & (f["owner"]==0))
    take = linear_jump(p,w,l,alpha,2,False)
    return guarded(f, nd, take)


def compact(f):
    p = f["bounded_probs"]
    # Board quantities only. The same latent cube life or volatility follows
    # both sides of a double; all ownership dependence enters the branch price.
    return np.column_stack([p[:,0], p[:,0]*(1-p[:,0]), p[:,1]+p[:,3], p[:,1]-p[:,3],
                            p[:,2]+p[:,4], f["race"], f["small"][:,5:8],
                            f["small"][:,22:30]])


def scaler(x):
    mean = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .025)
    return mean, scale


def standardize(x, mean, scale):
    return np.clip((x-mean)/scale, -6., 6.)


def branch_matrix(f, taken, with_board):
    owner = np.full_like(f["owner"],2) if taken else f["owner"]
    active_jacoby = (owner==0) & f["jacoby"]
    stem = "bounded_take_" if taken else "bounded_"
    d,l = f[stem+"dead"],f[stem+"live"]
    x = np.column_stack([compact(f), owner==0,owner==1,active_jacoby,
                         f["cl"],d,l,l-d,f["cube_x"],d+f["cube_x"]*(l-d)])
    return np.column_stack([x,f["board_inputs"]]) if with_board else x


def branch_targets(f, labels):
    true_cl = labels["target_cl"]
    return (f["cl"] + labels["target_cf"] - true_cl,
            f["cl"] + labels["equity_nd"] - true_cl,
            f["cl"] + labels["equity_dt"] / 2 - true_cl)


def residuals(pred, targets, offer):
    nd, take, cf = pred
    y_cf, y_nd, y_take = targets
    return np.concatenate([cf-y_cf, .5*(nd-y_nd), .5*(take-y_take)[offer]])


def curve_design(f, model, fit=False):
    family = model["family"]
    if family == "network":
        is_contact = (~f["race"].astype(bool)) & (f["network"]!="bearoff_db") & (f["network"]!="purerace")
        if fit:
            model["networks"] = sorted(set(f["network"][is_contact].tolist())) if model["conditioned"] else []
        indicators = [f["network"]==name for name in model["networks"]]
        return np.column_stack([is_contact,*indicators]) * is_contact[:,None]
    if not model["conditioned"]:
        return np.ones((len(f["cl"]),1))
    z = compact(f)
    if fit:
        model["scale"] = scaler(z)
    return np.column_stack([np.ones(len(z)),standardize(z,*model["scale"])])


def curve_values(f, model, design, beta):
    if model["family"] == "jump":
        alpha = .30*expit(logit(.09/.30) + design @ beta)
        return jump(f,alpha)
    x = expit(logit(f["cube_x"]) + design @ beta)
    return janowski(f,x)


def curve_description(f, model):
    family=model["family"]
    design=curve_design(f,model)
    beta=model["beta"]
    latent=(.30*expit(logit(.09/.30)+design@beta) if family=="jump" else
            expit(logit(f["cube_x"])+design@beta))
    names=(["contact_offset",*model["networks"]] if family=="network" else
           ["offset",*(COMPACT_NAMES if model["conditioned"] else ())])
    groups={name:f["network"]==name for name in np.unique(f["network"])}
    groups.update(all=np.ones(len(latent),bool), contact=~f["race"].astype(bool),
                  race=f["race"].astype(bool))
    return dict(parameter="jump_volatility" if family=="jump" else "cube_life",
                coefficients=dict(zip(names,beta.tolist(),strict=True)),
                training_distribution={
                    name:dict(n=int(mask.sum()),mean=float(latent[mask].mean()),
                              p10_p50_p90=np.quantile(latent[mask],[.1,.5,.9]).tolist())
                    for name,mask in groups.items() if mask.any()})


def fit_curve(f, labels, family, conditioned, shrink):
    model = dict(family=family, conditioned=conditioned, shrink=shrink)
    design = curve_design(f,model,True)
    targets = branch_targets(f,labels)
    penalty = np.full(design.shape[1], np.sqrt(len(f["cl"]))*shrink)
    penalty[0] = np.sqrt(len(f["cl"]))*0.002
    def loss(beta):
        p = curve_values(f,model,design,beta)
        return np.r_[residuals(p,targets,f["can_offer"]),penalty*beta]
    model["beta"] = least_squares(loss,np.zeros(design.shape[1]),bounds=(-6.,6.),max_nfev=90).x
    return model


def direct_matrices(f, model, fit=False):
    use_board = model["kind"]=="neural"
    a,b = (branch_matrix(f,taken,use_board) for taken in (False,True))
    if fit:
        model["scale"] = scaler(np.vstack([a,b[f["can_offer"]]]))
    return tuple(standardize(v,*model["scale"]).astype("float32") for v in (a,b))


def fit_direct(f, labels, kind, strength):
    model = dict(family="direct",kind=kind,strength=strength)
    a,b = direct_matrices(f,model,True)
    y_cf,y_nd,y_take = branch_targets(f,labels)
    nd,take,_ = janowski(f,f["cube_x"])
    use = f["can_offer"]
    if kind == "ridge":
        X = np.vstack([a,b[use]])
        y = np.r_[y_nd-nd,(y_take-take)[use]]
        weights = np.r_[np.ones(len(nd)),np.full(sum(use),.5)]
        reg = Ridge(alpha=strength, solver="svd").fit(X,y,sample_weight=weights)
        model.update(coef=reg.coef_,intercept=reg.intercept_)
        return model
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = torch.nn.Sequential(torch.nn.Linear(a.shape[1],16), torch.nn.Tanh(), torch.nn.Linear(16,1))
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.025)
    arrays = [a,b,nd,take,f["lo"],f["hi"],f["take_lo"],f["take_hi"],y_cf,y_nd,y_take]
    A,B,N,T,L,H,TL,TH,Y,YN,YT = [torch.as_tensor(z,dtype=torch.float32) for z in arrays]
    can = torch.tensor(use); beaver = torch.tensor(f["beaver"])
    for _ in range(strength):
        ids=rng.permutation(len(a))
        for idx in np.array_split(ids,max(1,int(np.ceil(len(ids)/96)))):
            n=torch.clamp(N[idx]+net(A[idx]).flatten(),L[idx],H[idx])
            t=torch.clamp(T[idx]+net(B[idx]).flatten(),TL[idx],TH[idx])
            dt=2*t
            effective=torch.where(beaver[idx],torch.minimum(dt,2*dt),dt)
            cf=torch.where(can[idx],torch.maximum(n,effective.clamp(max=1.)),n)
            err=(cf-Y[idx]).square()+.25*(n-YN[idx]).square()
            residual=torch.where(can[idx],t-YT[idx],0.)
            loss=(err+.25*residual.square()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model["weights"]=[param.detach().numpy().copy() for param in net.parameters()]
    return model


def predict(model,f):
    family=model["family"]
    if family=="production":
        return f["raw_nd"], f["raw_take"], f["raw_cf"]
    if family=="guarded":
        return janowski(f,f["cube_x"])
    if family!="direct":
        return curve_values(f,model,curve_design(f,model),model["beta"])
    a,b=direct_matrices(f,model)
    nd,take,_ = janowski(f,f["cube_x"])
    def correction(x):
        if model["kind"]=="ridge":
            return x @ model["coef"] + model["intercept"]
        w1,b1,w2,b2=model["weights"]
        return (np.tanh(x @ w1.T+b1) @ w2.T+b2).ravel()
    return guarded(f,nd+correction(a),take+correction(b))


def write_predictions(stream, rows, f, fits):
    predictions={key:predict(model,f) for key,model in fits.items()}
    for i,r in enumerate(rows):
        values={}
        for name,(nd,take,cf) in predictions.items():
            values[name]=dict(vig=float(cf[i]-f["cl"][i]),cf=float(cf[i]),nd=float(nd[i]),dt=float(2*take[i]))
        rec={key:r[key] for key in ("id","split","group") if key in r}
        rec.update(cubeless=float(f["cl"][i]),models=values)
        stream.write(json.dumps(rec,separators=(",",":"),allow_nan=False)+"\n")


def inference(out, positions):
    import sys
    from population_model_inputs import native
    freeze_info=json.loads((out/"fit.json").read_bytes())
    feature_info=json.loads((out/"features.json").read_bytes())
    if sha(Path(native.__file__))!=feature_info["binary_sha256"] or sha(out/"fit.pkl")!=freeze_info["fit_sha256"]:
        raise ValueError("Inference requires the frozen native 1P inputs and model file.")
    with (out/"fit.pkl").open("rb") as stream:
        saved=pickle.load(stream)
    if saved["version"]!=1:
        raise ValueError("Unsupported model format")
    rows=read_rows(positions)
    if rows:
        write_predictions(sys.stdout, rows, build_inputs(rows), saved["models"])


def read_labels(rows, path, allowed_splits):
    ids={r["id"] for r in rows if r["split"] in allowed_splits}
    ref={}
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            row=json.loads(line)
            if row["id"] in ids:
                if row["id"] in ref:
                    raise ValueError("Duplicate rollout label "+row["id"])
                ref[row["id"]]=row
    missing=ids-ref.keys()
    if missing:
        raise ValueError(f"Awaiting {len(missing)} complete labels for {sorted(allowed_splits)}")
    selected=[ref[r["id"]] for r in rows if r["id"] in ids]
    y={key:np.array([r[key] if r.get(key) is not None else np.nan for r in selected]) for key in
       ("target_cf","target_cl","equity_nd","equity_dt","vig_se","crossfit_vig")}
    if not all(np.isfinite(y[k]).all() for k in ("target_cf","target_cl","equity_nd")):
        raise ValueError("Missing a required label")
    selected_rows=[r for r in rows if r["id"] in ids]
    offer=np.array([r["owner"]!="opponent" for r in selected_rows])
    if not np.isfinite(y["equity_dt"][offer]).all():
        raise ValueError("Missing a legal forced take")
    beaver=np.array([r["beaver"] for r in selected_rows])
    recomposed=aggregate(y["equity_nd"],y["equity_dt"]/2,offer,beaver)
    if not np.allclose(recomposed,y["target_cf"],rtol=0,atol=2e-6):
        raise ValueError("Reference root decisions do not match their pooled branches")
    return y


def data(run,out):
    draw=run/"draw.jsonl"
    rows=read_rows(draw)
    meta=json.loads((out/"features.json").read_bytes())
    if sha(draw)!=meta["draw_sha256"] or sha(out/"features.npz")!=meta["features_sha256"]:
        raise ValueError("Frozen input hash mismatch")
    with np.load(out/"features.npz",allow_pickle=False) as pack:
        f={k:pack[k] for k in pack.files}
    assert f["row_ids"].tolist()==[r["id"] for r in rows]
    return rows,f


def label_hash(rows, labels):
    digest=hashlib.sha256()
    for i,r in enumerate(rows):
        digest.update(json.dumps([r["id"],*[float(labels[k][i]) if np.isfinite(labels[k][i]) else None
                                         for k in ("target_cf","target_cl","equity_nd","equity_dt")]],
                                 separators=(",",":")).encode())
    return digest.hexdigest()


def metrics(f,y,pred):
    nd,take,cf=pred
    true_vig=y["target_cf"]-y["target_cl"]
    err=cf-f["cl"]-true_vig
    rmse=lambda z:float(np.sqrt(np.mean(z*z))) if len(z) else None
    use=f["can_offer"]
    return dict(n=len(err),vig_rmse=rmse(err),vig_mae=float(np.mean(abs(err))),vig_bias=float(err.mean()),
                cf_rmse=rmse(cf-y["target_cf"]),nd_rmse=rmse(nd-y["equity_nd"]),
                forced_dt_rmse=rmse((2*take-y["equity_dt"])[use]),cl_rmse=rmse(f["cl"]-y["target_cl"]))


def fit(run,out,label_file):
    rows,f=data(run,out)
    parts=np.array([r["split"] for r in rows])
    if set(parts)!=set(SPLITS):
        raise ValueError("Expected complete, disjoint training, validation and test design.")
    train,valid=(parts==p for p in SPLITS[:2])
    tr,v=subset(f,train),subset(f,valid)
    yt=read_labels(rows,label_file,{"train"})
    yv=read_labels(rows,label_file,{"validation"})
    fits={"production":{"family":"production"},"guarded_production":{"family":"guarded"}}
    candidates={
        "network_life":[("pooled",False,0.),("shrink_weak",True,.008),("shrink_strong",True,.03)],
        "state_life":[("smooth_strong",True,.035),("smooth_mild",True,.012)],
        "jump":[("constant",False,0.),("smooth_strong",True,.035),("smooth_mild",True,.012)],
        "direct":[("ridge_64","ridge",64),("ridge_256","ridge",256),
                  ("neural_30","neural",30),("neural_90","neural",90)]}
    family_map={"network_life":"network","state_life":"state","jump":"jump"}
    choices={}
    for name,specs in candidates.items():
        trials=[]; best=None
        for label,variant,strength in specs:
            est=(fit_direct(tr,yt,variant,strength) if name=="direct" else
                 fit_curve(tr,yt,family_map[name],variant,strength))
            record=dict(candidate=label,train=metrics(tr,yt,predict(est,tr)),validation=metrics(v,yv,predict(est,v)))
            trials.append(record)
            score=record["validation"]["vig_rmse"]
            if best is None or score<best[0]:
                best=(score,label,est)
        _,selected,fits[name]=best
        choices[name]=dict(selected=selected,candidates=trials)
    # Save every prediction before reading any held-out reference. Only the
    # following score command joins frozen held-out labels.
    predicted_path=out/"predictions.jsonl"
    pred_tmp=predicted_path.with_suffix(".tmp")
    with pred_tmp.open("w",encoding="utf-8",newline="\n") as stream:
        write_predictions(stream,rows,f,fits)
    pred_tmp.replace(predicted_path)
    fit_tmp=out/"fit.tmp.pkl"
    with fit_tmp.open("wb") as stream:
        pickle.dump(dict(version=1,models=fits),stream,protocol=5)
    fit_tmp.replace(out/"fit.pkl")
    refhash={part:label_hash([r for r in rows if r["split"]==part],yy) for part,yy in (("train",yt),("validation",yv))}
    manifest_tmp=out/"fit.tmp.json"
    dump(manifest_tmp,dict(selection="minimum validation vig RMSE; ties select earlier listed variant",
         selection_label_hashes=refhash,choices=choices,
         selected_curve_parameters={name:curve_description(tr,m) for name,m in fits.items()
                                    if m["family"] in ("network","state","jump")},
         validation={name:metrics(v,yv,predict(m,v)) for name,m in fits.items()},
         features_sha256=sha(out/"features.npz"),fit_sha256=sha(out/"fit.pkl"),
         predictions_sha256=sha(predicted_path),script_sha256=sha(Path(__file__))))
    manifest_tmp.replace(out/"fit.json")
    print("Frozen selected models:",[(n,c["selected"]) for n,c in choices.items()])


def score_split(f,labels,predictions,rows):
    clusters=np.array([r["group"] for r in rows])
    base=np.array([r["production"]["cf"] for r in predictions])
    target=f["cl"]+labels["target_cf"]-labels["target_cl"]
    result={}
    for name in predictions[0]:
        nd,dt,cf=(np.array([r[name][k] for r in predictions]) for k in ("nd","dt","cf"))
        result[name]=metrics(f,labels,(nd,dt/2,cf))
        result[name]["paired_vig_rmse_ci"]=paired_ci(base,cf,target,np.ones(len(cf)),clusters)
    return dict(games=len(set(clusters)),rows=len(clusters),scores=result)


def score(run,out,label_file):
    rows,f=data(run,out)
    record=json.loads((out/"fit.json").read_bytes())
    preds=read_rows(out/"predictions.jsonl")
    assert sha(out/"predictions.jsonl")==record["predictions_sha256"]
    assert sha(out/"features.npz")==record["features_sha256"]
    assert [r["id"] for r in preds]==[r["id"] for r in rows]
    result={}
    for part in SPLITS:
        mask=np.array([r["split"]==part for r in rows])
        current_rows=[r for r,on in zip(rows,mask) if on]
        py=read_labels(rows,label_file,{part})
        if part!="test":
            assert record["selection_label_hashes"][part]==label_hash(current_rows,py)
        result[part]=score_split(subset(f,mask),py,[r["models"] for r,on in zip(preds,mask) if on],current_rows)
    dump(out/"score.json",dict(splits=result,model_sha256=record["fit_sha256"],prediction_sha256=record["predictions_sha256"],
        labels_sha256=sha(label_file),features_sha256=record["features_sha256"]))
    print("Held-out vig RMSE:",[(name,round(s["vig_rmse"],6)) for name,s in result["test"]["scores"].items()])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("features","fit","score","predict"))
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--labels",type=Path)
    parser.add_argument("--positions",type=Path)
    args=parser.parse_args()
    out=args.out or args.run/"models"
    with threadpool_limits(1):
        if args.command=="features":
            freeze(args.run/"draw.jsonl",out)
        elif args.command=="predict":
            if not args.positions:
                parser.error("predict requires --positions")
            inference(out,args.positions)
        else:
            (fit if args.command=="fit" else score)(args.run,out,args.labels or args.run/"labels/labels.jsonl")
