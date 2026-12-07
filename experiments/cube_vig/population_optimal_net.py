"""Single-output challenger trained solely on optimal cubeful minus cubeless rollout equity."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from benchmark import DEFAULT_RUN, dump, sha
from population_model_inputs import read_rows
from population_models import data, janowski, read_labels, scaler, standardize, subset


def matrix(f):
    nd,take,cf = janowski(f,f["cube_x"])
    return np.column_stack([f["small"], f["board_inputs"], f["cl"], nd, 2*take,
                            np.minimum(1.,2*take)-nd, cf-f["cl"]])


def predict(f, model):
    x = standardize(matrix(f),*model["scale"]).astype("float32")
    w1,b1,w2,b2 = model["weights"]
    residual = (np.tanh(x @ w1.T + b1) @ w2.T + b2).ravel()
    _,_,base = janowski(f,f["cube_x"])
    return np.clip(base + residual, f["lo"], f["hi"])


def fit_snapshots(f, train, epochs):
    """Yield independently usable copies of the fit at the requested epochs."""
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(730917)
    rng = np.random.default_rng(730917)
    z = matrix(f)
    scale = scaler(z)
    x = torch.tensor(standardize(z,*scale),dtype=torch.float32)
    _,_,base = janowski(f,f["cube_x"])
    base,lo,hi,cl = [torch.tensor(a,dtype=torch.float32) for a in (base,f["lo"],f["hi"],f["cl"])]
    target = torch.tensor(train["target_cf"]-train["target_cl"],dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.shape[1],16),nn.Tanh(),nn.Linear(16,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    optim = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.025)
    for epoch in range(1,epochs[-1]+1):
        for batch in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/96)))):
            pred_cf = torch.clamp(base[batch]+net(x[batch]).flatten(),lo[batch],hi[batch])
            loss = ((pred_cf-cl[batch]-target[batch])**2).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        if epoch in epochs:
            yield dict(scale=scale,weights=[x.detach().numpy().copy() for x in net.parameters()],epoch=epoch)


def run(run_dir):
    rows, all_f = data(run_dir,run_dir/"models")
    masks = {s:np.array([r["split"]==s for r in rows]) for s in ("train","validation")}
    label_path = run_dir/"labels"/"labels.jsonl"
    train,valid = [read_labels(rows,label_path,{s}) for s in masks]
    f,v = [subset(all_f,m) for m in masks.values()]
    truth_v = valid["target_cf"]-valid["target_cl"]
    choices = []
    for model in fit_snapshots(f, train, (10,30,80)):
        error = predict(v,model) - v["cl"] - truth_v
        choices.append((float(np.sqrt(np.mean(error**2))),model))
    best_score, best = min(choices,key=lambda item:item[0])
    out = run_dir/"optimal_net"
    out.mkdir(parents=True,exist_ok=True)
    with (out/"fit.pkl").open("wb") as stream:
        pickle.dump(best,stream)
    dump(out/"fit.json",dict(validation_rmse=best_score,selected_epoch=best["epoch"],
         validation_candidates=[dict(epoch=m["epoch"],vig_rmse=v) for v,m in choices],
         seed=730917,fit_sha256=sha(out/"fit.pkl"),features_sha256=sha(run_dir/"models"/"features.npz"),
         output="One bounded optimal CF estimate; optimal vig equals this value minus production 1P CL."))
    cf = predict(all_f,best)
    with (out/"predictions.jsonl").open("w",encoding="utf-8",newline="\n") as stream:
        for i,r in enumerate(rows):
            cl = all_f["cl"][i]
            rec = dict(id=r["id"],split=r["split"],group=r["group"],cubeless=cl,
                       models={"optimal_net":dict(cf=cf[i],vig=cf[i]-cl)})
            stream.write(json.dumps(rec,allow_nan=False)+"\n")
    print("Selected epoch", best["epoch"], "validation vig RMSE",best_score)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN.parent/"cube_vig_population_preroll")
    run(parser.parse_args().run)
