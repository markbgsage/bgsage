"""Hold each previously fitted index fixed and include the next roller's cube option."""
import json
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import DEFAULT_RUN, dump, load, metrics, subset
from features import build_features
from perspective_timing import roller_action, FLIP, native


def run_study(run):
    rows, f, _, w = load(run)
    keep = np.array([r["split"]=="test" and r["kind"]=="checker" and r["away1"]==0 for r in rows])
    with np.load(run/"network_routes.npz") as routes:
        assert np.array_equal(routes["row_ids"], f["row_ids"])
        nets, slots = routes["network"][keep], routes["route"][keep]
    rows, f = subset(rows,f,keep)
    w = w[keep]
    race = f["race"].astype(bool)
    corrected = build_features([r for r,flag in zip(rows,race) if flag],bound_probabilities=True)
    for key in ("probs","small","cubeless","cube_x","dead","live","baseline","hard_lower","hard_upper"):
        f[key][race] = corrected[key]
    eligible=(~race)&(slots>0)
    indices={"current":f["cube_x"],"pooled":f["cube_x"].copy(),"network":f["cube_x"].copy()}
    constants=json.loads((run/"network_life_fit.json").read_text())["constants"]
    indices["pooled"][eligible]=constants["pooled"]["x"]
    indices["network"][eligible]=[constants["network"][n]["x"] for n in nets[eligible]]
    with (run/"models.pkl").open("rb") as stream:
        life=pickle.load(stream)["learned_life"]
    indices["learned_life"]=np.clip(life.model.predict(f["small"]),0.,1.)
    ref=np.array([r["target_cf"] for r in rows])
    y=f["cubeless"]+ref-np.array([r["target_cl"] for r in rows])
    masks={"all":np.ones(len(rows),bool),"standard":np.array([r["source"]=="standard" for r in rows])}
    scores={}
    for name,idx in indices.items():
        raw=f["dead"]+idx*(f["live"]-f["dead"])
        optimal=[]
        for r,p,x in zip(rows,f["probs"],idx):
            opp=roller_action(native.invert_probs_py(p),FLIP[r["owner"]],r,x)
            optimal.append(-opp[1])
        assert np.max(np.asarray(optimal)-raw)<2e-6
        scores[name]={}
        for case,pred in (("raw",raw),("optimal",optimal)):
            est=np.clip(pred,f["hard_lower"],f["hard_upper"])
            scores[name][case]={group:metrics(est[mask],y[mask],ref[mask],w[mask]) for group,mask in masks.items()}
        print(name,[(case,round(scores[name][case]["all"]["vig_rmse"],6),
                    round(scores[name][case]["standard"]["vig_rmse"],6)) for case in ("raw","optimal")])
    dump(run/"perspective_frozen_life.json",scores)


if __name__=="__main__":
    with threadpool_limits(2):
        run_study(DEFAULT_RUN)
