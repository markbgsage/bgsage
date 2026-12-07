"""Replay the frozen model through the two public research inference perspectives."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from population_inference import FLIP_OWNER, evaluate, native, winner_cf
from population_compare import RUN, forecasts, ordered_labels, rms
from population_model_inputs import read_rows
from benchmark import dump, sha
from features import OWNERS, _endpoints


def rollout_janowski_envelope(r, label):
    """Exact extrema with one shared x in [0,1]; root action can change inside the interval."""
    probs=label["rollout_probs"]
    value=r["cube_value"]
    dead,live=_endpoints(probs,value,OWNERS[r["owner"]],0,0,False,r["jacoby"])
    if not r["can_offer"]:
        return sorted((dead,live))
    take0,take1=_endpoints(probs,2*value,OWNERS["opponent"],0,0,False,False)
    lines=[(dead,live-dead),(1.,0.),(2*take0,2*(take1-take0))]
    if r["beaver"]:
        lines.append((4*take0,4*(take1-take0)))
    knots=[0.,1.]
    for i,(a,b) in enumerate(lines):
        for c,d in lines[:i]:
            if abs(b-d)>1e-12:
                x=(c-a)/(b-d)
                if 0.<x<1.:
                    knots.append(x)
    values=[]
    for x in knots:
        nd,*responses=[a+b*x for a,b in lines]
        values.append(max(nd,min(responses)))
    return min(values),max(values)


def verify(run):
    out=run/"selection"
    choice=json.loads((out/"selection.json").read_bytes())
    if sha(out/"winner.pkl")!=choice["package_sha256"]:
        raise ValueError("Package hash differs from validation lock")
    with (out/"winner.pkl").open("rb") as stream:
        fit=pickle.load(stream)
    rows=read_rows(run/"draw.jsonl")
    with np.load(run/"models"/"features.npz",allow_pickle=False) as pack:
        f=dict(pack)
    with np.load(run/"checker_view"/"features.npz",allow_pickle=False) as pack:
        parent=dict(pack)
    models,hashes=forecasts(run,rows)
    assert hashes==choice["prediction_sha256"]
    errors={}
    for name,forecast in models.items():
        cf=forecast["cf"]
        errors[name]=float(max(0.,np.max(cf-f["hi"]),np.max(f["lo"]-cf)))
        if name!="production" and errors[name]>2e-6:
            raise ValueError(f"{name} violated the fitted bounds by {errors[name]}")
    # Sample throughout the entire frozen draw, including all three ownership states.
    ids=np.arange(0,len(rows),13)
    source=[rows[i] for i in ids]
    opposite=[dict(r,board=native.flip_board(r["board"]),perspective="post_move",owner=FLIP_OWNER[r["owner"]],
                   parent_board=r["predecessor"]["parent_board"]) for r in source]
    direct=evaluate(source,fit)
    flipped=evaluate(opposite,fit)
    checker=evaluate(opposite,fit,use_checker_parent=True)
    keys=("cubeless","vig","cubeful")
    sign_error=max(abs(a[k]+b[k]) for a,b in zip(direct,flipped) for k in keys)
    replay=np.array([a["cubeful"] for a in direct])-models[choice["winner"]]["cf"][ids]
    parent_error=np.array([a["cubeful"] for a in checker])+winner_cf(fit,parent)[ids]
    addition_error=max(abs(r["cubeless"]+r["vig"]-r["cubeful"]) for r in (*direct,*flipped,*checker))
    assert max(np.max(abs(replay)),np.max(abs(parent_error)),sign_error,addition_error)<2e-6
    for mult,point,n in [(1,12,5),(2,12,15),(3,3,15)]:
        board=[0]*26
        board[point]=-n
        for own,cv,prize in [("centered",1,1),("player",2,mult),("opponent",2,mult)]:
            position=dict(board=board,owner=own,cube_value=cv,perspective="post_move")
            a,b=evaluate([position,dict(position,board=native.flip_board(board),owner=FLIP_OWNER[own],
                                         perspective="pre_roll")],fit)
            assert (a["cubeless"],a["cubeful"],b["cubeless"],b["cubeful"])==(mult,prize,-mult,-prize)
    train=ordered_labels(run,rows,"train")
    y=np.array([r["target_vig"] for r in train])
    in_train=np.array([r["split"]=="train" for r in rows])
    owner=f["owner"][in_train]
    chance=f["bounded_probs"][in_train,0]
    race=f["race"][in_train].astype(bool)
    subsets={"all":np.ones(len(y),bool),"centered":owner==0,"roller_owns":owner==1,"opponent_owns":owner==2,
             "race":race,"contact":~race}
    for index,label in enumerate(("centered","roller_owns","opponent_owns")):
        for lo,hi in [(0,.25),(.25,.5),(.5,.75),(.75,1.01)]:
            subsets[f"{label}_win_{lo}_{hi}"]=(owner==index)&(chance>=lo)&(chance<hi)
    dist={key:dict(n=int(m.sum()),mean=float(np.mean(y[m])),rms=rms(y[m]),
                   p10_p50_p90=np.quantile(y[m],[.1,.5,.9]).tolist()) for key,m in subsets.items() if m.any()}
    test_rows=[r for r in rows if r["split"]=="test"]
    labels=ordered_labels(run,rows,"test")
    lo,hi=np.array([rollout_janowski_envelope(r,label) for r,label in zip(test_rows,labels)]).T
    truth=np.array([l["target_cf"] for l in labels])
    gap=np.maximum.reduce([lo-truth,truth-hi,np.zeros_like(truth)])
    worst=int(np.argmax(gap))
    envelope=dict(n=len(gap),outside_by_005=int(sum(gap>.005)),outside_by_020=int(sum(gap>.020)),
                  max_excess=gap[worst],rms_excess=rms(gap),worst_id=test_rows[worst]["id"],
                  worst_cf=truth[worst],worst_lo=lo[worst],worst_hi=hi[worst],
                  worst_rollout_vig_se=labels[worst]["vig_se"])
    dump(out/"verification.json",dict(checked_pairs=len(ids),checked_terminal_states=18,
         max_fit_replay_error=np.max(abs(replay)),max_parent_replay_error=np.max(abs(parent_error)),
         max_perspective_sum_abs=sign_error,max_addition_error=addition_error,
         max_prediction_bound_excess=errors,training_vig_distribution=dist,
         test_janowski_envelope_using_cubeless_rollout_probabilities=envelope))
    print("Verified",len(ids),"nonterminal perspective pairs, parent-routed predictions and 18 terminal cases.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    with threadpool_limits(1):
        verify(parser.parse_args().run)
