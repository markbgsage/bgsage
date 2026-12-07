"""Compare original and bounded estimators on the paired corrected-engine reference."""
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from population_bounded_score import compare, dump, OLD, OUT as BOUNDED, read, REPO, sha

ROOT = REPO / "logs/cube_vig_population_bounded_refresh"


def magnitudes(a):
    a = np.asarray(a)
    return dict(mean=float(np.mean(a)), rms=float((a@a/len(a))**.5),
                median_abs=float(np.median(abs(a))), p95_abs=float(np.quantile(abs(a),.95)),
                max_abs=float(np.max(abs(a))))


def target_changes(split):
    rows = read(ROOT/split/"draw.jsonl")
    old,new = [read(run/split/"labels/labels.jsonl") for run in (OLD,ROOT)]
    if not all([r["id"] for r in panel] == [r["id"] for r in rows] for panel in (old,new)):
        raise ValueError("Paired reference identities differ")
    subsets = {"all":np.ones(len(rows),bool),
               "physical_race":np.array([r["race"] for r in read(BOUNDED/"models"/(split+"_predictions.jsonl"))])}
    subsets["contact"]=~subsets["physical_race"]
    masks = []
    for est in (old,new):
        p,gw,bw,gl,bl = np.array([r["rollout_probs"] for r in est]).T
        board = np.array([r["board"] for r in rows])
        off = np.maximum(0,board[:,1:25]).sum(axis=1)+board[:,25] < 15
        opp_off = -np.minimum(0,board[:,1:25]).sum(axis=1)+board[:,0] < 15
        out_range = (p< -1e-6)|(p>1+1e-6)|(gw>p+1e-6)|(bw>gw+1e-6)|(gl>1-p+1e-6)|(bl>gl+1e-6)|(bl< -1e-6)|(bw< -1e-6)
        invalid_g = (off & (abs(gl)>1e-6))|(opp_off & (abs(gw)>1e-6))
        invalid_bg = ((off | (subsets["physical_race"] & (board[:,25]==0) & (board[:,19:25]<=0).all(axis=1))) & (abs(bl)>1e-6))
        invalid_bg |= ((opp_off | (subsets["physical_race"] & (board[:,0]==0) & (board[:,1:7]>=0).all(axis=1))) & (abs(bw)>1e-6))
        masks.append(dict(cumulative=out_range, impossible_gammon=invalid_g, impossible_backgammon=invalid_bg,
                          any=out_range|invalid_g|invalid_bg))
    changes = {}
    for sub, m in subsets.items():
        deltas = {k:np.array([b[k]-a[k] for a,b in zip(old,new,strict=True)])[m]
                  for k in ("target_cl","target_cf","target_vig")}
        ranks = np.argsort(-abs(deltas["target_vig"]))[:3]
        indices = np.flatnonzero(m)
        changes[sub] = dict(n=int(m.sum()), delta_new_minus_old={k:magnitudes(a) for k,a in deltas.items()},
            root_action_changed=sum(old[i]["root_action"]!=new[i]["root_action"] for i in indices),
            most_changed_vigs=[dict(id=rows[i]["id"],old=old[i]["target_vig"],new=new[i]["target_vig"])
                              for i in indices[ranks]],
            probability_violations={label:{k:int(mask[m].sum()) for k,mask in bad.items()}
                                    for label,bad in zip(("original","refreshed"),masks,strict=True)})
    return changes


def cash(rows, truth, data):
    legal = np.array([r["can_offer"] for r in rows])
    rows = [r for i,r in enumerate(rows) if legal[i]]
    refs = [r for i,r in enumerate(truth) if legal[i]]
    offers = np.array([r["root_action"]!="nd" for r in refs])
    ref_pass = np.array([r["equity_dt"]>1 for r in refs])
    ref_dt = np.array([r["equity_dt"] for r in refs])
    candidates = {}
    for treatment, f in data.items():
        f = [r for i,r in enumerate(f) if legal[i]]
        for name, sample in f[0]["models"].items():
            if "dt" not in sample: continue
            model = [r["models"][name] for r in f]
            pred_dt = np.array([r["dt"] for r in model])
            pred_nd = np.array([r["nd"] for r in model])
            pred_offer = np.minimum(1,np.minimum(pred_dt,2*pred_dt))>pred_nd
            pred_pass = pred_dt>1.
            cash = pred_offer & pred_pass
            true_cash = offers & ref_pass
            # Regret from making the opposite pass/continue decision on reference
            # double positions, allowing beavers when the receiver continues.
            actual_continue = np.minimum(ref_dt,2*ref_dt)
            response_regret = np.where(pred_pass,1.,actual_continue)-np.minimum(1.,actual_continue)
            candidates.setdefault(treatment,{})[name]=dict(cashes=int(cash.sum()),
                missed_reference_cashes=int((true_cash&~cash).sum()),
                false_cashes=int((cash&~true_cash).sum()),
                pass_take_disagreements_given_reference_offers=int(((pred_pass!=ref_pass)&offers).sum()),
                mean_receiver_pass_take_loss_given_reference_offers=float(response_regret[offers].mean()))
    return dict(legal_offer_turns=len(rows),reference_offers=int(offers.sum()),
                reference_cashes=int((offers&ref_pass).sum()), by_treatment=candidates)


def main():
    lock = json.loads((ROOT/"models/lock.json").read_bytes())
    old = json.loads((OLD/"models/lock.json").read_bytes())
    labels = ROOT/"test/labels/labels.jsonl"
    result = compare(lock, old, labels, ROOT)
    result["reference_changes"] = {s:target_changes(s) for s in ("validation","train","test")}
    pred = {t:read(f/"test_predictions.jsonl") for t,f in {
        "bounded_refit":ROOT/"models","bounded_frozen":ROOT/"models/frozen",
        "bounded_old_targets":BOUNDED/"models","original":OLD/"models"}.items()}
    pred["public_api"] = read(BOUNDED/"public_api_test_predictions.jsonl")
    result["cash_decisions"] = cash(read(ROOT/"test/draw.jsonl"),read(labels),pred)
    focal = "large-test/1167/turn/83/cube"
    result["1167_turn_83"] = {
        "references":{t:next(r for r in read(run/"test/labels/labels.jsonl") if r["id"]==focal)
                      for t,run in (("original",OLD),("refreshed",ROOT))},
        "predictions":{t:next(r for r in panel if r["id"]==focal) for t,panel in pred.items()}}
    result["test_reference_precision"]=json.loads((ROOT/"test/labels/reference_quality.json").read_bytes())
    result["refresh_attestation"]={k:sha(ROOT/"aws"/file) for k,file in {
        "plan":"cloud_plan.jsonl","worker_identity":"accepted_identity.json","pilot_parity":"parity.json"}.items()}
    dump(ROOT/"scores.json",result)
    print("Fresh validation chose",lock["winner"])
    for t,models in result["scopes"]["all"]["scores"].items():
        print(t,{m:round(score["vig_rmse"],6) for m,score in models.items()})


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
