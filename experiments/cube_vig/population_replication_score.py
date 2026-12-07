"""Evaluate frozen primary fits on an independently generated current-policy population."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import dump, sha
from population_compare import RUN, ordered_labels, package, paired_interval, rms
from population_inference import winner_cf
from population_model_inputs import build_inputs, read_rows


def freeze(run, fresh):
    selection = run / "selection"
    choice = json.loads((selection / "selection.json").read_bytes())
    if sha(selection / "winner.pkl") != choice["package_sha256"]:
        raise ValueError("Validation-selected model changed")
    rows = read_rows(fresh / "draw.jsonl")
    f = build_inputs(rows)
    outcomes = {}
    for name in choice["validation_rmse"]:
        if name == choice["winner"]:
            with (selection / "winner.pkl").open("rb") as stream:
                model = pickle.load(stream)
        else:
            model = package(run, name)
        outcomes[name] = winner_cf(model, f)
    record = dict(selection_sha256=sha(selection / "selection.json"),
                  draw_sha256=sha(fresh / "draw.jsonl"), winner=choice["winner"],
                  rows=[dict(id=r["id"], cl=float(f["cl"][i]),
                             cf={name:float(values[i]) for name,values in outcomes.items()})
                        for i,r in enumerate(rows)])
    path = fresh / "forecasts.json"
    if path.exists() and json.loads(path.read_bytes()) != record:
        raise ValueError("Frozen replication predictions differ")
    dump(path, record)
    print("Frozen independent forecasts on",len(rows),"turns.")


def score(run, fresh):
    forecast = json.loads((fresh / "forecasts.json").read_bytes())
    if (forecast["draw_sha256"] != sha(fresh / "draw.jsonl") or
            forecast["selection_sha256"] != sha(run / "selection" / "selection.json")):
        raise ValueError("Frozen draw or model selection changed")
    rows = read_rows(fresh / "draw.jsonl")
    references = ordered_labels(fresh, rows, "test")
    pred = forecast["rows"]
    if [r["id"] for r in pred] != [r["id"] for r in references]:
        raise ValueError("Draw and rollout identities differ")
    games = [r["group"] for r in rows]
    population = [r["group"] for r in read_rows(fresh / "frame.jsonl")]
    y, cf = (np.array([r[key] for r in references]) for key in ("target_vig","target_cf"))
    cl = np.array([r["cl"] for r in pred])
    errors = {name:np.array([r["cf"][name] for r in pred])-cl-y for name in pred[0]["cf"]}
    stats = {name:dict(vig_rmse=rms(err), vig_mae=np.abs(err).mean(), bias=err.mean(),
                       cf_rmse=rms(err+cl+y-cf),
                       improvement_vs_production_ci95=paired_interval(games,population,errors["production"],err),
                       excess_over_validation_winner_ci95=paired_interval(games,population,err,errors[forecast["winner"]]))
             for name,err in errors.items()}
    from features import native
    race=np.array([native.is_race(r["board"]) for r in rows])
    cuts={}
    for label,m in (("race",race),("contact",~race)):
        base,selected=(errors[key][m] for key in ("production",forecast["winner"]))
        cuts[label]=dict(n=int(m.sum()),production_vig_rmse=rms(base),winner_vig_rmse=rms(selected),
                         improvement_ci95=paired_interval(np.array(games)[m],population,base,selected))
    dump(fresh / "scores.json",dict(winner=forecast["winner"],n=len(rows),games=len(set(games)),
         frame_games=len(set(population)), scores=stats,groups=cuts,rms_label_se=rms(np.array([r["vig_se"] for r in references])),
         reference_sha256=sha(fresh / "labels" / "labels.jsonl"),predictions_sha256=sha(fresh / "forecasts.json")))
    print("Validation choice on independent games:",forecast["winner"],stats[forecast["winner"]])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","score"))
    parser.add_argument("--run",type=Path,default=RUN)
    parser.add_argument("--fresh",type=Path,default=RUN.parent/"cube_vig_population_replication")
    args=parser.parse_args()
    with threadpool_limits(1):
        (freeze if args.command=="freeze" else score)(args.run,args.fresh)
