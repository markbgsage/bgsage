"""Compare the two public S11R3 scalar 1P estimators against paired rollout vig."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from fit_janowski_life import ARCHIVE, DEFAULT_OUTPUT, MODEL, SCENARIOS, load_native, read_locked, split_rows
from janowski_fit_audit import intervals, rmse


def compare(runtime, branch, turns, targets, rule, frame):
    native, janowski, _, _, _ = runtime
    away1, away2 = SCENARIOS[rule]
    on = rule == "money_on"
    errors, wrong, regret = [], [], []
    max_probability_delta, differing_anchors = 0., 0
    tags, game_ids = [], []
    for row, ref in zip(turns, targets, strict=True):
        if row["id"] != ref["id"] or ref["scenario"] != rule:
            raise ValueError("Mismatched rollout target")
        decisions = [engine.cube_action(row["board"], row["cube_value"], row["owner"],
                                       away1=away1, away2=away2, jacoby=on, beaver=on)
                     for engine in (janowski, branch)]
        probability = [d.probs.to_list() for d in decisions]
        delta = max(abs(a-b) for a,b in zip(*probability, strict=True))
        max_probability_delta = max(delta,max_probability_delta)
        differing_anchors += int(delta > 2.e-6)
        anchors = [native.cubeless_equity(p) for p in probability]
        if away1:
            score = (away1, away2, row["cube_value"], False)
            anchors = [native.mwc2eq(native.cubeless_mwc(p,*score),*score) for p in probability]
        if abs(decisions[1].cubeless_equity - anchors[1]) > 2.e-6:
            raise ValueError("Scalar branch_net uses a different cubeless anchor")
        errors.append([d.optimal_equity-cl-ref["vig"] for d,cl in zip(decisions,anchors,strict=True)])
        # DT in the rollout ledger is ordinary acceptance in current-stake units.
        if ref["legal"]:
            offer = min(1., ref["dt"], 2.*ref["dt"] if on else ref["dt"])
            if abs(max(ref["nd"], offer)-ref["cf"]) > 2.e-6:
                raise ValueError("Inconsistent optimal rollout action")
            wrong.append([d.should_double != ref["double"] for d in decisions])
            regret.append([abs(offer-ref["nd"]) * w for w in wrong[-1]])
        tags.append(native.is_race(row["board"]))
        game_ids.append(frame[row["group"]])
    e = np.array(errors)
    race = np.array(tags)
    ids = np.array(game_ids)
    masks = {k:m for k,m in (("all", np.ones(len(e), bool)), ("contact", ~race), ("race", race)) if m.any()}
    ci = intervals(ids, len(frame), ([e[:,0]]*len(masks), [e[:,1]]*len(masks)), list(masks.values()))
    metrics = {name:dict(n=int(mask.sum()), janowski=rmse(e[mask,0]), branch_net=rmse(e[mask,1]),
                         difference95=bound.tolist()) for (name,mask),bound in zip(masks.items(),ci,strict=True)}
    return dict(vig_rmse=metrics, legal_offers=len(wrong), max_probability_delta=max_probability_delta,
                differing_probability_rows=differing_anchors,
                wrong_offers=dict(zip(("janowski","branch_net"),map(int,np.sum(wrong, axis=0)),strict=True)),
                mean_offer_regret_per_legal_turn=dict(zip(("janowski","branch_net"),np.mean(regret, axis=0),strict=True)))


def main(args):
    runtime = load_native(args.build)
    from bgsage import BgBotAnalyzer
    branch = BgBotAnalyzer(weights=runtime[2], cube_vig="branch_net", parallel_threads=1)
    turns, _ = split_rows("test")
    manifest = json.loads((ARCHIVE / "manifest.json").read_bytes())
    refs = {(r["id"],r["scenario"]):r for r in read_locked(args.references,manifest["occurrence_references_sha256"])}
    if len(refs) != 20000:
        raise ValueError("Incomplete benchmark")
    frame = {f"large-test/{i:03d}":i-1 for i in range(1,1601)}
    fresh_info = json.loads((DEFAULT_OUTPUT / "race_confirmation_manifest.json").read_bytes())
    fresh = read_locked(DEFAULT_OUTPUT/"race_confirmation.jsonl.gz",fresh_info["labels_sha256"])
    fresh_frame = {f"{kind}/{i:03d}":offset+i-1 for kind,size,offset in
                   (("confirmation",512,0),("replication",128,512)) for i in range(1,size+1)}
    report = dict(model=MODEL, method="Public scalar 1P. S11R3 checker probabilities, score-normalized fixed-stake anchor, original occurrence weights. Paired 95% game-cluster intervals for branch_net RMSE minus Janowski RMSE, 10000 draws.", benchmark={}, fresh_races={})
    with threadpool_limits(limits=1):
        for rule in SCENARIOS:
            target = [refs[r["id"],rule] for r in turns]
            report["benchmark"][rule] = compare(runtime,branch,turns,target,rule,frame)
        for rule in ("money_on","money_off"):
            subset = [r for r in fresh if r["scenario"]==rule]
            report["fresh_races"][rule] = compare(runtime,branch,subset,subset,rule,fresh_frame)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",required=True,type=Path)
    parser.add_argument("--references",required=True,type=Path)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT/"branch_comparison.json")
    main(parser.parse_args())
