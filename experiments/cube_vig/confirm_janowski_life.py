"""Replay the preselected unlimited curve on independent S11R2 rollout panels."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from janowski_fit_audit import (ARCHIVE, DRAW, ROOT, SCENARIOS, exact_races, intervals,
                                legacy_life, open_engine, price_life, race_example,
                                race_panel, read_locked, rmse, verify_default, write)


def heldout_summary(rows, dims, group_count, old, new):
    groups, pips, races = (np.asarray(col) for col in zip(*dims, strict=True))
    groups, races = groups.astype(int), races.astype(bool)
    masks = {"all": np.ones(len(rows), bool), "contact": ~races, "race": races,
             "race_below_15": races & (pips < 15), "race_15_to_60": races & (pips >= 15) & (pips < 60),
             "race_60_plus": races & (pips >= 60)}
    masks = {k:m for k,m in masks.items() if m.any()}
    names = list(masks)
    with threadpool_limits(1):
        ci = intervals(groups,group_count,([old]*len(names),[new]*len(names)),list(masks.values()))
    return {name: dict(n=int(mask.sum()), sampled_games=len(set(groups[mask])),
                       legacy=rmse(old[mask]), calibrated=rmse(new[mask]),
                       delta=rmse(new[mask])-rmse(old[mask]), paired95_delta=q.tolist())
            for (name, mask),q in zip(masks.items(),ci,strict=True)}


def independent_draws():
    records = {}
    fit_states = set()
    for split in ("train","validation","test"):
        folder = DRAW.parents[1]/split
        manifest = json.loads((folder/"manifest.json").read_bytes())
        rows = read_locked(folder/DRAW.name,manifest["outputs"]["draw.jsonl"])
        fit_states.update(r["sampling_state_id"] for r in rows)
    def game_seeds(key, master, count):
        def one(i):
            token=json.dumps([key,master,i],separators=(",",":")).encode()
            return int.from_bytes(hashlib.sha256(token).digest()[:8],"big")
        return {one(i) for i in range(1,count+1)}
    plan=json.loads((DRAW.parents[2]/"cube_vig_population_large/sampling_plan.json").read_bytes())
    old_games=set()
    for p in plan["panels"].values():
        old_games.update(game_seeds(p["game_key"],p["game_seed"],p["game_count"]))
    assert len(old_games)==6400
    for panel in ("confirmation","replication"):
        folder = DRAW.parents[2]/f"cube_vig_population_{panel}"
        sampling = json.loads((folder/"manifest.json").read_bytes())
        label = json.loads((folder/"label_manifest.json").read_bytes())
        rows = read_locked(folder/"benchmark.jsonl.gz",label["outputs"]["dataset.jsonl"])
        p=sampling["protocol"]
        all_panel_games=game_seeds(p.get("game_seed_key",panel+"-game-v1"),p["game_master_seed"],p["game_count"])
        assert all_panel_games.isdisjoint(old_games)
        assert all_panel_games.issuperset({r["seed"] for r in rows})
        old_games.update(all_panel_games)
        assert {r["inverse_probability_weight"] for r in rows} == {sampling["frame"]/len(rows)}
        for r in rows:
            assert r["perspective"] == "pre_roll" and r["jacoby"] and r["beaver"]
            assert r["n_batches"] == 4 and r["n_trials"] == 576
            assert abs(r["target_cf"]-r["target_cl"]-r["target_vig"]) < 1e-6
        records[panel] = rows, dict(source_games=len(sampling["source_games"]),visits=len(rows),
            sampled_games=sampling["sample_games"],game_master_seed=sampling["protocol"]["game_master_seed"],
            labels_sha256=label["outputs"]["dataset.jsonl"],reference_binary=label["reference_protocol"]["native_sha256"],
            naturally_repeated_visits_vs_original_draws=sum(r["sampling_state_id"] in fit_states for r in rows))
    return records,fit_states


def evaluate(runtime, rows, model, group_ids, on):
    native,engine,weights,handles = runtime
    strategy = engine._analyzer._inner._strategy_1ply
    errors = {"legacy":[], "calibrated":[]}
    dims = []
    for r in rows:
        board,stake = r["board"],r["cube_value"]
        pp,op = native.pip_counts(board)
        race = native.is_race(board)
        pips = (pp+op)/2
        x = np.interp(pips,model["knots"],model["values"]) if race else model["contact"]
        dims.append((group_ids[r["group"]],pips,race))
        for name,life in (("legacy",legacy_life(race,pp,op)),("calibrated",x)):
            pred=price_life(native,strategy,weights,board,stake,getattr(native.CubeOwner,r["owner"].upper()),
                            (0,0),on,life)
            errors[name].append(pred["optimal_equity"]-pred["cubeless_equity"]-r["target_vig"])
    return dims,np.array(errors["legacy"]),np.array(errors["calibrated"])


def fresh_races(runtime, fit, path, historical, fit_states, game_ids):
    native=runtime[0]
    manifest=json.loads(path.with_name("race_confirmation_manifest.json").read_bytes())
    rows=read_locked(path,manifest["labels_sha256"])
    rules=("money_on","money_off")
    per_rule={k:[r for r in rows if r["scenario"]==k] for k in rules}
    assert len(rows)==manifest["rows"] and manifest["replicates"]==4 and manifest["trials_per_replicate"]==144
    assert [r["id"] for r in per_rule[rules[0]]] == [r["id"] for r in per_rule[rules[1]]]
    sample=per_rule[rules[0]]
    old_ids={r["id"] for records,_ in historical.values() for r in records}
    old_states={r["sampling_state_id"] for records,_ in historical.values() for r in records}
    assert not old_ids.intersection({r["id"] for r in sample})
    # The compact frame preserves pre-label visit membership, exact state IDs,
    # game seeds and complete board/stake/owner digests for clean-checkout replay.
    def state_digest(row):
        state=[row["board"],row["cube_value"],row["owner"],row.get("can_offer",row.get("legal"))]
        return hashlib.sha256(json.dumps(state,separators=(",",":")).encode()).hexdigest()
    def compact(r):
        return [r["id"],r["sampling_state_id"],r["seed"],state_digest(r)]
    frame_path = path.with_name("race_eligible_frame.jsonl.gz")
    sources=[ROOT/f"logs/cube_vig_population_{panel}/frame.jsonl" for panel in historical]
    if all(p.is_file() for p in sources):
        exact_frame=[]
        for src in sources:
            with src.open() as source:
                for line in source:
                    r=json.loads(line)
                    if r["id"] not in old_ids and native.is_race(r["board"]):
                        assert r["perspective"]=="pre_roll"
                        exact_frame.append(compact(r))
        raw=b"".join((json.dumps(r,separators=(",",":"))+"\n").encode() for r in sorted(exact_frame))
        if not frame_path.exists():
            frame_path.write_bytes(gzip.compress(raw,mtime=0))
        if gzip.decompress(frame_path.read_bytes())!=raw:
            raise ValueError("Compact frame differs from the independent source-game verification")
    raw=gzip.decompress(frame_path.read_bytes())
    entries=list(map(json.loads,raw.splitlines()))
    frame={r[0]:r for r in entries}
    assert len(frame)==len(entries) and set(frame).isdisjoint(old_ids)
    ordered=sorted(frame,key=lambda key:hashlib.sha256(("janowski-confirm-v1/"+key).encode()).digest())
    assert [r["id"] for r in sample]==ordered[:len(sample)]
    assert len(sample)==1600 and len({r["id"] for r in sample})==len(sample)
    for r in rows:
        _,state,seed,digest=frame[r["id"]]
        assert native.is_race(r["board"]) and r["id"].startswith(r["group"]+"/")
        assert r["state"]==state and r["seed"]==seed and state_digest(r)==digest
        assert not r["dead"] and abs(r["cf"]-r["cl"]-r["vig"]) < 1e-7
        dt=r["dt"]
        if r["legal"]:
            offer=min(1.,dt,2*dt) if r["scenario"]=="money_on" else min(1.,dt)
            assert abs(max(r["nd"],offer)-r["cf"])<1e-7
        else:
            assert dt is None and abs(r["nd"]-r["cf"])<1e-7
        r["target_vig"]=r["vig"]
    errors=[]
    result=dict(labels_sha256=manifest["labels_sha256"], frame_sha256=hashlib.sha256(raw).hexdigest(),
                source_games=len(game_ids), eligible_unseen_race_visits=len(frame),
                draw_probability=len(sample)/len(frame), sampled_games=len({r["group"] for r in sample}),
                draws=len(sample),distinct_states=len({r["state"] for r in sample}),native_reference=manifest["submission"]["linux_engine"],
                repeats=dict(visits_matching_fit_validation_or_primary_test=sum(r["state"] in fit_states for r in sample),
                             visits_matching_historical_panels=sum(r["state"] in old_states for r in sample)),
                seed_and_board_audit="Independent game-seed schedules versus all 6,400 original games; native race geometry, full input identities and SHA-ranked sampling verified against both original frames.")
    for k in rules:
        dims,old,new=evaluate(runtime,per_rule[k],fit,game_ids,k==rules[0])
        result[k]=heldout_summary(sample,dims,len(game_ids),old,new)
        errors.append([old,new])
    old,new=np.sqrt(np.mean(np.square(errors),axis=0))
    result["pooled"]=heldout_summary(sample,dims,len(game_ids),old,new)
    return result


def main(args):
    fit=json.loads(args.fit.read_bytes())["models"]["two_rule_classes"]["rule_classes"]["unlimited"]
    runtime=open_engine(args.build)
    native,engine,weights,handles=runtime
    exact,fixed_stake=exact_races(native)
    strategy=engine._analyzer._inner._strategy_1ply
    result=dict(frozen_joint_fit_sha256=hashlib.sha256(args.fit.read_bytes()).hexdigest(),
        parameters={k:fit[k] for k in ("contact","knots","values")},
        reference_policy="Two-ply S11R2 cubeful vs independent fixed-stake full-game rollouts. The historical draws use the pre-bounds engine.",
        interval="10,000 paired whole-game bootstrap replicates; delta is calibrated minus legacy.",
        canonical_bearoff=race_example(native,strategy,weights,fit,exact,fixed_stake),
        small_bearoff_panel=race_panel(native,strategy,weights,fit,exact),historical={})
    records,fit_states=independent_draws()
    pooled_rows, group_ids = [], {}
    for panel,(rows,meta) in records.items():
        prefix=rows[0]["group"].split("/")[0]
        ids={f"{prefix}/{i:03d}":i-1 for i in range(1,meta["source_games"]+1)}
        d,old,new=evaluate(runtime,rows,fit,ids,True)
        meta["results"]=heldout_summary(rows,d,len(ids),old,new)
        result["historical"][panel]=meta
        pooled_rows.extend(rows)
        offset=len(group_ids)
        group_ids.update({k:v+offset for k,v in ids.items()})
    d,old,new=evaluate(runtime,pooled_rows,fit,group_ids,True)
    result["historical"]["pooled_visits"]=heldout_summary(pooled_rows,d,len(group_ids),old,new)
    if args.fresh:
        result["bounded_race_confirmation"]=fresh_races(runtime,fit,args.fresh,records,fit_states,group_ids)
    if args.verify_default:
        lock=json.loads((ARCHIVE/"manifest.json").read_bytes())
        rows=read_locked(DRAW,lock["prediction_locks"]["test"]["draw_sha256"])
        stock={(p["id"],p["scenario"]):p for p in read_locked(args.stock,
               json.loads(args.stock.with_suffix(".audit.json").read_bytes())["baseline_decompressed_sha256"])}
        projection={}
        for row in rows:
            pp,op=native.pip_counts(row["board"])
            race=native.is_race(row["board"])
            x=float(np.interp((pp+op)/2,fit["knots"],fit["values"])) if race else fit["contact"]
            for setting,(a,b) in SCENARIOS.items():
                life=legacy_life(race,pp,op) if a else x
                on=setting=="money_on"
                r=price_life(native,strategy,weights,row["board"],row["cube_value"],
                             getattr(native.CubeOwner,row["owner"].upper()),(a,b),on,life)
                cl=stock[row["id"],setting]["cl"]
                projection[row["id"],setting,"fitted"]=dict(x=life,cl=cl,cf=r["optimal_equity"],
                    vig=r["optimal_equity"]-cl,nd=r["equity_nd"],dp=r["equity_dp"],effective_dt=r["equity_dt"],
                    double=r["should_double"],take=r["should_take"],beaver=r["is_beaver"])
        result["automatic_janowski"]=verify_default(native,engine,rows,projection)
    write(args.output,result)
    print(json.dumps(result["historical"]["pooled_visits"]))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=ROOT/"build_msvc")
    parser.add_argument("--fit",type=Path,default=ARCHIVE.parent/"artifacts_janowski_life/joint_fit.json")
    parser.add_argument("--output",type=Path,default=ARCHIVE.parent/"artifacts_janowski_life/confirmation.json")
    parser.add_argument("--stock",type=Path,default=ROOT/"logs/cube_vig_janowski_fit/audit/stock.jsonl.gz")
    parser.add_argument("--verify-default",action="store_true",help="Compare every public cube decision with the shipped unlimited fit or original match curve.")
    parser.add_argument("--fresh",type=Path,help="Use the two-rule bounded race confirmation labels and original game frames.")
    main(parser.parse_args())
