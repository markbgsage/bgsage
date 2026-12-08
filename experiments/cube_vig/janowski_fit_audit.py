"""Check the S11R3 Janowski fit independently against rollout labels and native decisions.

Use the pooled reference ledger from archive_rule_transfer.py replay. Run
prepare to capture the historical public outputs and native branch endpoints,
then score after fit_janowski_life.py test has written both models' forecasts.
"""
import argparse
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from itertools import combinations_with_replacement
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from verify_native_rule_transfer import ARCHIVE, DRAW, ROOT, SCENARIOS, read_locked


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def open_engine(build):
    build = build.resolve()
    sys.path[:0] = [str(build), str(ROOT / "python")]
    if os.name == "nt":
        dirs = [build]
        if cuda := os.environ.get("CUDA_PATH"):
            dirs.extend([Path(cuda) / "bin", Path(cuda) / "bin/x64"])
        handles = [os.add_dll_directory(str(d)) for d in dirs if d.is_dir()]
    else:
        handles = []
    import bgbot_cpp
    from bgsage import BgBotAnalyzer, WeightConfig
    assert Path(bgbot_cpp.__file__).resolve().parent == build
    weights = WeightConfig.from_model("stage11r3")
    engine = BgBotAnalyzer(weights=weights, eval_level="1ply", cube_vig="janowski", parallel_threads=1)
    return bgbot_cpp, engine, weights, handles


def legacy_life(race, pp, op):
    if not race:
        return float(np.float32(.68))
    mean_pips = np.float32((pp + op) / 2)
    x = np.float32(.55) + np.float32(.00125) * mean_pips
    return float(np.clip(x,np.float32(.6),np.float32(.7)))


def exact_races(native):
    # Only single wins/losses are possible with checkers already off on both sides.
    # Cache acyclic positions in units of the running stake. A taker keeps the cube.
    @lru_cache(maxsize=None)
    def nd(b, owner):
        score = Fraction()
        for d1 in range(1,7):
            for d2 in range(1,d1+1):
                moves = native.possible_moves(b,d1,d2)
                assert moves
                other_owner = None if owner is None else -owner
                best = max(Fraction(1) if not any(n>0 for n in m) else
                           -optimal(tuple(native.flip_board(m)),other_owner) for m in moves)
                score += (1 if d1 == d2 else 2)*best
        return score/36

    @lru_cache(maxsize=None)
    def optimal(b, owner):
        if owner in (-1, None):
            return nd(b,owner)
        ordinary = 2*nd(b,-1)
        return max(nd(b,owner),min(Fraction(1),ordinary,2*ordinary))

    def branches(board, owner):
        return nd(tuple(board),owner), 2*nd(tuple(board),-1)
    return branches, lambda board: nd(tuple(board), None)


def price_life(native, strategy, weights, board, cube, owner, away, jacoby, x):
    return native.evaluate_cube_decision_unified(board,cube,owner,weights.strategy_type,(),(),
        *away,False,float(x),jacoby,jacoby,0,None,strategy)


def race_example(native, strategy, weights, model, exact, fixed_stake):
    board = [0] * 26
    board[1] = board[6] = 1
    board[20] = board[24] = -1
    pp,op = native.pip_counts(board)
    dist = (pp+op)/2
    low = legacy_life(True,pp,op)
    x = float(np.interp(dist,model["knots"],model["values"]))
    lives = {"legacy":low,"fitted":x,"dead":0.,"fully_live":1.}
    result = {}
    for name,life in lives.items():
        p = price_life(native,strategy,weights,board,2,native.CubeOwner.PLAYER,(0,0),True,life)
        result[name] = dict(x=life,nd=p["equity_nd"],dt=p["equity_dt"],double=p["should_double"])
    nd,dt = exact(board,1)
    cl = fixed_stake(board)
    exact_probs = [float((cl+1)/2),0.,0.,0.,0.]
    def exact_probability_branches(life):
        p = native.cube_decision_1ply(exact_probs,2,native.CubeOwner.PLAYER,life,0,0,False,True)
        return p.equity_nd,p.equity_dt
    d,l=exact_probability_branches(0.),exact_probability_branches(1.)
    fixed_prob_x={key:(float(eq)-d[i])/(l[i]-d[i]) for i,(key,eq) in enumerate((("nd",nd),("dt",dt)))}
    return dict(board=board,stake=2,owner="player",roller_pips=pp,opponent_pips=op,
        exact=dict(nd=str(nd),dt=str(dt),cl=str(cl),nd_decimal=float(nd),dt_decimal=float(dt),double=min(1,dt)>nd),
        implied_x_with_exact_cubeless_probabilities=fixed_prob_x,
        per_life=result,implied_branch_x={key:(float(eq)-result["dead"][key])/(result["fully_live"][key]-result["dead"][key])
                for key,eq in (("nd",nd),("dt",dt)) if abs(result["fully_live"][key]-result["dead"][key])>1e-8})


def race_panel(native, strategy, weights, model, exact):
    # All legal arrangements of one or two remaining checkers in each home
    # board, each unique state at equal weight. This is a stress test only.
    homes = [(p,) for p in range(1,7)] + list(combinations_with_replacement(range(1,7),2))
    rows = []
    for own in homes:
        for other in homes:
            board = [0]*26
            for p in own:
                board[p] += 1
            for p in other:
                board[25-p] -= 1
            dist = (sum(own)+sum(other))/2
            for owner,name in ((1,"PLAYER"),(0,"CENTERED")):
                stake = 2 if owner else 1
                nd,dt = map(float,exact(board,owner))
                offer = min(1.,dt,2*dt)
                x = float(np.interp(dist,model["knots"],model["values"]))
                row = {}
                for label,value in (("legacy",legacy_life(True,sum(own),sum(other))),("fitted",x)):
                    p = price_life(native,strategy,weights,board,stake,getattr(native.CubeOwner,name),(0,0),True,value)
                    chosen = offer if p["should_double"] else nd
                    regret = max(nd,offer)-chosen
                    row[label] = (regret,p["optimal_equity"]-max(nd,offer))
                rows.append(row)
    out = {}
    for label in ("legacy","fitted"):
        regret,error = np.array([r[label] for r in rows]).T
        out[label] = dict(mean_offer_regret=float(regret.mean()),max_offer_regret=float(regret.max()),
                          wrong_offer=int(sum(regret>1e-8)),cf_rmse=float(np.sqrt(np.mean(error**2))))
    return dict(uniform_states=len(rows),home_checkers_per_side=[1,2],legal_cube_owners=["centered","player"],
                exact="all 21 dice, exhaustive legal moves, exact rational perfect-information cube/checker recursion",
                results=out)


def data(ledger):
    lock = json.loads((ARCHIVE / "manifest.json").read_bytes())
    splits = {}
    audits = {}
    for name in ("train", "validation", "test"):
        folder = DRAW.parents[1] / name
        sampling = json.loads((folder / "manifest.json").read_bytes())
        rows = read_locked(folder / DRAW.name, lock["prediction_locks"][name]["draw_sha256"])
        assert all(row["perspective"] == "pre_roll" and row["split"] == name for row in rows)
        assert len({row["id"] for row in rows}) == sampling["draw"] == len(rows)
        assert {row["inverse_probability_weight"] for row in rows} == {sampling["frame"] / len(rows)}
        audits[name] = dict(turns=len(rows), population_turns=sampling["frame"],
            population_games=sampling["source_game_count"], sampled_games=sampling["sample_games"],
            distinct_states=sampling["distinct_states"], common_sampling_weight=rows[0]["inverse_probability_weight"])
        splits[name] = rows
    seeds = [{r["seed"] for r in rows} for rows in splits.values()]
    assert all(not seeds[a].intersection(seeds[b]) for a in range(3) for b in range(a))
    rows = splits["test"]
    test_states = {r["sampling_state_id"] for r in rows}
    audits["test_shared_states"] = {split:len(test_states.intersection({r["sampling_state_id"] for r in splits[split]}))
                                   for split in ("train","validation")}
    refs = read_locked(ledger, lock["occurrence_references_sha256"])
    lookup = {(r["id"],r["scenario"]):r for r in refs}
    assert len(lookup) == len(refs) == len(rows)*len(SCENARIOS)
    for ref in refs:
        ordinary = ref["dt"]
        assert ref["legal"] == (ordinary is not None)
        if ordinary is None:
            expected = ref["nd"]
        else:
            effective = min(ordinary, 2*ordinary) if ref["scenario"] == "money_on" else ordinary
            expected = max(ref["nd"], min(1., effective))
        assert abs(expected-ref["cf"]) < 2e-6 and abs(ref["cf"]-ref["cl"]-ref["vig"]) < 2e-6
        if ref["dead"]:
            assert abs(ref["vig"]) < 2e-6
    return rows, lookup, audits, lock


def prepare(args):
    native, engine, weights, handles = open_engine(args.build)
    rows, labels, audit, lock = data(args.ledger)
    max_errors = Counter()
    public_points = {s:[] for s in SCENARIOS}
    disagreement = Counter()
    exact_actions = Counter()
    reference = []
    strategy = engine._analyzer._inner._strategy_1ply
    for r in rows:
        board, stake, owner = r["board"], r["cube_value"], r["owner"]
        enum = getattr(native.CubeOwner, owner.upper())
        race = native.is_race(board)
        pp, op = native.pip_counts(board)
        for s,(a,b) in SCENARIOS.items():
            on = s == "money_on"
            x = legacy_life(race,pp,op)
            res = price_life(native,strategy,weights,board,stake,enum,(a,b),on,x)
            p = res["probs"]
            if s == "money_on":
                # S11 direct checker evaluations describe a mover after their
                # move. Pre-roll probabilities are the opponent's flipped view.
                flipped = native.flip_board(board)
                raw = strategy.evaluate_board(flipped, flipped)["probs"]
                canonical = native.invert_probs_py(raw)
                max_errors["canonical_preroll_probability"] = max(max_errors["canonical_preroll_probability"],
                    max(abs(v-w) for v,w in zip(p,canonical,strict=True)))
            benchmark_cl = (native.mwc2eq(native.cubeless_mwc(p,a,b,stake,False),a,b,stake,False)
                            if a else native.cubeless_equity(p))
            public_points[s].append(abs(res["cubeless_equity"]-benchmark_cl))
            ref = labels[r["id"],s]
            legal = ref["legal"]
            def decision(x):
                d = native.cube_decision_1ply(p, stake, enum, x, a, b, False, on)
                return [d.equity_nd,d.equity_dt]
            dead, live = decision(0.), decision(1.)
            def project(life):
                nd, dt = [d+(l-d)*life for d,l in zip(dead,live)]
                response = min(dt,2*dt) if on else dt
                double = legal and min(1.,response) > nd
                return nd,dt,response,double,min(1.,response) if double else nd
            nd,dt,response,double,cf = project(x)
            for name,error in (("nd",nd-res["equity_nd"]),("effective_dt",response-res["equity_dt"]),("cf",cf-res["optimal_equity"])):
                max_errors[name] = max(max_errors[name],abs(error))
            disagreement[s] += double != res["should_double"]
            # Check the affine branch assumption away from the stock cube life too.
            for test_x in (.17,.49,.83):
                actual = decision(test_x)
                approx = project(test_x)
                max_errors["nd_dt_interpolation"] = max(max_errors["nd_dt_interpolation"],
                    max(abs(actual[j]-approx[j]) for j in (0,1)))
            exact_actions[s] += ref["double"]
            reference.append(dict(id=r["id"],scenario=s,game=r["group"],race=race,roller_pips=pp,
                other_pips=op,p_win=p[0],stock_x=x,nd=res["equity_nd"],dt=dt,effective_dt=res["equity_dt"],
                cf=res["optimal_equity"],cl=benchmark_cl,vig=res["optimal_equity"]-benchmark_cl,
                double=res["should_double"],dead_nd=dead[0],live_nd=live[0],dead_dt=dead[1],live_dt=live[1]))
    as_json = "\n".join(json.dumps(r,separators=(",",":"),allow_nan=False) for r in reference)+"\n"
    args.baseline.parent.mkdir(parents=True,exist_ok=True)
    args.baseline.write_bytes(gzip.compress(as_json.encode(),mtime=0))
    meta = dict(sampling=audit,labels_sha256=lock["occurrence_references_sha256"],model="stage11r3",
        native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        weights={Path(w).name:hashlib.sha256(Path(w).read_bytes()).hexdigest() for w in weights.weight_paths_list},
        baseline_rows=len(reference),baseline_decompressed_sha256=hashlib.sha256(as_json.encode()).hexdigest(),
        native_vs_affine_endpoint_max_abs=dict(max_errors),native_vs_affine_offer_disagreements=dict(disagreement),
        official_cube_offers=dict(exact_actions),public_cubeless_points_vs_score_anchor={
            s:dict(max_abs=max(v),mean_abs=float(np.mean(v))) for s,v in public_points.items()})
    write(args.baseline.with_suffix(".audit.json"),meta)
    print(json.dumps({k:v for k,v in meta.items() if k!="weights"}))


def rmse(e):
    return float(np.sqrt(np.mean(e**2)))


def intervals(groups, frame_size, errors, masks):
    # Draw the same set of source games for all rule settings, methods and
    # masks. Games with zero draws still belong to the original sampling frame.
    columns = []
    for old,new,mask in zip(*errors,masks,strict=True):
        columns.extend(np.bincount(groups[mask],weights=arr[mask],minlength=frame_size)
                       for arr in (np.ones(len(old)),old**2,new**2))
    matrix = np.stack(columns, axis=1)
    rng = np.random.default_rng(81861)
    replicates = []
    for _ in range(40):
        sample = rng.integers(frame_size,size=(250,frame_size))
        weights = np.bincount((sample+np.arange(250)[:,None]*frame_size).ravel(),
                              minlength=250*frame_size).reshape(250,frame_size)
        out = (weights @ matrix).reshape(250,-1,3)
        denominator = np.where(out[:,:,0]>0,out[:,:,0],np.nan)
        replicates.append(np.sqrt(out[:,:,2]/denominator)-np.sqrt(out[:,:,1]/denominator))
    return np.nanquantile(np.concatenate(replicates), [.025,.975],axis=0).T


def verify_default(native, engine, rows, predictions):
    errors, action_changes = Counter(), Counter()
    for row in rows:
        board, stake = row["board"], row["cube_value"]
        pp,op = native.pip_counts(board)
        race = native.is_race(board)
        frozen = native.fitted_reference_cube_life(race,pp,op)
        errors["reference_x"] = max(errors["reference_x"],abs(frozen-legacy_life(race,pp,op)))
        for setting,(a,b) in SCENARIOS.items():
            on = setting == "money_on"
            p = predictions[row["id"],setting,"fitted"]
            actual = engine.cube_action(board, stake, row["owner"], away1=a, away2=b, jacoby=on, beaver=on)
            probs = actual.probs.to_list()
            x = native.cube_efficiency(probs,race,pp,op,bool(a))
            cl = (native.mwc2eq(native.cubeless_mwc(probs,a,b,stake,False),a,b,stake,False)
                  if a else actual.cubeless_equity)
            for key,value in (("x",x),("cl",cl),("vig",actual.optimal_equity-cl),("nd",actual.equity_nd),
                    ("effective_dt",actual.equity_dt),("dp",actual.equity_dp),("cf",actual.optimal_equity)):
                errors[key] = max(errors[key],abs(value-p[key]))
            for key,value in (("double",actual.should_double),("take",actual.should_take),("beaver",actual.is_beaver)):
                action_changes[key] += value != p[key]
    if max(errors.values()) > 3e-6 or sum(action_changes.values()):
        raise ValueError(f"Automatic Janowski disagrees with the frozen fit: {errors}, {action_changes}")
    return dict(rows=len(rows)*len(SCENARIOS),native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                max_abs=dict(errors),action_changes=dict(action_changes))


def finish(args):
    rows,refs,sampling,lock = data(args.ledger)
    fit = json.loads(args.fit.read_bytes())["selected"]
    meta = json.loads(args.baseline.with_suffix(".audit.json").read_bytes())
    stock = {(r["id"],r["scenario"]):r for r in read_locked(args.baseline,meta["baseline_decompressed_sha256"])}
    with gzip.open(args.predictions,"rt") as stream:
        predictions = {}
        for line in stream:
            row = json.loads(line)
            k = (row["id"],row["scenario"],row["candidate"])
            if k in predictions:
                raise ValueError(f"Repeated prediction {k}")
            predictions[k] = row
    if len(predictions) != 2*len(stock):
        raise ValueError("Expected legacy and fitted projections on all 20,000 held-out cases")
    frame_size = sampling["test"]["population_games"]
    groups = np.array([int(r["group"].split("/")[-1])-1 for r in rows])
    assert np.min(groups)>=0 and np.max(groups)<frame_size
    training = read_locked(DRAW.parents[1]/"train"/DRAW.name,lock["prediction_locks"]["train"]["draw_sha256"])
    train_states = {r["sampling_state_id"] for r in training}
    unseen = np.array([r["sampling_state_id"] not in train_states for r in rows])
    names, new_errors, old_errors, masks, results = [],[],[],[],{}
    overall_old, overall_new = [], []
    parity = Counter()
    near_ties = []
    for s in SCENARIOS:
        st = [stock[r["id"],s] for r in rows]
        ref = [refs[r["id"],s] for r in rows]
        fitted = [predictions[r["id"],s,"fitted"] for r in rows]
        targets = np.array([r["vig"] for r in ref])
        old_vig = np.array([r["vig"] for r in st])
        new_vig = np.array([r["vig"] for r in fitted])
        old, new = old_vig-targets, new_vig-targets
        overall_old.append(old)
        overall_new.append(new)
        race = np.array([r["race"] for r in st])
        pips = np.array([(r["roller_pips"]+r["other_pips"])/2 for r in st])
        win = np.array([r["p_win"] for r in st])
        cell = results[s] = {}
        for name,mask in {"all":np.ones(len(rows),bool), "race":race, "contact":~race,
                "race_avg_pips_le15":race&(pips<=15), "one_side_win_prob_ge99pct":(win<=.01)|(win>=.99),
                "state_unseen_in_train":unseen}.items():
            if not mask.any():
                continue
            eo,en=old[mask],new[mask]
            cell[name] = dict(n=int(sum(mask)),sampled_games=len(set(groups[mask])),
                legacy_rmse=rmse(eo),fitted_rmse=rmse(en),delta_rmse=rmse(en)-rmse(eo))
            names.append(cell[name])
            old_errors.append(old)
            new_errors.append(new)
            masks.append(mask)
        # Common CL means a move in vig can either improve or offset error in
        # the total equity. Report both to expose the distinction directly.
        anchors=np.array([p["cl"] for p in st])
        fixed_cl=np.array([r["cl"] for r in ref])
        cell["cubeful_rmse"]=dict(legacy=rmse(old+anchors-fixed_cl),fitted=rmse(new+anchors-fixed_cl),
                                 cubeless_anchor_rmse=rmse(anchors-fixed_cl))
        legal=np.array([r["legal"] for r in ref])
        is_live = np.array([not r["dead"] for r in ref])
        cell["offers"] = {"legal":int(sum(legal)), "live":int(sum(is_live)), "reference":int(sum(r["double"] for r in ref))}
        for name,pred in (("legacy",st),("fitted",fitted)):
            disagreement,regret,nd_error,take_error=[],[],[],[]
            response_errors=[]
            for p,r in zip(pred,ref,strict=True):
                nd_error.append(p["nd"]-r["nd"])
                if not r["legal"]:
                    continue
                response = min(1.,r["dt"],2*r["dt"]) if s=="money_on" else min(1.,r["dt"])
                disagreement.append(p["double"]!=r["double"])
                regret.append(max(r["nd"],response)-(response if p["double"] else r["nd"]))
                take_error.append(p["dt"]-r["dt"])
                if r["double"]:
                    reference_prices = [1.,r["dt"]]
                    predicted_prices = [1.,p["dt"]]
                    if s == "money_on":
                        reference_prices.append(2*r["dt"])
                        predicted_prices.append(2*p["dt"])
                    selected_response = int(np.argmin(predicted_prices))
                    response_errors.append(reference_prices[selected_response]-min(reference_prices))
            cell["offers"][name]=dict(disagreements=int(sum(disagreement)),mean_regret_all_turns=sum(regret)/len(rows),
                mean_regret_legal=float(np.mean(regret)),max_regret=float(max(regret)),
                no_double_rmse=rmse(np.array(nd_error)),ordinary_take_rmse_legal=rmse(np.array(take_error)),
                response_errors_on_reference_offers=sum(error>1e-8 for error in response_errors),
                mean_response_regret_on_reference_offers=float(np.mean(response_errors)))
        # Each half uses disjoint rollout replicates. Random label noise can
        # move individual near-tie decisions; direction by half is diagnostic.
        half=np.array([r["halves"] for r in ref])
        cell["half_rollout_rmse_deltas"]=[rmse(new_vig-half[:,i])-rmse(old_vig-half[:,i]) for i in (0,1)]
        for p,base,r in zip(fitted,st,ref,strict=True):
            old_pred = predictions[base["id"],s,"legacy"]
            for key in ("cl","vig","nd","effective_dt","cf"):
                parity["frozen_legacy_"+key]=max(parity["frozen_legacy_"+key],abs(base[key]-old_pred[key]))
            x = p["x"]
            n=base["dead_nd"]*(1-x)+base["live_nd"]*x
            t=base["dead_dt"]*(1-x)+base["live_dt"]*x
            q=min(t,2*t) if s=="money_on" else t
            offer=min(1.,q)
            choose=bool(r["legal"] and offer>n)
            cf=offer if choose else n
            for key,z in (("nd",n),("effective_dt",q),("cf",cf),("vig",cf-base["cl"]),("cl",base["cl"])):
                parity["selected_affine_"+key]=max(parity["selected_affine_"+key],abs(z-p[key]))
            if choose!=p["double"]:
                near_ties.append(abs(offer-n))
    # Pooled estimand gives the five prespecified rules equal weight. Keep
    # their covariance by aggregating squared errors per original board.
    pooled_old=np.sqrt(np.mean(np.square(overall_old),axis=0))
    pooled_new=np.sqrt(np.mean(np.square(overall_new),axis=0))
    pooled=dict(n=len(rows)*len(SCENARIOS),legacy_rmse=rmse(pooled_old),fitted_rmse=rmse(pooled_new),
                delta_rmse=rmse(pooled_new)-rmse(pooled_old))
    names.append(pooled)
    old_errors.append(pooled_old)
    new_errors.append(pooled_new)
    masks.append(np.ones(len(rows),bool))
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        cis=intervals(groups,frame_size,(old_errors,new_errors),masks)
    for item,ci in zip(names,cis,strict=True):
        item["paired95_delta_rmse"]=ci.tolist()
    native,engine,weights,handles=open_engine(args.build)
    exact,fixed_stake=exact_races(native)
    money=fit.get("rule_classes",{}).get("unlimited",fit)
    strategy=engine._analyzer._inner._strategy_1ply
    if any(v>3e-6 for v in parity.values()) or max(near_ties,default=0.)>3e-6:
        raise ValueError(f"Native decisions exceed projection tolerance: {parity}, {near_ties}")
    summary=dict(model=meta["model"], sampling=sampling,reference_model=lock["reference"]["model"],
        target="Cubeful rollout equity minus fixed-stake cubeless rollout equity, in root stake or match score-normalized units.",
        test_labels_sha256=meta["labels_sha256"],fit_sha256=hashlib.sha256(args.fit.read_bytes()).hexdigest(),
        bootstrap="Fitted minus historical RMSE; 10,000 paired whole-game draws from the original 1,600-game sampling frame. The same draws serve every scenario and subgroup.",
        pooled=pooled,per_rule=results,parity=dict(canonical_preroll_max_probability_difference=
           meta["native_vs_affine_endpoint_max_abs"]["canonical_preroll_probability"],
           max_abs=dict(parity),offer_rounding_changes=len(near_ties),
           largest_gap_at_rounding_change=max(near_ties,default=0.)),
        public_cubeless_points_vs_score_anchor=meta["public_cubeless_points_vs_score_anchor"],
        canonical_bearoff=race_example(native,strategy,weights,money,exact,fixed_stake),
        small_bearoff_panel=race_panel(native,strategy,weights,money,exact))
    write(args.output,summary)
    print(json.dumps(pooled))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["prepare","score"],default="prepare",nargs="?")
    parser.add_argument("--build",type=Path,default=ROOT/"build_msvc")
    parser.add_argument("--ledger",type=Path,default=ROOT/"logs/cube_vig_rule_transfer/test_references.jsonl.gz")
    parser.add_argument("--baseline",type=Path,default=ROOT/"logs/cube_vig_janowski_fit/audit/stock.jsonl.gz")
    parser.add_argument("--fit",type=Path,default=ARCHIVE.parent/"artifacts_janowski_life/joint_fit.json")
    parser.add_argument("--predictions",type=Path,default=ROOT/"logs/cube_vig_janowski_fit/test_predictions.jsonl.gz")
    parser.add_argument("--output",type=Path,default=ARCHIVE.parent/"artifacts_janowski_life/independent_audit.json")
    args=parser.parse_args()
    (prepare if args.command=="prepare" else finish)(args)
