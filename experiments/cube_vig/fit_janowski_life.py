"""Fit and freeze Janowski parameters with S11R3 checker probabilities.

Run the fit, joint, then test commands, each with --build BUILD. The fit
command uses the original unlimited labels; joint adds the four other
rules' train and validation labels. Test reads the selected parameters.
Use unlimited to score the already frozen unlimited-only model and its
reference-rule comparator on both validation and test. --references accepts
the locked test ledger from archive_rule_transfer.py replay. Each command
keeps every sampled game-turn occurrence.
"""
import argparse
from dataclasses import dataclass, fields
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from verify_native_rule_transfer import ARCHIVE, DRAW, ROOT, SCENARIOS, read_locked


HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = HERE / "artifacts_janowski_life"
WORK = ROOT / "logs/cube_vig_janowski_fit"
MODEL = "stage11r3"
LEGACY = {"name": "legacy", "contact": 0.68, "knots": [40., 120.], "values": [0.6, 0.7]}
# Candidate grids chosen from training pip counts before scoring validation.
# The straight-line range rounds the longest training race up to 114 pips.
RACE_FAMILIES = {
    "constant": (40.,),
    "line": (0., 114.),
    "three_knots": (0., 40., 90.),
    "five_knots": (0., 15., 35., 60., 90.),
    "seven_knots": (0., 8., 20., 35., 55., 75., 100.),
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def report_digest(path):
    # The original parameter freeze used Windows line endings. Preserve its
    # published hash when Git checks the same JSON out with LF on another OS.
    frozen_bytes = path.read_text(encoding="utf-8").replace("\n", "\r\n").encode("utf-8")
    return hashlib.sha256(frozen_bytes).hexdigest()


def load_native(build):
    build = build.resolve()
    sys.path[:0] = [str(build), str(ROOT / "python")]
    dirs = [build]
    if cuda := os.environ.get("CUDA_PATH"):
        dirs.extend([Path(cuda)/"bin", Path(cuda)/"bin/x64"])
    handles = [os.add_dll_directory(str(d)) for d in dirs if d.is_dir()] if os.name == "nt" else []
    import bgbot_cpp as native
    from bgsage import BgBotAnalyzer, WeightConfig
    from bgsage.analyzer import resolve_owner
    if Path(native.__file__).resolve().parent != build:
        raise RuntimeError(f"Loaded {native.__file__}, expected {build}")
    weights = WeightConfig.from_model(MODEL)
    engine = BgBotAnalyzer(weights=weights, cube_vig="janowski", parallel_threads=1)
    return native, engine, weights, resolve_owner, handles


def split_rows(split):
    directory = DRAW.parents[1]/split
    name = "benchmark" if split == "test" else split
    lock = json.loads((directory/"label_manifest.json").read_bytes())["outputs"]["dataset.jsonl"]
    rows = read_locked(directory/f"{name}.jsonl.gz", lock)
    if len({r["id"] for r in rows}) != len(rows) or any(r["split"] != split for r in rows):
        raise ValueError(f"Invalid sampled occurrence in {split}")
    weights = {r["inverse_probability_weight"] for r in rows}
    if len(weights) != 1:
        raise ValueError(f"Sampling weights are no longer constant in {split}: {weights}")
    return rows, dict(occurrences=len(rows), games=len({r["group"] for r in rows}),
                      inverse_probability_weight=weights.pop(), labels_sha256=lock)


def native_decision(runtime, row, rule, x):
    native, engine, weights, resolve_owner, _ = runtime
    a, b = SCENARIOS[rule]
    on = rule == "money_on"
    r = native.evaluate_cube_decision_unified(row["board"], row["cube_value"], resolve_owner(row["owner"]),
        weights.strategy_type, (), (), a, b, False, x, on, on, 0, None, engine._analyzer._inner._strategy_1ply)
    # Janowski's public "cubeless_equity" is always ordinary unlimited points.
    # The empirical match targets and the three cubeful branches use MET units.
    if a:
        mwc = native.cubeless_mwc(r["probs"], a, b, row["cube_value"], False)
        cl = native.mwc2eq(mwc, a, b, row["cube_value"], False)
    else:
        cl = r["cubeless_equity"]
    dt = r["equity_dt"]
    return dict(x=r["cube_x"], cl=cl, vig=r["optimal_equity"]-cl, cf=r["optimal_equity"],
                nd=r["equity_nd"], dt=dt/2 if r["is_beaver"] else dt, effective_dt=dt,
                dp=r["equity_dp"], double=r["should_double"], take=r["should_take"],
                beaver=r["is_beaver"])


def geometry(native, rows):
    return (np.array([native.is_race(r["board"]) for r in rows]),
            np.array([sum(native.pip_counts(r["board"]))/2 for r in rows]))


@dataclass
class FitData:
    nd: np.ndarray
    dt: np.ndarray
    cl: np.ndarray
    target: np.ndarray
    legal: np.ndarray
    race: np.ndarray
    pips: np.ndarray
    beaver: np.ndarray
    dp: np.ndarray
    weights: np.ndarray
    setting: np.ndarray
    group: np.ndarray

    def errors(self, x, mask):
        nd = self.nd[mask, 0] + x*(self.nd[mask, 1]-self.nd[mask, 0])
        dt = self.dt[mask, 0] + x*(self.dt[mask, 1]-self.dt[mask, 0])
        effective = np.where(self.beaver[mask], np.minimum(dt, 2*dt), dt)
        cf = np.where(self.legal[mask], np.maximum(nd, np.minimum(self.dp[mask], effective)), nd)
        return cf - self.cl[mask] - self.target[mask]

    def loss(self, x, mask):
        return float(np.average(self.errors(x, mask)**2, weights=self.weights[mask]))

    def subset(self, mask):
        return FitData(*(getattr(self, f.name)[mask] for f in fields(self)))


def make_fit_data(runtime, rows, rule="money_on", refs=None):
    # At fixed probabilities each ordinary continuation is affine in x. A
    # beaver introduces a kink: interpolate ordinary take, then price the reply.
    endpoints = [[native_decision(runtime, r, rule, x) for x in (0.,1.)] for r in rows]
    nd = np.array([[p["nd"] for p in pair] for pair in endpoints])
    dt = np.array([[p["dt"] for p in pair] for pair in endpoints])
    cl = np.array([p[0]["cl"] for p in endpoints])
    t = np.array([r["target_vig"] for r in rows] if refs is None else [r["vig"] for r in refs])
    legal = np.array([r["can_offer"] for r in rows] if refs is None else [r["legal"] for r in refs])
    race, pips = geometry(runtime[0], rows)
    dp = np.array([p[0]["dp"] for p in endpoints])
    weights = np.array([r["inverse_probability_weight"] for r in rows])
    weights /= weights.sum()  # one unit of total probability per rule
    return FitData(nd,dt,cl,t,legal,race,pips,np.full(len(rows),rule=="money_on"),
                   dp,weights,np.full(len(rows),rule),np.array([r["group"] for r in rows]))


def life(model, pips, race):
    return np.where(race, np.interp(pips, model["knots"], model["values"]), model["contact"])


def rule_life(model, rule, pips, race):
    if "rule_classes" in model:
        model = model["rule_classes"]["match" if rule.startswith("match") else "unlimited"]
    return life(model, pips, race)


def mse(errors):
    return float(np.mean(np.square(errors)))


def fit_constant(data, mask):
    # The min/max offer rule makes the global loss piecewise quadratic. Check
    # every grid basin, including both boundaries, before selecting the best.
    def loss(x):
        return data.loss(x, mask)
    grid = np.linspace(0., 1., 201)
    losses = [loss(x) for x in grid]
    candidates = [0., 1.]
    for i in range(1, len(grid)-1):
        if losses[i] <= losses[i-1] and losses[i] < losses[i+1]:
            opt = minimize_scalar(loss, bounds=(grid[i-1],grid[i+1]), method="bounded",
                                  options={"xatol": 1e-10})
            candidates.append(float(opt.x))
    return min(candidates, key=loss)


def fit_race(data, knots, constant, zero_start=False, nested_starts=False):
    if len(knots) == 1:
        return [constant]
    mask = data.race
    pips = data.pips[mask]
    def loss(values):
        return data.loss(np.interp(pips, knots, values), mask)
    bounds = [(0., 0.) if i == 0 and zero_start else (0., 1.) for i in range(len(knots))]
    starts = [np.full(len(knots), constant), np.linspace(.05, .95, len(knots)),
              np.interp(knots, LEGACY["knots"], LEGACY["values"])]
    # Flat, dead-cube patches can hide useful curvature from a local solve.
    # Include every feasible solution of the smaller nested model families.
    if nested_starts:
        for anchors in RACE_FAMILIES.values():
            if 1 < len(anchors) < len(knots) and set(anchors) <= set(knots):
                simple = fit_race(data, anchors, constant, zero_start, nested_starts=True)
                starts.append(np.interp(knots, anchors, simple))
        if not zero_start:
            starts.append(np.array(fit_race(data, knots, constant, True, nested_starts=True)))
    results = []
    for start in starts:
        if zero_start:
            start[0] = 0.
        opt = minimize(loss, start, method="SLSQP", bounds=bounds,
                       constraints=({"type":"ineq", "fun": np.diff},),
                       options={"ftol":1e-14,"maxiter":300})
        if opt.success and np.all(np.diff(opt.x) >= -1e-8):
            results.append(opt)
    if not results:
        raise RuntimeError("No feasible monotone race fit")
    return np.maximum.accumulate(np.clip(min(results, key=lambda r: r.fun).x,0.,1.)).tolist()


def fit_curves(train, valid, nested_starts=False):
    contact = fit_constant(train, ~train.race)
    constant = fit_constant(train, train.race)
    candidates = [dict(LEGACY), dict(LEGACY, name="fitted_contact_legacy_race", contact=contact)]
    for name, knots in RACE_FAMILIES.items():
        for zero in ((False,True) if name in ("three_knots","five_knots","seven_knots") else (False,)):
            model = dict(name=name+("_zero" if zero else ""), contact=contact, knots=list(knots),
                         values=fit_race(train,knots,constant,zero,nested_starts))
            candidates.append(model)
    for model in candidates:
        for split, data in (("train",train),("validation",valid)):
            x = life(model,data.pips,data.race)
            model[split] = {kind:float(np.sqrt(data.loss(x[mask],mask)))
                            for kind,mask in (("all",np.ones(len(x),bool)), ("race",data.race),("contact",~data.race))}
    # Contact is shared across fitted candidates, so race validation isolates
    # curvature. Parsimony rule: within 0.0001 race RMSE of best, fewest knots.
    pool = candidates[1:]
    best = min(m["validation"]["race"] for m in pool)
    eligible = [m for m in pool if m["validation"]["race"] <= best + .0001]
    selected = min(eligible,key=lambda m:(len(m["knots"]),m["validation"]["race"]))
    return selected, candidates


def fit(runtime, args):
    tr, tr_lock = split_rows("train")
    va, va_lock = split_rows("validation")
    if {r["group"] for r in tr} & {r["group"] for r in va}:
        raise ValueError("Training and validation games overlap")
    train, valid = make_fit_data(runtime,tr), make_fit_data(runtime,va)
    selected, candidates = fit_curves(train,valid)
    def tails(d):
        return {name:dict(race_turns=int(np.sum(mask)),selected_rmse=float(np.sqrt(mse(
                d.errors(life(selected,d.pips[mask],True),mask)))),
                legacy_rmse=float(np.sqrt(mse(d.errors(life(LEGACY,d.pips[mask],True),mask)))))
                for name,mask in [("below_15",d.race & (d.pips<15)),("15_to_60",d.race&(d.pips>=15)&(d.pips<60)),
                                  ("60_plus",d.race&(d.pips>=60))] if mask.any()}
    pred = np.array([native_decision(runtime,r,"money_on",float(x))["vig"]
                     for r,x in zip(va,life(selected,valid.pips,valid.race),strict=True)])
    mask=np.ones(len(va),bool)
    discrepancy = float(np.max(np.abs(pred-valid.target-valid.errors(life(selected,valid.pips,valid.race),mask))))
    if discrepancy>2e-6:
        raise RuntimeError(f"Native branch arithmetic differs by {discrepancy}")
    weights = runtime[2]
    report = dict(model=MODEL,reference_policy="stage11r bounded fixed-stake and cubeful rollouts",
       fit_target="optimal cubeful minus standalone fixed-stake cubeless equity, equal occurrence weights",
       fitting_rules=["money_on"], splits=dict(train=tr_lock,validation=va_lock),
       weight_sha256={Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in weights.weight_paths_list},
       native_validation_max_difference=discrepancy,selected=selected,candidates=candidates,
       selection="Fewest knots within 0.0001 race RMSE of the validation winner; lower validation RMSE breaks ties.",
       tails=dict(train=tails(train),validation=tails(valid)),train_pips_range=[float(train.pips[train.race].min()),float(train.pips[train.race].max())])
    write_json(args.output/"fit.json",report)
    print(json.dumps(selected))


def load_rule_labels(path):
    with gzip.open(path, "rb") as f:
        content = f.read()
    rows = [json.loads(line) for line in content.splitlines()]
    if {r["split"] for r in rows} != {"train", "validation"}:
        raise ValueError("Only train and validation labels may enter the fit")
    keys = {(r["split"],r["id"],r["scenario"]) for r in rows}
    if len(keys) != len(rows) or {r["scenario"] for r in rows} != set(SCENARIOS)-{"money_on"}:
        raise ValueError("Unexpected or duplicate alternative-rule occurrence")
    return rows, hashlib.sha256(content).hexdigest()


def multi_rule_data(runtime, split, labels):
    rows, lock = split_rows(split)
    ref_data = make_fit_data(runtime, rows)
    # The extra sample is drawn among original occurrences independently of
    # position, outcome, and score. Retain repeated board states when joining.
    rank = lambda r: hashlib.sha256(("janowski-life-v1/"+r["id"]).encode()).digest()
    subset = sorted(rows, key=rank)[:{"train":2000,"validation":800}[split]]
    parts = [ref_data]
    max_roundoff = 0.
    for setting in SCENARIOS:
        if setting == "money_on":
            continue
        refs = {r["id"]:r for r in labels if r["split"]==split and r["scenario"]==setting}
        if set(refs) != {r["id"] for r in subset}:
            raise ValueError(f"Incorrect sampled occurrences for {split}/{setting}")
        ordered = [refs[row["id"]] for row in subset]
        a,b = SCENARIOS[setting]
        for row, ref in zip(subset, ordered, strict=True):
            legal = (runtime[0].can_double_match(a,b,row["cube_value"],runtime[3](row["owner"]),False)
                     if a else row["can_offer"])
            if row["group"]!=ref["group"] or row["state_key"]!=ref["state"] or legal!=ref["legal"]:
                raise ValueError(f"Reference identity or legal offer mismatch in {row['id']}/{setting}")
            if not np.isfinite(ref["vig"]) or abs(ref["vig"] - (ref["cf"]-ref["cl"])) > 2e-6:
                raise ValueError("Invalid rollout target")
            payoff = max(ref["nd"],min(1.,ref["dt"])) if legal else ref["nd"]
            if abs(payoff-ref["cf"])>2e-6:
                raise ValueError("Pooled rollout branches do not reconstruct the target")
        data = make_fit_data(runtime,subset,setting,ordered)
        # Cover every fitted row and a range of interpolation points at
        # the original MET stakes; double/pass/take switching is nonlinear.
        mask = np.ones(len(subset),bool)
        x = np.linspace(.001,.999,len(subset))
        actual = np.array([native_decision(runtime,r,setting,float(q))["vig"]
                           for r,q in zip(subset,x,strict=True)])
        max_roundoff = max(max_roundoff,float(np.max(np.abs(actual-data.target-data.errors(x,mask)))))
        parts.append(data)
    if max_roundoff>3e-6:
        raise RuntimeError(f"Native rule interpolation differs by {max_roundoff}")
    joined = FitData(*(np.concatenate([getattr(p,f.name) for p in parts]) for f in fields(ref_data)))
    return joined, lock, max_roundoff


def curve_errors(model, data):
    errors = np.empty(len(data.pips))
    for rule in SCENARIOS:
        mask = data.setting==rule
        x = rule_life(model,rule,data.pips[mask],data.race[mask])
        errors[mask] = data.errors(x,mask)
    return errors


def compare_curves(model, data):
    errors = curve_errors(model,data)
    metrics = {}
    for rule in SCENARIOS:
        mask = data.setting==rule
        metrics[rule] = {kind:float(np.sqrt(mse(errors[m]))) for kind,m in
                         (("all",mask),("race",mask & data.race),("contact",mask & ~data.race))}
    metrics["equal_rule_rmse"] = float(np.sqrt(np.average(errors**2,weights=data.weights)))
    return metrics


def validation_intervals(models, selected, data):
    # Sample whole games jointly across settings. Inside each bootstrap
    # replicate normalize each rule separately so its total weight stays 1/5.
    manifest = json.loads((DRAW.parents[1]/"validation/manifest.json").read_bytes())
    frame = list(manifest["eligible_turns_by_game"])
    lookup = {g:i for i,g in enumerate(frame)}
    game = np.array([lookup[g] for g in data.group])
    columns = np.zeros((len(frame),len(SCENARIOS),1+len(models)))
    for j, rule in enumerate(SCENARIOS):
        mask = data.setting==rule
        columns[:,j,0] = np.bincount(game[mask], minlength=len(frame))
    for i,model in enumerate(models.values(),1):
        err = curve_errors(model,data)
        for j,rule in enumerate(SCENARIOS):
            mask=data.setting==rule
            columns[:,j,i] = np.bincount(game[mask], weights=err[mask]**2,minlength=len(frame))
    rng = np.random.default_rng(120865)
    i = list(models).index(selected)
    deltas = []
    for _ in range(20):
        draws = rng.multinomial(len(frame),np.full(len(frame),1/len(frame)),size=100)
        stats = (draws@columns.reshape(len(frame),-1)).reshape(100,len(SCENARIOS),-1)
        rms = np.sqrt((stats[:,:,1:]/stats[:,:,:1]).mean(axis=1))
        deltas.append(rms-rms[:,i:i+1])
    q = np.quantile(np.concatenate(deltas),[.025,.975],axis=0)
    return {k:q[:,j].tolist() for j,k in enumerate(models)}


def joint(runtime,args):
    reference_path=args.output/"fit.json"
    reference=json.loads(reference_path.read_bytes())
    verify_weights(reference,runtime[2])
    labels,digest=load_rule_labels(args.rule_labels)
    train,tr_lock,tr_delta=multi_rule_data(runtime,"train",labels)
    valid,va_lock,va_delta=multi_rule_data(runtime,"validation",labels)
    shared,shared_curve_family=fit_curves(train,valid,nested_starts=True)
    models={"legacy":LEGACY, "reference_only":reference["selected"], "joint_shared":shared}
    classes={}
    families={"joint_shared":shared_curve_family}
    for group,settings in (("unlimited",["money_on","money_off"]),("match",list(SCENARIOS)[2:])):
        a=train.subset(np.isin(train.setting,settings))
        b=valid.subset(np.isin(valid.setting,settings))
        classes[group],families[group]=fit_curves(a,b,nested_starts=True)
    models["two_rule_classes"]={"name":"two_rule_classes","rule_classes":classes}
    validation={k:compare_curves(v,valid) for k,v in models.items()}
    score=lambda k:validation[k]["equal_rule_rmse"]
    chosen=min(["legacy","reference_only","joint_shared"], key=score)
    split="two_rule_classes"
    better_match=sum(validation[split][k]["all"]<validation[chosen][k]["all"] for k in SCENARIOS if k.startswith("match"))
    if score(chosen)-score(split)>=.0005 and better_match>=2:
        chosen=split
    report=dict(model=MODEL,reference_fit_sha256=report_digest(reference_path),
                source_sha256=digest,splits=dict(train=tr_lock,validation=va_lock),
                counts={s:dict(Counter(d.setting)) for s,d in [("train",train),("validation",valid)]},
                objective="Each rule has weight 1/5; equal inclusion probability for natural game-turn occurrences within each.",
                selection="Lowest validation RMSE for a shared model. Accept rule-class split only if at least 0.0005 lower overall and better at two or more match scores.",
                max_native_interpolation_difference=max(tr_delta,va_delta),
                selected_name=chosen,selected=models[chosen],models=models,validation=validation,
                validation_model_minus_selected_rmse_95=validation_intervals(models,chosen,valid),
                curve_selection=families)
    write_json(args.output/"joint_fit.json",report)
    print(json.dumps(dict(selected=report["selected"],validation=validation)))


def verify_weights(fitinfo, weights):
    current = {Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in weights.weight_paths_list}
    if current != fitinfo["weight_sha256"]:
        raise ValueError("Checker weights differ from the frozen fit")


def test(runtime, args):
    fitfile = args.output/"fit.json"
    fitinfo = json.loads(fitfile.read_bytes())
    decision_file = fitfile if args.reference_only else args.output/"joint_fit.json"
    selection = json.loads(decision_file.read_bytes())
    if not args.reference_only and report_digest(fitfile)!=selection["reference_fit_sha256"]:
        raise ValueError("The reference fit differs from the joint model-selection lock")
    selected = selection["selected"]
    verify_weights(fitinfo,runtime[2])
    rows, lock = split_rows("test")
    manifest=json.loads((ARCHIVE/"manifest.json").read_bytes())
    if not args.references.exists():
        raise FileNotFoundError("Replay archive_rule_transfer.py replay --output DIR and pass DIR/test_references.jsonl.gz via --references")
    refs = {(r["id"],r["scenario"]):r for r in read_locked(args.references,manifest["occurrence_references_sha256"])}
    if len(refs) != len(rows)*len(SCENARIOS):
        raise ValueError("Incomplete held-out paired reference ledger")
    race,pips = geometry(runtime[0],rows)
    # Fingerprint the historical law explicitly. It must remain reproducible
    # even if a future build changes the default cube-life function.
    legacy = np.where(race, np.clip(np.float32(.55)+np.float32(.00125)*pips.astype(np.float32),
                                     np.float32(.6),np.float32(.7)), np.float32(.68))
    args.predictions.parent.mkdir(parents=True,exist_ok=True)
    scores={}
    with gzip.open(args.predictions,"wt", encoding="utf-8") as stream:
        for rule in SCENARIOS:
            fitted = rule_life(selected,rule,pips,race)
            target = [refs[r["id"],rule] for r in rows]
            for model in ("legacy", "fitted"):
                predictions=[]
                for i,row in enumerate(rows):
                    x = legacy[i] if model=="legacy" else fitted[i]
                    res=native_decision(runtime,row,rule,float(x))
                    predictions.append(res)
                    print(json.dumps(dict(id=row["id"],scenario=rule,candidate=model,**res),separators=(",",":")),file=stream)
                legal=np.array([r["legal"] for r in target])
                columns={}
                for field in ("vig","cf","cl","nd","dt"):
                    mask=legal if field=="dt" else np.ones(len(rows), bool)
                    error=np.array([p[field]-t[field] if ok else 0. for p,t,ok in zip(predictions,target,mask,strict=True)])
                    columns[field]={label:float(np.sqrt(mse(error[m])))
                                    for label,m in (("all",mask),("race",mask & race),("contact",mask & ~race))}
                scores.setdefault(rule,{})[model]=columns
    write_json(args.output/"test.json",dict(model=MODEL,frozen_fit_sha256=report_digest(decision_file),
               split=lock, seed_label_ledger_sha256=manifest["occurrence_references_sha256"],scores=scores))


def unlimited_audit(runtime, args):
    """Score previously frozen unlimited models; the benchmark never enters a fit."""
    joint_file = args.output / "joint_fit.json"
    reference_file = args.output / "fit.json"
    frozen = json.loads(joint_file.read_bytes())
    reference = json.loads(reference_file.read_bytes())
    verify_weights(reference, runtime[2])
    if report_digest(reference_file) != frozen["reference_fit_sha256"]:
        raise ValueError("Reference parameters differ from the joint freeze")
    models = dict(legacy=LEGACY, both_unlimited=frozen["models"]["two_rule_classes"]["rule_classes"]["unlimited"],
                  jacoby_beaver_on_only=reference["selected"])
    rules = ["money_on", "money_off"]
    manifest = json.loads((ARCHIVE / "manifest.json").read_bytes())
    test_refs = read_locked(args.references, manifest["occurrence_references_sha256"])
    extra, digest = load_rule_labels(args.rule_labels)
    if digest != frozen["source_sha256"]:
        raise ValueError("Validation rollouts differ from the parameter freeze")
    splits = {}
    for split in ["validation", "test"]:
        frame = json.loads((DRAW.parents[1] / split / "manifest.json").read_bytes())["eligible_turns_by_game"]
        group_idx = {g:i for i,g in enumerate(frame)}
        rows, lock = split_rows(split)
        by_id = {r["id"]:r for r in rows}
        # Each resample draws entire source games, including those yielding no
        # sampled turns. Use the same draws across rules, strata, and models.
        rng = np.random.default_rng(418034)
        draws = rng.multinomial(len(frame), np.full(len(frame), 1 / len(frame)), size=4000)
        stats, counts, branches = {}, {}, {}
        for rule in rules:
            if split == "test":
                refs = [r for r in test_refs if r["scenario"] == rule]
            elif rule == "money_off":
                refs = [r for r in extra if r["split"] == split and r["scenario"] == rule]
            else:
                refs = [dict(id=r["id"], vig=r["target_vig"], nd=r["equity_nd"],
                             dt=r["equity_dt"], legal=r["can_offer"]) for r in rows]
            observed = [by_id[r["id"]] for r in refs]
            games = np.array([group_idx[r["group"]] for r in observed])
            race, pips = geometry(runtime[0], observed)
            masks = {"all":np.ones(len(refs),dtype=bool), "contact":~race, "race":race,
                     "race_below_15":race & (pips<15), "race_15_to_60":race & (pips>=15) & (pips<60),
                     "race_60_plus":race & (pips>=60)}
            errors = {}
            branches[rule] = {}
            for name, model in models.items():
                xs = life(model, pips, race)
                pred = [native_decision(runtime, r, rule, float(x)) for r,x in zip(observed,xs,strict=True)]
                errors[name] = np.array([p["vig"]-t["vig"] for p,t in zip(pred,refs,strict=True)])
                branches[rule][name] = {field:float(np.sqrt(mse(np.array([
                    p[field]-t[field] for p,t in zip(pred,refs,strict=True) if field=="nd" or t["legal"]]))))
                    for field in ["nd","dt"]}
            stats[rule], counts[rule] = {}, {}
            for stratum,mask in masks.items():
                count = np.bincount(games[mask],minlength=len(frame))
                sums = [np.bincount(games[mask], weights=errors[name][mask]**2,minlength=len(frame))
                        for name in models]
                stats[rule][stratum] = np.stack([count,*sums],axis=1)
                counts[rule][stratum] = dict(turns=int(mask.sum()),games=int(np.count_nonzero(count)))
        scoped = {}
        for setting, members in [("money_on",rules[:1]), ("money_off",rules[1:]), ("equal_unlimited_rules",rules)]:
            scoped[setting] = {}
            for stratum in stats[rules[0]]:
                point, boot = [], []
                for r in members:
                    mat = stats[r][stratum]
                    total = mat.sum(axis=0)
                    point.append(total[1:] / total[0])
                    raw = draws @ mat
                    with np.errstate(invalid="ignore", divide="ignore"):
                        boot.append(raw[:,1:] / raw[:,:1])
                rmse = np.sqrt(np.mean(point,axis=0))
                boot_rmse = np.sqrt(np.mean(boot,axis=0))
                ci = np.nanquantile(boot_rmse-boot_rmse[:,:1],[.025,.975],axis=0)
                scoped[setting][stratum] = {name:dict(rmse=float(rmse[i]),delta_vs_legacy=float(rmse[i]-rmse[0]),
                                                       delta_vs_legacy_95=ci[:,i].tolist())
                                            for i,name in enumerate(models)}
        splits[split] = dict(draw=lock, source_game_frame=len(frame), counts=counts, vig=scoped, branch_rmse=branches)
    write_json(args.output / "unlimited_test.json", dict(model=MODEL, parameters=models,
               frozen_joint_sha256=report_digest(joint_file),
               test_references_sha256=manifest["occurrence_references_sha256"],
               metric="Vig RMSE. Paired game-cluster percentile intervals with 4,000 resamples. Equal weight per unlimited ruleset.",
               splits=splits))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["fit","joint","test","unlimited"])
    parser.add_argument("--build",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--references",type=Path,default=ROOT/"logs/cube_vig_rule_transfer/test_references.jsonl.gz")
    parser.add_argument("--predictions",type=Path,default=WORK/"test_predictions.jsonl.gz")
    parser.add_argument("--rule-labels",type=Path,default=DEFAULT_OUTPUT/"rule_labels.jsonl.gz")
    parser.add_argument("--reference-only",action="store_true",help="Evaluate just the frozen reference-rule fit.")
    args=parser.parse_args()
    runtime=load_native(args.build)
    {"fit":fit,"joint":joint,"test":test,"unlimited":unlimited_audit}[args.action](runtime,args)

