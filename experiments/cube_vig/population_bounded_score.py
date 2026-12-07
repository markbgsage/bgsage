"""Score all three fits and both installed S11 controls on identical held-out turns."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "logs/cube_vig_population_bounded"
OLD = OUT.parent / "cube_vig_population_large"
from population_large_score import (BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, bootstrap_rmse,
                                    checked_predictions, cube_actions, verify_hash)
from preroll_population import read, sha, write_lines

TREATMENTS = ("original", "bounded_frozen", "bounded_refit")
PUBLIC = ("janowski", "frozen_ridge")


def dump(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def native_capture(draw):
    # Load the same local extension an application would use, independent of
    # the research feature extractor and its frozen historical default build.
    os.environ["BGSAGE_BUILD_DIR"] = str(REPO / "build")
    from features import BgBotAnalyzer, native
    from bgsage import WeightConfig
    from bgsage.weights import bearoff_db_path

    weights = WeightConfig.from_model("stage11r")
    engines = {name:BgBotAnalyzer(weights=weights, eval_level="1ply", cube_vig=option)
               for name, option in zip(PUBLIC, ("janowski", "ridge"), strict=True)}
    results = []
    for row in draw:
        models = {}
        for name, eng in engines.items():
            res = eng.cube_action(row["board"], row["cube_value"], row["owner"], jacoby=row["jacoby"],
                                  beaver=row["beaver"], away1=row["away1"], away2=row["away2"])
            # The public field reports the post-beaver figure when turned.
            # Convert it back into the same original-stake forced-take units.
            dt = res.equity_dt / (2 if res.is_beaver else 1)
            models[name] = dict(cf=res.optimal_equity, cl=res.cubeless_equity,
                                vig=res.optimal_equity - res.cubeless_equity, nd=res.equity_nd,
                                dt=dt, double=res.should_double, action=res.optimal_action)
        results.append(dict(id=row["id"], group=row["group"], split=row["split"], models=models))
    file = OUT / "public_api_test_predictions.jsonl"
    write_lines(file, results)
    binary = Path(native.__file__)
    if binary.parent.resolve() != (REPO / "build").resolve():
        raise ValueError(f"Unexpected native module {binary}")
    dump(OUT / "public_api_manifest.json", dict(binary=str(binary), binary_sha256=sha(binary),
         prediction_sha256=sha(file), draw_sha256=sha(OLD / "test/draw.jsonl"), n=len(results),
         assets={Path(p).name:sha(Path(p)) for p in [*weights.weight_paths_list, bearoff_db_path()]}))


def capture_validation(folder, split, draw, all_models, digest):
    path = folder / f"{split}_predictions.jsonl"
    verify_hash(path, digest)
    forecasts = read(path)
    checked_predictions(draw, forecasts, all_models)
    return forecasts


def cases(draw, forecasts, parties, labels):
    return {party:cube_actions(draw, forecasts[party], labels, list(models))
            for party, models in parties.items()}


def compare(bounds, old, labels_path, fit_dir=OUT):
    manifest = json.loads((OLD / "test/manifest.json").read_bytes())
    frame = sorted(manifest["eligible_turns_by_game"])
    split = {s:read(OLD / s / "draw.jsonl") for s in ("validation","test")}
    names = list(old["models"])
    if bounds["models"] != names or bounds["draw_sha256"] != old["draw_sha256"]:
        raise ValueError("Corrected fit must share split assignments and families")
    refreshed = fit_dir.resolve() != OUT.resolve()
    if not refreshed and bounds["label_sha256"] != old["label_sha256"]:
        raise ValueError("Feature-only run must preserve its development targets")
    if bounds["original_lock_sha256"] != sha(OLD/"models/lock.json") or bounds["frozen_package_sha256"] != old["package_sha256"]:
        raise ValueError("Frozen-coefficient package differs from the historical model")
    for s, digest in old["draw_sha256"].items():
        verify_hash(OLD / s / "draw.jsonl", digest)
    for s, digest in old["label_sha256"].items():
        verify_hash(OLD / s / "labels/labels.jsonl", digest)
    label_dir = fit_dir if refreshed else OLD
    for s, digest in bounds["label_sha256"].items():
        verify_hash(label_dir/s/"labels/labels.jsonl", digest)
    verify_hash(OLD / "models/fits.pkl", old["package_sha256"])
    verify_hash(fit_dir / "models/fits.pkl", bounds["package_sha256"])
    directories = {"original":OLD/"models", "bounded_frozen":fit_dir/"models/frozen", "bounded_refit":fit_dir/"models"}
    digests = [old["predictions_sha256"], bounds["frozen_predictions_sha256"], bounds["predictions_sha256"]]
    hashes = dict(zip(TREATMENTS, digests, strict=True))
    if refreshed:
        directories["bounded_old_targets"] = OUT/"models"
        old_bounds = json.loads((OUT/"models/lock.json").read_bytes())
        if old_bounds["feature_sha256"] != bounds["feature_sha256"]:
            raise ValueError("Old-target and refreshed-target fits differ in the bounded features")
        hashes["bounded_old_targets"] = old_bounds["predictions_sha256"]
        if sha(fit_dir/"test/labels/labels.jsonl") != json.loads((fit_dir/"test/label_manifest.json").read_bytes())["label_sha256"]:
            raise ValueError("Fresh held-out labels differ from the published reference receipt")
    refs_val = read(label_dir / "validation/labels/labels.jsonl")
    if [r["id"] for r in refs_val] != [r["id"] for r in split["validation"]]:
        raise ValueError("Mismatched validation occurrences")
    yval = np.array([r["target_vig"] for r in refs_val])
    scores_val, forecasts = {}, {}
    for party in directories:
        folder = directories[party]
        val = capture_validation(folder, "validation", split["validation"], names, hashes[party]["validation"])
        scores_val[party] = {m:float(np.mean(([r["models"][m]["vig"] for r in val] - yval)**2)**.5) for m in names}
        if party == "bounded_refit" or (party == "original" and not refreshed):
            lock = old if party == "original" else bounds
            if any(abs(scores_val[party][m]-lock["validation_rmse"][m]) > 1e-7 for m in names):
                raise ValueError(f"Validation scores do not reproduce for {party}")
            if min(scores_val[party], key=scores_val[party].get) != lock["winner"]:
                raise ValueError(f"Validation winner mismatch for {party}")
        forecasts[party] = capture_validation(folder, "test", split["test"], names, hashes[party]["test"])
    native_meta = json.loads((OUT / "public_api_manifest.json").read_bytes())
    verify_hash(OUT / "public_api_test_predictions.jsonl", native_meta["prediction_sha256"])
    feature_meta = json.loads((OUT / "test/features/features.json").read_bytes())
    if (native_meta["binary_sha256"] != feature_meta["binary_sha256"]
            or native_meta["assets"] != feature_meta["assets"]):
        raise ValueError("Public engine controls and bounded features differ in engine or assets")
    forecasts["public_api"] = read(OUT / "public_api_test_predictions.jsonl")
    draw = split["test"]
    labels = read(labels_path)
    if not all([r["id"] for r in rows] == [r["id"] for r in draw] for rows in [labels,forecasts["public_api"]]):
        raise ValueError("Mismatched test occurrences or labels")
    yvig, ycf, ycl = (np.array([r[k] for r in labels]) for k in ("target_vig","target_cf","target_cl"))
    np.testing.assert_allclose(ycf-ycl, yvig, atol=1e-8, rtol=0)
    parties = {party:names for party in directories} | {"public_api":list(PUBLIC)}
    keys = [(t,m) for t,models in parties.items() for m in models]
    vig, cf = (np.array([[r["models"][m][k] for r in forecasts[t]] for t,m in keys]).T for k in ("vig","cf"))
    cl = cf - vig
    scopes = {
        "all":np.ones(len(draw), dtype=bool),
        "race":np.array([r["race"] for r in forecasts["bounded_refit"]]),
        "network_purerace":np.array([r["route"]=="purerace" for r in draw]),
        **{o:np.array([r["owner"]==o for r in draw]) for o in ("centered","player","opponent")}
    }
    scopes["contact"] = ~scopes["race"]
    table = {}
    game = np.array([r["group"] for r in draw])
    winner = bounds["winner"]
    for scope, mask in scopes.items():
        if not mask.any(): continue
        evig, ecf, ecl = vig[mask]-yvig[mask,None], cf[mask]-ycf[mask,None], cl[mask]-ycl[mask,None]
        bs = bootstrap_rmse(game[mask], frame, np.column_stack([evig, ecf]))
        def compare_one(candidate, baseline):
            i, j = keys.index(candidate), keys.index(baseline)
            def comparator(errors, bs_errors):
                diff = bs_errors[:,j] - bs_errors[:,i]
                value = np.mean(errors[:,j]**2)**.5 - np.mean(errors[:,i]**2)**.5
                return dict(reduction=float(value), ci95=np.quantile(diff,[.025,.975]).tolist())
            return dict(vig=comparator(evig, bs[:,:len(keys)]), cubeful=comparator(ecf, bs[:,len(keys):]))
        scores, pairs = {}, {}
        for j,(t,m) in enumerate(keys):
            scores.setdefault(t,{})[m] = dict(vig_rmse=float(np.mean(evig[:,j]**2)**.5),
                 vig_mae=float(abs(evig[:,j]).mean()), vig_bias=float(evig[:,j].mean()),
                 cf_rmse=float(np.mean(ecf[:,j]**2)**.5), cl_rmse=float(np.mean(ecl[:,j]**2)**.5))
            if t in ("bounded_frozen","bounded_refit"):
                controls = [("original",m),("bounded_frozen",m),("public_api","janowski"),("public_api","frozen_ridge"),
                            ("bounded_refit",winner),("bounded_refit","ridge")]
                if refreshed:
                    controls.append(("bounded_old_targets",m))
                for c in controls:
                    if c == (t,m): continue
                    pairs[f"{t}/{m} vs {c[0]}/{c[1]}"] = compare_one((t,m), c)
        table[scope] = dict(n=int(mask.sum()), sampled_games=len(set(game[mask])), scores=scores, comparisons=pairs)
    parity = {}
    for m in PUBLIC:
        research = [r["models"][m] | {"cl":r["cubeless"]} for r in forecasts["bounded_refit"]]
        deployed = [r["models"][m] for r in forecasts["public_api"]]
        fields = {}
        for k in ("vig","cf","cl","nd","dt"):
            use = np.array([r["can_offer"] or k!="dt" for r in draw])
            d = np.abs(np.array([r[k] for r in research])-np.array([r[k] for r in deployed]))
            order = np.flatnonzero(use & (d>2e-6))
            fields[k] = dict(max_abs=float(d[use].max()), count_over_tolerance=int(len(order)),
                             exact=int(sum(forecasts["bounded_refit"][i]["exact"] for i in order)),
                             worst_ids=[draw[i]["id"] for i in sorted(order,key=lambda i:-d[i])[:3]])
        parity[m] = fields
    return dict(labels_sha256=sha(labels_path), draw_sha256=old["draw_sha256"]["test"],
          label_source=str(labels_path.relative_to(REPO)) if labels_path.is_relative_to(REPO) else str(labels_path),
          n=len(draw), validation_winners={k:min(s,key=s.get) for k,s in scores_val.items()},
          validation_scores=scores_val, original_model_lock=sha(OLD/"models/lock.json"),
          bounded_model_lock=sha(fit_dir/"models/lock.json"), public_api=native_meta, parity_abs_tolerance=2e-6,
          parity=parity, bootstrap=dict(unit=f"all {len(frame):,} source games, including unsampled games",
              samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED,
              kind="equal weight per sampled turn; paired pointwise percentile intervals conditional on fits and labels",
              sign="positive reduction favors first named treatment"),
          scopes=table, decisions=cases(draw, forecasts, parties, labels))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true")
    cli.add_argument("--labels", type=Path, default=OLD/"test/labels/labels.jsonl")
    cli.add_argument("--out", type=Path, default=OUT/"score_comparison.json")
    args = cli.parse_args()
    with threadpool_limits(1):
        if args.native:
            native_capture(read(OLD/"test/draw.jsonl"))
        else:
            bounds, old = (json.loads((r/"models/lock.json").read_bytes()) for r in (OUT,OLD))
            output = compare(bounds, old, args.labels.resolve())
            dump(args.out,output)
            print(output["validation_winners"])
            for party, scores in output["scopes"]["all"]["scores"].items():
                print(party, {m:round(v["vig_rmse"],6) for m,v in scores.items()})
