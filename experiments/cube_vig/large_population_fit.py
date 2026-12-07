"""Fit and lock S11R2 cube-vig estimators on the prospective 10k-turn training draw."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
LOGS = HERE.parents[1] / "logs"
OLD = LOGS / "cube_vig_population_preroll"
RUN = LOGS / "cube_vig_population_large"
os.environ.setdefault("BGSAGE_BUILD_DIR", str(OLD / "native"))

from benchmark import DEFAULT_RUN, dump, sha
from population_exact import forced_settlement
from population_inference import winner_cf
from population_model_inputs import freeze, native
from population_models import (curve_description, data, fit_curve, fit_direct, predict,
                               read_labels, subset)
from population_optimal_net import fit_snapshots, predict as predict_optimal
from population_transfer import branch_heads, prediction as predict_transfer


PLAN_FILE = HERE / "large_fit_plan.json"
PLAN = json.loads(PLAN_FILE.read_bytes())
SPLITS = tuple(PLAN["splits"])
GRID = PLAN["families"]
FAMILIES = [*PLAN["controls"], *GRID]


@dataclass
class Panel:
    rows: list
    f: dict
    indices: np.ndarray
    outcomes: dict
    cl: np.ndarray

    @classmethod
    def load(cls, run, split):
        folder = run / split
        features = folder / "features"
        if not (features / "features.json").exists():
            freeze(folder / "draw.jsonl", features)
        rows, f = data(folder, features)
        if len(rows) != PLAN["splits"][split] or any(r["split"] != split for r in rows):
            raise ValueError(f"Unexpected {split} draw")
        outcomes = []
        indices = []
        for i, row in enumerate(rows):
            truth = forced_settlement(row["board"], row["owner"], row["jacoby"])
            if truth is not None:
                indices.append(i)
                outcomes.append(truth)
        indices = np.asarray(indices, dtype=int)
        outcomes = {key:np.array([o[key] for o in outcomes]) for key in ("cl", "cf", "nd", "dt")}
        cl = f["cl"].copy()
        cl[indices] = outcomes["cl"]
        return cls(rows, f, indices, outcomes, cl)

    def settle(self, fields):
        result = {name:np.array(value, copy=True) for name, value in fields.items()}
        for name, value in result.items():
            value[self.indices] = self.outcomes[name]
        result["vig"] = result["cf"] - self.cl
        if any(not np.isfinite(value).all() for value in result.values()):
            raise ValueError("Nonfinite prediction")
        return result


def rms(error):
    return float(np.sqrt(np.mean(np.square(error))))


def save_json(path, value):
    temp = path.with_suffix(".tmp.json")
    dump(temp, value)
    temp.replace(path)


def save_pickle(path, value):
    temp = path.with_suffix(".tmp.pkl")
    with temp.open("wb") as stream:
        pickle.dump(value, stream, protocol=5)
    temp.replace(path)


def structured(model):
    return dict(kind="structured", model=model)


def forecasts(package, panel):
    f, model, kind = panel.f, package["model"], package["kind"]
    if kind == "optimal_net":
        fields = dict(cf=predict_optimal(f, model))
    elif kind == "transfer":
        heads = branch_heads(f, {package["archive_key"]:model})
        estimate = predict_transfer(f, heads, package["method"], package["alpha"])
        fields = {k:estimate[k] for k in ("nd", "dt", "cf")}
    else:
        nd, take, cf = predict(model, f)
        fields = dict(nd=nd, dt=2*take, cf=cf)
    return panel.settle(fields)


def load_prior_models(native_sha=None):
    frozen = OLD / "selection/direct_branch.pkl"
    archive = DEFAULT_RUN / "models.pkl"
    for key, file in (("archive", archive), ("frozen_ridge", frozen), ("native", Path(native.__file__))):
        expected = native_sha if key == "native" and native_sha else PLAN["expected_sha256"][key]
        if sha(file) != expected:
            raise ValueError(f"Fingerprint mismatch for {key}: {file}")
    with frozen.open("rb") as stream:
        ridge = pickle.load(stream)
    with archive.open("rb") as stream:
        historical = pickle.load(stream)
    return ridge, {k:historical[k] for k in ("learned_life", "board_net")}


def candidates(name, train, labels, frozen, archive):
    f = train.f
    if name == "janowski":
        yield "native", structured(dict(family="production"))
    elif name == "guarded_janowski":
        yield "bounded", structured(dict(family="guarded"))
    elif name == "frozen_ridge":
        yield "640_turn_fit", frozen
    elif name in ("network_life", "state_life", "jump"):
        family = {"network_life":"network", "state_life":"state", "jump":"jump"}[name]
        for key, conditioned, shrink in GRID[name]:
            yield key, structured(fit_curve(f, labels, family, conditioned, shrink))
    elif name in ("ridge", "branch_net"):
        kind = "ridge" if name == "ridge" else "neural"
        for strength in GRID[name]:
            yield str(strength), structured(fit_direct(f, labels, kind, strength))
    elif name == "optimal_net":
        for model in fit_snapshots(f, labels, GRID[name]):
            yield str(model["epoch"]), dict(kind="optimal_net", model=model)
    else:
        method = {"transfer_life":"life", "transfer_net":"net"}[name]
        archive_key = "learned_life" if method == "life" else "board_net"
        heads = branch_heads(f, {archive_key:archive[archive_key]})
        y = labels["target_cf"] - labels["target_cl"]
        grid = np.linspace(0., 1., 201)
        def training_rmse(alpha):
            raw = predict_transfer(f, heads, method, alpha)["cf"]
            return rms(train.settle(dict(cf=raw))["vig"] - y)
        alpha = float(min(grid, key=training_rmse))
        yield f"blend_{alpha:.3f}", dict(kind="transfer", method=method, alpha=alpha,
                                        archive_key=archive_key, model=archive[archive_key])


def learning_curve(train, labels, valid, truth):
    spec = PLAN["curve"]
    perm = np.random.default_rng(spec["seed"]).permutation(len(train.rows))
    records = []
    for size in spec["sizes"]:
        subset_indices = np.sort(perm[:size])
        f, y = (subset(source, subset_indices) for source in (train.f, labels))
        options = dict(ridge=structured(fit_direct(f, y, "ridge", 64)),
                       branch_net=structured(fit_direct(f, y, "neural", 30)),
                       optimal_net=dict(kind="optimal_net", model=next(fit_snapshots(f, y, [30]))))
        records.append(dict(n=size, scores={name:rms(forecasts(p, valid)["vig"] - truth)
                                            for name,p in options.items()}))
    return records


def save_forecasts(path, panel, fits):
    values = {name:forecasts(package, panel) for name, package in fits.items()}
    for name, package in fits.items():
        deployed = panel.settle(dict(cf=winner_cf(package, panel.f)))
        if not np.allclose(values[name]["vig"], deployed["vig"], atol=2e-7, rtol=0):
            raise ValueError(f"Packaged prediction differs for {name}")
    temp = path.with_suffix(".tmp")
    exact = set(panel.indices)
    with temp.open("w", encoding="utf-8", newline="\n") as stream:
        for i,row in enumerate(panel.rows):
            line = {k:row[k] for k in ("id", "group", "split")}
            line.update(cubeless=float(panel.cl[i]), raw_cubeless=float(panel.f["cl"][i]),
                        raw_janowski_cf=float(panel.f["raw_cf"][i]), exact=i in exact, race=bool(panel.f["race"][i]),
                        models={name:{k:float(v[i]) for k,v in p.items()} for name,p in values.items()})
            stream.write(json.dumps(line, separators=(",", ":"), allow_nan=False) + "\n")
    temp.replace(path)


def lock(run, *, native_sha=None, previous_run=None):
    out = run / "models"
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / "lock.json"
    if lock_path.exists():
        old = json.loads(lock_path.read_bytes())
        files = {out / old["package_file"]:old["package_sha256"], out / "winner.pkl":old["winner_sha256"],
                 PLAN_FILE:old["plan_sha256"]}
        for part in SPLITS:
            files[run / part / "draw.jsonl"] = old["draw_sha256"][part]
            files[out / f"{part}_predictions.jsonl"] = old["predictions_sha256"][part]
        files.update({run / p / "labels/labels.jsonl":s for p,s in old["label_sha256"].items()})
        if previous_run is not None:
            files[Path(native.__file__)] = native_sha
            files[previous_run/"models/fits.pkl"] = old["frozen_package_sha256"]
            files.update({out/"frozen"/f"{p}_predictions.jsonl":s
                          for p,s in old["frozen_predictions_sha256"].items()})
        if any(sha(path) != checksum for path,checksum in files.items()):
            raise ValueError("Frozen fit input or output changed")
        print("Verified locked model and predictions:", old["winner"])
        return
    frozen, archive = load_prior_models(native_sha)
    panels = {part:Panel.load(run, part) for part in SPLITS}
    games = [{r["group"] for r in p.rows} for p in panels.values()]
    for i, groups in enumerate(games):
        if any(groups & other for other in games[:i]):
            raise ValueError("Game crosses partitions")
    train, valid = panels["train"], panels["validation"]
    paths = {p:run/p/"labels/labels.jsonl" for p in ("train", "validation")}
    refs = {part:read_labels(panels[part].rows, path, {part}) for part,path in paths.items()}
    truth = refs["validation"]["target_cf"] - refs["validation"]["target_cl"]
    hashes = {p:sha(path) for p,path in paths.items()}
    fit = {}
    val_rmse = {}
    trials = {}
    selected = {}
    for name in FAMILIES:
        scores = {}
        best = float("inf")
        for key, model in candidates(name, train, refs["train"], frozen, archive):
            score = rms(forecasts(model, valid)["vig"] - truth)
            scores[key] = score
            if score < best:
                best, selected[name], fit[name] = score, key, model
        val_rmse[name], trials[name] = best, scores
        print(name, selected[name], best, flush=True)
    best = min(val_rmse, key=val_rmse.get)
    features = {part:json.loads((run/part/"features/features.json").read_bytes()) for part in SPLITS}
    if any(m["binary_sha256"] != sha(Path(native.__file__)) for m in features.values()):
        raise ValueError("Features and fitting engine have different fingerprints")
    for name, model in fit.items():
        model.update(version=1, name=name, native_sha256=features["train"]["binary_sha256"],
                     asset_sha256=features["train"]["assets"])
    curve = learning_curve(train, refs["train"], valid, truth)
    if hashes != {p:sha(path) for p,path in paths.items()}:
        raise ValueError("Training or validation labels changed during fitting")
    save_pickle(out/"fits.pkl", fit)
    save_pickle(out/"winner.pkl", fit[best])
    with (out/"fits.pkl").open("rb") as stream:
        replay = pickle.load(stream)
    pred_hashes = {}
    for part, panel in panels.items():
        path = out / f"{part}_predictions.jsonl"
        save_forecasts(path, panel, replay)
        pred_hashes[part] = sha(path)
    descriptions = {name:curve_description(train.f, fit[name]["model"])
                    for name in ("network_life", "state_life", "jump")}
    extra = {}
    if previous_run is not None:
        old_lock = json.loads((previous_run/"models/lock.json").read_bytes())
        old_package = previous_run/"models"/old_lock["package_file"]
        if sha(old_package) != old_lock["package_sha256"]:
            raise ValueError("Original 10k frozen coefficients differ from their lock")
        with old_package.open("rb") as stream:
            old_fits = pickle.load(stream)
        destination = out/"frozen"
        destination.mkdir(exist_ok=True)
        frozen_hashes = {}
        for split, panel in panels.items():
            path = destination/f"{split}_predictions.jsonl"
            save_forecasts(path, panel, old_fits)
            frozen_hashes[split] = sha(path)
        extra.update(frozen_package_sha256=sha(old_package), frozen_predictions_sha256=frozen_hashes,
                     original_lock_sha256=sha(previous_run/"models/lock.json"),
                     native_sha256=native_sha, refit_source_sha256=sha(HERE/"bounded_population_fit.py"))
    save_json(lock_path, dict(**extra, winner=best, models=FAMILIES, validation_rmse=val_rmse,
              selected=selected, candidates=trials, learning_curve=curve, curve_parameters=descriptions,
              package_file="fits.pkl", package_sha256=sha(out/"fits.pkl"), winner_sha256=sha(out/"winner.pkl"),
              plan_sha256=sha(PLAN_FILE), label_sha256=hashes, predictions_sha256=pred_hashes,
              draw_sha256={k:v["draw_sha256"] for k,v in features.items()},
              feature_sha256={k:v["features_sha256"] for k,v in features.items()},
              source_sha256={filename:sha(HERE/filename) for filename in (
                  Path(__file__).name, "population_model_inputs.py", "population_models.py", "population_optimal_net.py",
                  "population_transfer.py", "population_exact.py", "population_inference.py", "features.py", "jump_model.py")}))
    print("Frozen validation winner:", best, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command", choices=("features", "lock"))
    cli.add_argument("--run", type=Path, default=RUN)
    cli.add_argument("--split", choices=SPLITS)
    args = cli.parse_args()
    with threadpool_limits(1):
        if args.command == "lock":
            lock(args.run)
        elif args.split:
            panel = Panel.load(args.run, args.split)
            print(args.split, "positions", len(panel.rows), "settlements", len(panel.indices))
        else:
            cli.error("features requires --split")
