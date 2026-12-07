"""Score the locked cube-vig models on fresh games, with paired game-cluster intervals.

Run from the engine checkout after model selection and test labels complete:
    python experiments/cube_vig/population_large_score.py
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from preroll_population import REPO, read, sha, state_id
from preroll_sample_audit import race


RUN = REPO / "logs/cube_vig_population_large"
SPLITS = ("train", "validation", "test")
CONTROLS = ("janowski", "frozen_ridge")
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 81861


def verify_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Frozen artifact changed: {path}")


def vector(values):
    result = np.array(values, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite scalar in benchmark input")
    return result


def checked_predictions(draw, forecasts, models):
    if len({r["id"] for r in draw}) != len(draw):
        raise ValueError("Repeated occurrence ID")
    for row, pred in zip(draw, forecasts, strict=True):
        if (any(row[k] != pred[k] for k in ("id", "group", "split"))
                or bool(pred["race"]) != race(row["board"])
                or set(pred["models"]) != set(models)):
            raise ValueError(f"Misaligned forecast for {row['id']}")
        for name, values in pred["models"].items():
            cf, vig = values["cf"], values["vig"]
            if not np.isclose(cf - pred["cubeless"], vig, atol=2e-6, rtol=0):
                raise ValueError(f"Invalid additive vig in {row['id']}/{name}")
            if name == "optimal_net":
                continue
            nd, dt = values["nd"], values["dt"]
            expected = max(nd, min(1, dt, 2 * dt)) if row["can_offer"] else nd
            if not np.isclose(expected, cf, atol=3e-6, rtol=0):
                raise ValueError(f"Invalid branch aggregation in {row['id']}/{name}")


def verify_lock(run):
    # Everything in this function precedes opening the held-out reference.
    directory = run / "models"
    lock_path = directory / "lock.json"
    lock = json.loads(lock_path.read_bytes())
    models = lock["models"]
    if len(set(models)) != len(models) or not set(CONTROLS) <= set(models):
        raise ValueError("Invalid model list")
    verify_hash(directory / lock["package_file"], lock["package_sha256"])
    verify_hash(directory / "winner.pkl", lock["winner_sha256"])
    verify_hash(Path(__file__).with_name("large_fit_plan.json"), lock["plan_sha256"])
    if set(lock["label_sha256"]) != {"train", "validation"}:
        raise ValueError("Fit lock must list exactly the two development label files")
    for split, digest in lock["label_sha256"].items():
        verify_hash(run / split / "labels/labels.jsonl", digest)
    splits, predictions, sources = {}, {}, {}
    for split in SPLITS:
        draw_file = run / split / "draw.jsonl"
        forecast_file = directory / f"{split}_predictions.jsonl"
        verify_hash(draw_file, lock["draw_sha256"][split])
        verify_hash(forecast_file, lock["predictions_sha256"][split])
        splits[split], predictions[split] = read(draw_file), read(forecast_file)
        if any(r["split"] != split for r in splits[split]):
            raise ValueError(f"Invalid split in {draw_file}")
        checked_predictions(splits[split], predictions[split], models)
        sources[split] = json.loads((run / split / "manifest.json").read_bytes())
        verify_hash(draw_file, sources[split]["outputs"]["draw.jsonl"])
    split_groups = [set(sources[s]["eligible_turns_by_game"]) for s in SPLITS]
    if len(set.union(*split_groups)) != sum(map(len, split_groups)):
        raise ValueError("A game group occurs in multiple splits")
    seeds = [{r["seed"] for r in split} for split in splits.values()]
    if len(set.union(*seeds)) != sum(map(len, seeds)):
        raise ValueError("A sampled game seed occurs in multiple splits")
    validation = read(run / "validation/labels/labels.jsonl")
    if [r["id"] for r in validation] != [r["id"] for r in splits["validation"]]:
        raise ValueError("Validation identities differ from frozen forecasts")
    y = vector([r["target_vig"] for r in validation])
    val = {m:float(np.mean((vector([r["models"][m]["vig"] for r in predictions["validation"]]) - y)**2)**.5)
           for m in models}
    if (set(val) != set(lock["validation_rmse"])
            or any(abs(val[m] - lock["validation_rmse"][m]) > 1e-6 for m in val)
            or val[lock["winner"]] > min(val.values()) + 1e-9):
        raise ValueError("Locked validation results do not reproduce")
    return lock, splits, predictions["test"], sources["test"]


def bootstrap_rmse(games, frame_games, errors):
    """Jointly resample complete games and retain equal weight per selected turn."""
    indices = {game:i for i, game in enumerate(frame_games)}
    game_ids = [indices[g] for g in games]
    n = len(frame_games)
    # Sum squared errors per game in each model column. Column zero counts turns.
    stats = np.empty((n, errors.shape[1] + 1))
    stats[:, 0] = np.bincount(game_ids, minlength=n)
    for i, column in enumerate(errors.T):
        stats[:, i+1] = np.bincount(game_ids, weights=column**2, minlength=n)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = []
    for start in range(0, BOOTSTRAP_SAMPLES, 128):
        batch = min(128, BOOTSTRAP_SAMPLES - start)
        draws = rng.integers(n, size=(batch, n))
        # Bincount the multiplicity of each game within each bootstrap replicate.
        counts = np.bincount((draws + np.arange(batch)[:, None] * n).ravel(),
                             minlength=batch*n).reshape(batch, n)
        totals = counts @ stats
        positive = totals[:, 0] > 0
        estimates.append(np.sqrt(totals[positive, 1:] / totals[positive, :1]))
    return np.concatenate(estimates)


def metrics(draw, models, features, references, mask, frame_games, winner):
    games = np.array([r["group"] for r in draw])[mask]
    cl, raw, vig, cf = (v[mask] for v in features)
    target = {k:v[mask] for k, v in references.items()}
    errors = vig - target["target_vig"][:, None]
    errors_cf = cf - target["target_cf"][:, None]
    rmse = np.sqrt(np.mean(errors**2, axis=0))
    raw_base_rmse = np.sqrt(np.mean((vig + raw[:, None] - target["target_cf"][:, None])**2, axis=0))
    bs = bootstrap_rmse(games, frame_games, errors)
    out = {}
    controls = list(dict.fromkeys((*CONTROLS, winner)))
    if "ridge" in models and "ridge" not in controls:
        controls.append("ridge")
    for i, name in enumerate(models):
        pairs = {}
        for control in controls:
            c = models.index(control)
            pairs[control] = dict(reduction=float(rmse[c] - rmse[i]),
                                  ci95=np.quantile(bs[:, c] - bs[:, i], [.025, .975]).tolist())
        out[name] = dict(vig_rmse=float(rmse[i]), vig_mae=float(abs(errors[:, i]).mean()),
                         vig_bias=float(errors[:, i].mean()), cf_rmse=float(np.mean(errors_cf[:, i]**2)**.5),
                         cf_rmse_on_raw_base=float(raw_base_rmse[i]),
                         crossfit_vig_rmse=float(np.mean((vig[:, i]-target["crossfit_vig"])**2)**.5),
                         comparisons=pairs)
    return dict(n=len(games), sampled_games=len(set(games)), frame_games=len(frame_games),
                rms_cubeless_error=float(np.mean((cl-target["target_cl"])**2)**.5), scores=out)


def cube_actions(draw, forecasts, labels, models):
    # Compare only the roller's offer decision. Price any offer with the
    # reference receiver taking the best legal response for that receiver.
    legal = [i for i,r in enumerate(draw) if r["can_offer"]]
    ref_nd = vector([labels[i]["equity_nd"] for i in legal])
    ref_dt = vector([labels[i]["equity_dt"] for i in legal])
    ref_offer = np.minimum(1., np.minimum(ref_dt, 2*ref_dt))
    target = ref_offer > ref_nd
    if any(bool(double) != (labels[i]["root_action"] != "nd") for i, double in zip(legal, target)):
        raise ValueError("Pooled reference offer decision differs from stored label")
    decisions = {}
    for name in models:
        if "nd" not in forecasts[legal[0]]["models"][name]:
            continue
        nd, dt = (vector([forecasts[i]["models"][name][k] for i in legal]) for k in ("nd","dt"))
        offer = np.minimum(1., np.minimum(dt, 2*dt)) > nd
        regret = np.maximum(ref_nd, ref_offer) - np.where(offer, ref_offer, ref_nd)
        false_offers = int((offer & ~target).sum())
        missed_offers = int((~offer & target).sum())
        decisions[name] = dict(offers=int(offer.sum()), false_offers=false_offers, missed_offers=missed_offers,
                               disagreements=false_offers + missed_offers,
                               mean_equity_loss_per_legal_offer_turn=float(regret.mean()),
                               mean_equity_loss_per_realized_turn=float(regret.sum()/len(draw)))
    return dict(legal_offer_turns=len(legal), reference_offers=int(target.sum()), by_model=decisions,
                units="current-cube equity; roller's choice only, receiver uses reference response",
                reference="pooled rollout branch comparisons, including close decisions subject to simulation noise")


def plot_improvement(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = {"janowski":"Janowski", "guarded_janowski":"Bounded Janowski", "frozen_ridge":"Original ridge (640 turns)",
              "network_life":"Cube life by network", "state_life":"Position-dependent cube life", "jump":"Jump volatility",
              "ridge":"Refitted ridge", "branch_net":"Neural network by cube branch", "optimal_net":"Neural network on optimal vig",
              "transfer_life":"Archive cube-life model", "transfer_net":"Archive board network"}
    names = [name for name in result["test_ranking"] if name != "janowski"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.axvline(0, color="#6a7079", linewidth=1)
    for i, name in enumerate(names):
        comp = result["scopes"]["all"]["scores"][name]["comparisons"]["janowski"]
        color = "#00686c" if name == result["winner"] else "#445268"
        ax.plot(comp["ci95"], [i, i], color=color, linewidth=1.8)
        ax.plot(comp["reduction"], i, marker="o", color=color, markersize=5)
    ax.set_yticks(range(len(names)), [titles[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlabel("Reduction in vig RMSE versus Janowski (current-cube units)")
    ax.set_title(f"{result['scopes']['all']['n']:,} fresh unlimited-play turns", loc="left", pad=12)
    ax.grid(axis="x", linewidth=.4, alpha=.4)
    ax.spines[["top","left","right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for label, name in zip(ax.get_yticklabels(), names):
        if name == result["winner"]:
            label.set_color("#00686c")
            label.set_weight("bold")
    fig.text(.02, .02, "Lines show paired 95% whole-game bootstrap intervals. Bold marks the validation choice.", fontsize=9)
    fig.tight_layout(rect=[0,.055,1,1])
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def score(run):
    lock, split, forecast, manifest = verify_lock(run)
    draw = split["test"]
    models = list(lock["models"])
    winner = lock["winner"]
    train_states = {state_id(r) for r in split["train"]}
    val_states = {state_id(r) for r in split["validation"]}
    states = [state_id(r) for r in draw]
    frame = sorted(manifest["eligible_turns_by_game"])
    inclusion = len(draw) / sum(manifest["eligible_turns_by_game"].values())
    if not all(abs(r["inclusion_probability"] - inclusion) < 1e-12 for r in draw):
        raise ValueError("Test draw is not uniform over the realized test turns")
    label_dir = run / "test/labels"
    meta = json.loads((label_dir / "manifest.json").read_bytes())
    if (meta["protocol"]["draw_sha256"] != lock["draw_sha256"]["test"]
            or meta["completed_batches"] != meta["planned_batches"]
            or meta["completed_occurrences"] != {"test":len(draw)}
            or meta["complete_states"] != len(set(states))):
        raise ValueError("Held-out references incomplete or from different draw")
    labels = read(label_dir / "labels.jsonl")
    if [r["id"] for r in labels] != [r["id"] for r in draw]:
        raise ValueError("Held-out labels do not match draw")
    references = {k:vector([r[k] for r in labels]) for k in ("target_cl","target_cf","target_vig","crossfit_vig")}
    if not np.allclose(references["target_cf"]-references["target_cl"], references["target_vig"],
                       atol=1e-8, rtol=0):
        raise ValueError("Rollout vig inconsistency")
    for row, actual in zip(draw, labels, strict=True):
        nd, dt = actual["equity_nd"], actual["equity_dt"]
        if row["can_offer"] != (dt is not None):
            raise ValueError(f"Offered branch availability differs for {row['id']}")
        expected = max(nd, min(1., dt, 2*dt)) if row["can_offer"] else nd
        if abs(expected-actual["target_cf"]) > 1e-7:
            raise ValueError(f"Reference branches do not match target for {row['id']}")
    cl = vector([r["cubeless"] for r in forecast])
    raw_cl = vector([r["raw_cubeless"] for r in forecast])
    vig, cf = (vector([[r["models"][m][k] for m in models] for r in forecast]) for k in ("vig", "cf"))
    exact = np.array([bool(r["exact"]) for r in forecast])
    if np.any(np.ptp(cf[exact], axis=1) > 2e-6):
        raise ValueError("Fitted models differ on exact settlements")
    if np.any(abs(raw_cl[~exact] - cl[~exact]) > 2e-6):
        raise ValueError("Cubeless base differs outside exact settlements")
    physical_race = np.array([bool(r["race"]) for r in forecast])
    owners = np.array([r["owner"] for r in draw])
    unseen_mask = np.array([s not in train_states and s not in val_states for s in states])
    scopes = {"all":np.ones(len(draw),dtype=bool), "race":physical_race, "contact":~physical_race,
              **{owner:owners==owner for owner in ("centered","player","opponent")},
              "unseen_in_training_or_validation":unseen_mask}
    tables = {k:metrics(draw, models, (cl,raw_cl,vig,cf), references, mask, frame, winner)
              for k,mask in scopes.items() if mask.any()}
    scores = tables["all"]["scores"]
    raw_janowski = vector([r["raw_janowski_cf"] for r in forecast])
    result = dict(winner=winner, test_ranking=sorted(models,key=lambda name:scores[name]["vig_rmse"]),
                  primary="Per realized turn in test, predicted vig minus independently rolled cubeful vs cubeless difference",
                  validation_rmse=lock["validation_rmse"], bootstrap=dict(samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED,
                  unit="whole source game, including unsampled games", interval="paired pointwise percentile",
                  direction="control RMSE minus candidate RMSE",
                  conditional="Intervals use frozen fitted models and rollout labels. Natural recurrences share a rollout within each split."),
                  reference=dict(exact=int(exact.sum()),
                      max_exact_rollout_cl_error=float(abs(cl[exact]-references["target_cl"][exact]).max(initial=0)),
                      max_exact_rollout_cf_error=float(abs(cf[exact, 0]-references["target_cf"][exact]).max(initial=0)),
                      vig_se_median=float(np.median([r["vig_se"] for r in labels])),
                      vig_se_rms=float(np.mean([r["vig_se"]**2 for r in labels])**.5),
                      half_action_disagreements=sum(r["half_actions"][0] != r["half_actions"][1] for r in labels),
                      root_actions=dict(Counter(r["root_action"] for r in labels)),
                      paths_per_policy=dict(Counter(r["n_trials"] for r in labels))),
                  overlap=dict(unique_test_states=len(set(states)),test_visits_also_in_train=sum(s in train_states for s in states),
                               test_visits_also_in_validation=sum(s in val_states for s in states)),
                  deployed_janowski_before_exact=dict(
                      vig_rmse=float(np.mean((raw_janowski-raw_cl-references["target_vig"])**2)**.5),
                      cf_rmse=float(np.mean((raw_janowski-references["target_cf"])**2)**.5)),
                  cube_actions=cube_actions(draw,forecast,labels,models),
                  scopes=tables, lock_sha256=sha(run/"models/lock.json"), draw_sha256=lock["draw_sha256"]["test"],
                  forecast_sha256=lock["predictions_sha256"]["test"], label_sha256=sha(label_dir/"labels.jsonl"),
                  scorer_sha256=sha(Path(__file__)))
    out = run / "scores.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(out)
    plot_improvement(result, run / "benchmark_comparison.png")
    for name in result["test_ranking"]:
        print(f"{name:20s} vig {scores[name]['vig_rmse']:.6f}  cubeful {scores[name]['cf_rmse']:.6f}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    with threadpool_limits(1):
        score(parser.parse_args().run)
