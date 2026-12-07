"""Plot the learned, clipped Janowski x across positions in the cube-vig study."""
from collections import Counter
import json
from pathlib import Path
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import DEFAULT_RUN, dump, sha
from features import build_features

HERE = Path(__file__).resolve().parent
EDGES = np.linspace(0, 1, 21)
SPREAD_TOL = 1e-6


def describe(x, w):
    order = np.argsort(x, kind="stable")
    cumul = np.cumsum(w[order])
    quantiles = x[order][np.searchsorted(cumul, cumul[-1] * np.array([.1, .25, .5, .75, .9]))]
    mass, _ = np.histogram(x, bins=EDGES, weights=w)
    percent = 100 * mass / w.sum()
    assert np.isclose(percent.sum(), 100)
    return {"rows": len(x), "weight": float(w.sum()), "pct_by_bin": percent,
            "mean": np.average(x, weights=w),
            "sd": np.sqrt(np.average((x - np.average(x, weights=w))**2, weights=w)), "p10_p25_median_p75_p90": quantiles,
            "pct_at_0": 100 * w[x == 0].sum() / w.sum(),
            "pct_at_1": 100 * w[x == 1].sum() / w.sum()}


def distribution(run):
    freeze = json.loads((run / "fit.json").read_text())["artifacts"]
    for name in ("models.pkl", "features.npz", "dataset.jsonl"):
        assert sha(run / name) == freeze[name]
    with (run / "models.pkl").open("rb") as stream:
        model = pickle.load(stream)["learned_life"].model
    with np.load(run / "features.npz") as z:
        small, race = z["small"], z["race"].astype(bool)
        dead, live, ids = z["dead"], z["live"], z["row_ids"]
        lo, hi = z["hard_lower"], z["hard_upper"]
    rows, counts, splits, roots, race_ids = [], Counter(), [], [], []
    with (run / "dataset.jsonl").open(encoding="utf-8") as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            assert row["id"] == ids[i]
            key = (row["split"], row["root_id"])
            counts[key] += 1
            splits.append(key[0])
            roots.append(key[1])
            if race[i] and key[0] != "validation":
                rows.append(row)
                race_ids.append(i)
    # Carry forward the board-valid pure-race inputs used in bounded_races.py.
    f = build_features(rows, bound_probabilities=True)
    assert np.array_equal(f["row_ids"], ids[race_ids])
    small[race_ids], dead[race_ids], live[race_ids] = f["small"], f["dead"], f["live"]
    lo[race_ids], hi[race_ids] = f["hard_lower"], f["hard_upper"]
    x = np.clip(model.predict(small), 0., 1.)
    assert np.isfinite(x).all()
    w = np.array([1 / counts[k] for k in zip(splits, roots)])
    splits = np.array(splits)
    sensitive = np.abs(np.clip(live, lo, hi) - np.clip(dead, lo, hi)) > SPREAD_TOL
    result = {"edges": EDGES, "spread_tolerance": SPREAD_TOL, "model_sha256":freeze["models.pkl"]}
    for split in ("train", "test"):
        subset = splits == split
        result[split] = {"All positions":describe(x[subset], w[subset]),
                         "inactive_rows":int(np.sum(subset & ~sensitive))}
        for name, group in (("All sensitive", np.ones(len(x), bool)), ("Contact", ~race), ("Pure race", race)):
            include = subset & sensitive & group
            result[split][name] = describe(x[include], w[include])
    return result


def plot(stats):
    ink, blue, orange = "#182b36", "#377d88", "#c15c21"
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 7.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.11, right=.965, top=.805, bottom=.15, hspace=.43)
    fig.text(.11,.953,"How much cube life does the model predict?",fontweight="bold",fontsize=20,color=ink)
    fig.text(.11,.915,"All model outputs, with contact and race detail where cube life affects equity",
             fontsize=10.6,color=ink)
    legend = [Patch(facecolor=blue, label="Training positions"),
              Line2D([0],[0],color=orange,lw=2,label="Held-out positions")]
    fig.legend(handles=legend, loc="upper left",bbox_to_anchor=(.103,.892),ncol=2,
               frameon=False,borderaxespad=0,fontsize=10)
    max_height = max(max(stats[s][k]["pct_by_bin"]) for s in ("train","test")
                     for k in ("All positions","Contact","Pure race"))
    for ax, name in zip(axes, ("All positions","Contact","Pure race")):
        fit, held = stats["train"][name], stats["test"][name]
        ax.bar(EDGES[:-1],fit["pct_by_bin"],width=.048,align="edge",color=blue,zorder=2)
        ax.stairs(held["pct_by_bin"],EDGES,color=orange,lw=2.2,zorder=3,baseline=None)
        title = name if name == "All positions" else name + "  ·  where x affects equity"
        ax.set_title(title,loc="left",color=ink,fontsize=12,fontweight="bold",pad=5)
        ax.set_title(f'{fit["rows"]:,} train  ·  {held["rows"]:,} held out',loc="right",color="#495e69",fontsize=9,pad=5)
        ax.grid(axis="y",alpha=.22,zorder=0)
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.spines[["left","right","top"]].set_visible(False)
        ax.spines["bottom"].set_color("#aab7bb")
        ax.tick_params(length=0,labelcolor=ink)
        ax.set_ylim(0,max_height*1.08)
    axes[-1].set_xlim(-.001,1.001)
    axes[-1].set_xticks(np.arange(11)/10)
    axes[-1].set_xlabel("Cube-life index   (0 = dead,  1 = fully live)",color=ink,fontsize=11,labelpad=9)
    fig.text(.11,.047,"Each parent decision has equal total weight. Percentages sum to 100% within each series and panel.",
             color="#495e69",fontsize=9)
    fig.savefig(HERE/"cube_life_histogram.png",dpi=170,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        stats = distribution(DEFAULT_RUN)
    dump(DEFAULT_RUN / "cube_life_distribution.json", stats)
    plot(stats)
    for phase in ("train","test"):
        for label, row in stats[phase].items():
            if isinstance(row,dict):
                print(phase,label,row["rows"],round(row["mean"],3),row["p10_p25_median_p75_p90"].round(3),round(row["pct_at_1"],2))

