"""Plot the primary frozen comparison in milli-equity per current cube."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "logs" / "cube_vig"


def plot():
    scores = json.loads((RUN / "scores.json").read_text())
    all_models = scores["all"]["models"]
    base = all_models["janowski"]["vig_rmse"]
    methods = [("learned_life", "Learned cube life"), ("board_net", "Board neural net"),
               ("analogue", "Similar-position residual"), ("jump", "Higgins jump model")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios":[1.13,1]})
    colors = ["#126b70", "#3769a0", "#945d23", "#765980"]
    y = np.arange(len(methods))
    for i, (model, name) in enumerate(methods):
        m = all_models[model]
        improvement = 1000 * (base - m["vig_rmse"])
        lo, hi = -1000 * np.array(m["paired_rmse_delta_ci95"])[::-1]
        left.plot([lo, hi], [i, i], color=colors[i], lw=2.2)
        left.scatter([improvement],[i],s=60,color=colors[i],zorder=3)
    left.set_yticks(y, [m[1] for m in methods])
    left.set_ylim(3.55,-.55)
    left.axvline(0, color="#4b5154", lw=1, ls="--")
    left.set_xlabel("Reduction in vig RMSE (milli-equity)")
    left.set_title("Gain over current 1P", loc="left", weight="bold")
    cohorts = ["broad","specialist","race"]
    display = ["Game archives","Specialist families","Pure races"]
    for i, (model, name) in enumerate([("janowski","Current 1P"), *methods[:2]]):
        values = [1000*scores[c]["models"][model]["vig_rmse"] for c in cohorts]
        right.barh(np.arange(3) + (i-1)*.23,values,.21,color=(["#a4a7a8"]+colors[:2])[i],label=name)
    right.set_yticks(range(3),display)
    right.invert_yaxis()
    right.set_xlabel("Vig RMSE (milli-equity)")
    right.set_title("Accuracy by position type", loc="left", weight="bold")
    right.legend(loc="upper left",bbox_to_anchor=(0,-.23),frameon=False,fontsize=8,ncol=3)
    for ax in (left,right):
        ax.grid(axis="x",alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[["top","right","left"]].set_visible(False)
    fig.tight_layout(w_pad=2.8)
    fig.savefig(HERE/"comparison.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot()

