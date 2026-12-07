"""Plot the calibrated archive life index for no-double and take on held-out turns."""
import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import dump
from population_compare import RUN
from population_model_inputs import read_rows
from population_transfer import branch_heads


def run(root):
    out=root/"selection"
    with (out/"winner.pkl").open("rb") as handle:
        fit=pickle.load(handle)
    if (fit["kind"],fit.get("method"))!=("transfer","life"):
        raise ValueError("This figure describes the calibrated archive life estimator")
    rows=read_rows(root/"draw.jsonl")
    held=np.array([r["split"]=="test" for r in rows])
    with np.load(root/"models"/"features.npz",allow_pickle=False) as z:
        f={k:z[k][held] for k in z.files}
    heads=branch_heads(f,{fit["archive_key"]:fit["model"]})
    results={}
    fig,axes=plt.subplots(2,1,figsize=(7,4.7),sharex=True,layout="constrained")
    for branch,ax in zip(("nd","take"),axes):
        taken=branch=="take"
        prefix="bounded_take_" if taken else "bounded_"
        dead,live=f[prefix+"dead"],f[prefix+"live"]
        # This is the latent interpolation before either input branch hits a physical bound.
        x=fit["alpha"]*heads["life_index_"+branch]+(1-fit["alpha"])*f["cube_x"]
        use=f["can_offer"] if taken else np.ones(len(x),bool)
        results[branch]={}
        for name,sub in (("all",use),("race",use&f["race"].astype(bool)),
                         ("contact",use&~f["race"].astype(bool)),("span_over_005",use&(abs(live-dead)>.005))):
            vals=x[sub]
            results[branch][name]=dict(n=len(vals),mean=vals.mean(),std=vals.std(),
                                      p10_p50_p90=np.quantile(vals,[.1,.5,.9]).tolist())
        vals=x[use]
        ax.hist(vals,bins=np.linspace(0,1,26),color="#17776b" if taken else "#2a5581",
                edgecolor="white",linewidth=.7)
        ax.axvline(np.median(vals),color="#161d26",linestyle="--",linewidth=1)
        stem="Accepted double" if taken else "No double"
        ax.set_title(f"{stem}   ·   {len(vals)} turns   ·   median {np.median(vals):.2f}",loc="left",fontsize=11)
        ax.set_ylabel("Turns")
        ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    axes[-1].set(xlabel="Calibrated cube-life index before payout bounds",xlim=(0,1))
    fig.savefig(out/"cube_life_distribution.png",dpi=170)
    plt.close(fig)
    dump(out/"cube_life_distribution.json",dict(coefficient=fit["alpha"],splits=results))
    print(json.dumps({k:v["all"] for k,v in results.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=RUN)
    with threadpool_limits(1):
        run(p.parse_args().run)
