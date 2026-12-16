"""Paired differences with whole-game resampling. Keep cube actions fixed by default."""
import json
import numpy as np
import torch

from contrast import Compare, eligible
from final_score import interval
from prepare import LOCAL


def tensors(panel):
    x, s, ids, v = (torch.from_numpy(panel[k]) for k in ("x", "scores", "ids", "valid"))
    return x.float(), s.float(), eligible(s, ids, v)


def result(panel, picks, cube=None):
    y = panel["y"]
    lost = y[np.arange(len(y)), picks]
    assert panel["valid"][np.arange(len(y)), picks].all()
    return summarize(panel, lost, cube, int((picks!=0).sum()))


def summarize(panel, lost, cube=None, changed=None):
    y, c = panel["y"], panel["cube"]
    cube = c[:, 3] if cube is None else cube
    count = np.r_[np.ones(len(y)), c[:, 1]]
    n = count.sum()
    err = np.r_[lost, cube]
    paired = np.r_[y[:, 0], c[:, 3]]
    ref = np.r_[panel["base"], c[:, 2]]
    labels, ids = np.unique(np.r_[panel["seed"], c[:, 0]], return_inverse=True)
    delta = np.stack([err-ref, err-paired], axis=1)
    totals = np.zeros((len(labels), 2))
    np.add.at(totals, ids, delta)
    ci = interval(totals, np.bincount(ids, weights=count))
    return dict(groups=len(labels), decisions=int(n), checker=500*lost.mean(),
                cube=500*cube.sum()/c[:, 1].sum(), pr=500*err.sum()/n,
                delta_s13=500*(err-ref).sum()/n, ci_s13=ci[0],
                delta_paired=500*(err-paired).sum()/n, ci_paired=ci[1],
                changed=changed, improved=int((lost < y[:, 0]).sum()),
                worsened=int((lost > y[:, 0]).sum()))


@torch.no_grad()
def compare():
    results = {}
    for name in ("unlimited", "pasko", "fresh"):
        with np.load(LOCAL / f"panel_{name}.npz") as panel:
            x, s, mask = tensors(panel)
            rows = {"paired":result(panel, np.zeros(len(x), int))}
            for arm in ("joint", "direct", "label"):
                net = Compare()
                net.load_state_dict(torch.load(LOCAL / f"compare_{arm}.pt", weights_only=True,
                                               map_location="cpu"))
                adj, _ = net(x, s, mask)
                adjusted = (s+adj).masked_fill(~torch.from_numpy(panel["valid"]), -torch.inf)
                rows[arm] = result(panel, adjusted.argmax(1).numpy())
            for k, r in rows.items():
                print(name, k, round(r["pr"],5), r["changed"], r["ci_s13"])
            results[name] = rows
    (LOCAL / "compare_scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare()
