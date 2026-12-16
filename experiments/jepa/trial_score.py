"""Compare locked models on complete panels, including fresh unseen turns."""
import json
import numpy as np
import torch

from panel_score import tensors, result
from prepare import LOCAL
from student_score import model, packed, adjusted
from opportunity import Opportunity, Masks, features


def panels():
    for name in ("unlimited", "pasko", "fresh"):
        with np.load(LOCAL / f"panel_{name}.npz") as d:
            p = {k:d[k] for k in d.files if k!="sha"}
            yield name,p
            if name=="fresh":
                keep = np.load(LOCAL / "fresh_novel.npz")
                yield "unseen",{k:v[keep["cube" if k in ("double","take","cube","cx") else "play"]]
                                for k,v in p.items()}


@torch.no_grad()
def run():
    out = {}
    fixed = json.loads((LOCAL / "student_scores.json").read_text())
    for name,panel in panels():
        x,s,mask = tensors(panel)
        valid = torch.from_numpy(panel["valid"])
        ctx,e = features(x,s,mask,Masks("cpu"))
        scores = {}
        for mode in ("pool","roll"):
            net = Opportunity(mode)
            net.load_state_dict(torch.load(LOCAL / f"chance_{mode}.pt",weights_only=True,map_location="cpu"))
            scores[mode] = s+net(ctx,e,mask)
        for tag in fixed:
            arm, fmt = tag.split("_")
            net = model(arm)
            v = torch.zeros_like(s)
            v[mask] = packed(net,x[mask]) if fmt=="int8" else net(x[mask])[0]
            scores[tag] = adjusted(s,v,mask,fixed[tag]["weight"])
        out[name] = {}
        for tag,score in scores.items():
            assert torch.isfinite(score).all()
            picks = score.masked_fill(~valid,-torch.inf).argmax(1).numpy()
            row = result(panel,picks)
            out[name][tag] = row
            print(name,tag,round(row["pr"],5),row["changed"],flush=True)
    (LOCAL / "tactical_scores.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
