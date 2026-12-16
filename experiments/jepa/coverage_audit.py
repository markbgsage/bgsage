"""Reference-only arithmetic bounds. Never imported by the player or the trainer."""
import json
import numpy as np
from prepare import LOCAL
from compact import LIMIT


def run():
    with np.load(LOCAL / "panel_unlimited.npz") as p:
        y,valid,s,ids,c = (p[k] for k in ("y","valid","scores","ids","cube"))
    cutoff = json.loads((LOCAL / "trigger.json").read_text())["cutoff"]
    near = valid & (s>=s[:,:1]-LIMIT)
    contact = near & ((ids<29)|~near).all(1,keepdims=True)
    narrow = contact & (s[:,0:1]-s[:,1:2]<=cutoff)
    n = len(y)+c[:,1].sum()
    fixed = 500*c[:,3].sum()/n
    base = 500*y[:,0].sum()/n
    out = dict(cube_contribution=fixed,checker_contribution=base)
    for tag,m in [("gated",narrow),("joint",contact),("any_three",valid)]:
        # Even perfect information cannot do better than the minimum loss
        # inside the allowed set. Ignore correction size limits for optimism.
        lower = np.minimum(y[:,0],np.where(m,y,np.inf).min(1))
        bound = 500*lower.sum()/n
        out[tag] = dict(eligible=int((m.sum(1)>1).sum()),with_fixed_cube=bound+fixed,
                        with_perfect_cube=bound,required_share=(base+fixed-.5)/(base-bound))
    print(out)
    (LOCAL / "coverage.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    run()
