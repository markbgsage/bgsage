"""Evaluate a potential teacher on the full panel. Only aggregate diagnostics are saved."""
import json
import numpy as np

from prepare import LOCAL, dataset
from score import money
from panel_score import summarize


def run():
    rows = dataset("unlimited")["decisions"]
    bot = money.SageBot(eval_level="3ply",model="stage13",parallel_threads=1)
    panel = np.load(LOCAL / "panel_unlimited.npz")
    plays,cube,by_tier = [],[],{}
    for i,r in enumerate(rows,1):
        record = money._score_entry(bot,r)
        assert record and record["scored"]
        loss = sum(s["error"] for s in record["scored"])
        (plays if r["kind"]=="checker" else cube).append(loss)
        group = by_tier.setdefault(r["tier"],[0,0.])
        group[0]+=len(record["scored"])
        group[1]+=loss
        if i%1000==0:
            print(i,"positions graded",flush=True)
    stats = summarize(panel,np.array(plays),np.array(cube))
    stats["by_tier"] = {k:dict(n=n,pr=500*loss/n) for k,(n,loss) in by_tier.items()}
    (LOCAL / "depth.json").write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=="__main__":
    run()
