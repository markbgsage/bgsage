"""Test whether frozen features predict a player's next observed game plan."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from fresh import games
from prepare import LOCAL, encode
from score import context
from student_score import model
from bgsage import classify_game_plan


def observations():
    records = games()
    used = np.load(LOCAL / "fresh_novel.npz")["play"]
    lookup = {(r["seed"],r["turn"]):r for r in records}
    sample = []
    for r, keep in zip((r for r in records if r["kind"]=="checker"),used,strict=True):
        later = lookup.get((r["seed"],r["turn"]+2))
        if keep and later:
            assert later["player"]==r["player"]
            # The move the simulated player actually made. Do not feed rolls,
            # game IDs, future boards or reference equities to the classifier.
            post = r["moves"][0]["board"]
            sample.append((post,context(r),r["seed"],classify_game_plan(post),later["game_plan"]))
    b,c,seed,now,next_plan = map(np.asarray,zip(*sample))
    names,labels = np.unique(next_plan,return_inverse=True)
    assert len(names)==5
    return encode(b.astype(np.int8), c.astype(np.int16)),seed,np.searchsorted(names,now),labels,names


def probe(x,seed,y):
    pred = np.empty_like(y)
    for f in range(5):
        test = seed%5==f
        a,b = x[~test].astype(float),y[~test]
        mean,std = a.mean(0),a.std(0).clip(min=1.e-5)
        z = np.column_stack(((a-mean)/std,np.ones(len(b))))
        w = len(b)/(5*np.bincount(b)[b])
        left = z.T*w
        # Fixed regularization. Test folds have no influence on the fit.
        coef = np.linalg.solve(left@z+np.eye(z.shape[1])*100,left@np.eye(5)[b])
        pred[test] = (np.column_stack(((x[test]-mean)/std,np.ones(test.sum())))@coef).argmax(1)
    return pred


def evaluate(pred,y,now):
    recall = [np.mean(pred[y==i]==i) for i in range(5)]
    return dict(accuracy=np.mean(pred==y),balanced_accuracy=np.mean(recall),
                recall=recall,changed_accuracy=np.mean(pred[now!=y]==y[now!=y]))


@torch.no_grad()
def run():
    x,seed,now,y,names = observations()
    rows = dict(n=len(y),games=len(np.unique(seed)),changes=int((now!=y).sum()),plans=names.tolist(),
                persistence=evaluate(now,y,now),raw=evaluate(probe(x,seed,y),y,now))
    xt = torch.from_numpy(x)
    forecasts = ["swing_forecast_"+a+s for a in ("direct","jepa","decorrelated") for s in ("","_repeat")]
    for arm in ("swing_direct","swing_jepa","swing_direct_repeat","swing_jepa_repeat","value","joint",*forecasts):
        net = model(arm)
        if arm in forecasts:
            z = net.predict(xt).numpy()
            rows[arm] = dict(forecast27=evaluate(probe(z,seed,y),y,now))
            print(arm,round(rows[arm]["forecast27"]["balanced_accuracy"],4))
            continue
        a,b = net.stem(F.pad(xt[:,:283],(0,5))).chunk(2,-1)
        h = a*b.relu()
        _,z = net(xt)
        gate = net.gate(torch.cat([z,h,F.pad(xt[:,297:],(0,9))],-1))
        rows[arm] = {}
        for name,v in (("body64",z),("gate16",gate[:,27:43])):
            rows[arm][name] = evaluate(probe(v.numpy(),seed,y),y,now)
        print(arm,[round(t["balanced_accuracy"],4) for t in rows[arm].values()])
    print(rows["n"],rows["changes"],rows["persistence"],rows["raw"])
    (LOCAL / "strategic_probe.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
