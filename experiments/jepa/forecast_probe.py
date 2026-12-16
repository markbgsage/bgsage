"""Measure information about opponent-roll swings on separate Stage 12 boards."""
import json
import numpy as np
import torch

from freeze_data import extract
from novel import packed
from prepare import LOCAL, encode, excluded, flip, keys, reference_keys
from reply_data import WEIGHT
from student_score import model


def sample():
    boards = np.load(LOCAL / "base_boards.npy",mmap_mode="r")
    idx = np.random.default_rng(278498).choice(len(boards),150000,replace=False)
    b = boards[idx]
    # Group both player views together and discard duplicates before splitting.
    target,first = np.unique(np.minimum(keys(b),keys(flip(b))),return_index=True)
    idx = idx[first]
    hit = np.zeros(len(target),bool)

    def visit(k):
        loc = np.minimum(np.searchsorted(target,k),len(target)-1)
        hit[loc[target[loc]==k]] = True

    visit(reference_keys())
    visit(excluded(np.load(LOCAL / "val.npz")["b"]))
    visit(excluded(np.load(LOCAL / "fixed_pairs.npz")["b"]))
    for p in ["base","sib",*[f"{name}{i}" for name in ("unl","extra") for i in range(5,11)]]:
        for chunk in packed(p):
            visit(np.minimum(keys(chunk),keys(flip(chunk))))
    idx = np.random.default_rng(38492).permutation(idx[~hit])[:50000]
    ok = extract(flip(boards[idx]))["ids"]<29
    idx = idx[ok]
    assert len(idx)>10000
    y = np.load(LOCAL / "base_roll21.npy",mmap_mode="r")[idx].astype(float)
    x = encode(boards[idx],np.tile(np.array([1,0,0,0,6,0],np.int16),(len(idx),1)))
    return x,y-(y@WEIGHT)[:,None]


def test(z,y,n):
    # Identical ridge readout for the learned embedding, direct forecast and raw features.
    z = z.astype(float)
    z = (z-z[:n].mean(0))/z[:n].std(0).clip(min=1e-5)
    z = np.column_stack([z,np.ones(len(z))])
    w = np.linalg.solve(z[:n].T@z[:n]+10*np.eye(z.shape[1]),z[:n].T@y[:n])
    pred = z[n:]@w
    energy = ((y[n:]-y[:n].mean(0))**2@WEIGHT).mean()
    err = (((pred-y[n:])**2)@WEIGHT).mean()
    return dict(r2=1-err/energy,rmse=np.sqrt(err))


@torch.no_grad()
def run():
    x,y = sample()
    n = len(y)//2
    out = dict(train=n,test=len(y)-n,raw=test(x[:,:283],y,n))
    for tag in ("jepa","direct","jepa_repeat","direct_repeat","decorrelated","decorrelated_repeat"):
        model_name = "swing_forecast_"+tag
        net = model(model_name)
        z = torch.cat([net.predict(a) for a in torch.from_numpy(x).split(4096)]).numpy()
        out[model_name] = test(z,y,n)
    print(out)
    (LOCAL / "forecast_probe.json").write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
