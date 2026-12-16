"""Audit fresh games against the actual checker, response and cube training arrays."""
import json
import numpy as np
from prepare import LOCAL, keys, flip, dataset
from fresh import games
from freeze_data import recover


def packed(prefix):
    tok, aux = [np.load(LOCAL / f"{prefix}_{k}.npy", mmap_mode="r") for k in ("ids","aux")]
    for j in range(0, len(tok), 131072):
        sl = slice(j,j+131072)
        b = np.empty((len(tok[sl]),26),np.int8)
        b[:,1:25] = tok[sl]-15
        b[:,0] = 2*aux[sl,2]
        b[:,25] = 2*aux[sl,0]
        yield b


def audit():
    rows = games()
    b = np.array([board for r in rows for board in [r["board"],*[m["board"] for m in r.get("moves",[])]]],
                 np.int8)
    n = np.array([1+len(r.get("moves",[])) for r in rows])
    target, inv = np.unique(np.r_[keys(b),keys(flip(b))],return_inverse=True)
    hit = np.zeros(len(target),bool)
    def visit(boards):
        k = keys(boards)
        idx = np.minimum(np.searchsorted(target,k),len(target)-1)
        hit[idx[target[idx]==k]] = True
    for prefix in ["base","sib",*[f"{p}{i}" for p in ("unl","extra") for i in range(5,11)]]:
        for chunk in packed(prefix):
            visit(chunk)
        print(prefix,hit.sum(),flush=True)
    src = np.load(LOCAL / "unl_cube.npy", mmap_mode="r")
    for i in range(0,len(src),65536):
        visit(recover(src[i:i+65536]))
    visit(np.load(LOCAL / "fixed_pairs.npz")["b"])
    visit(np.load(LOCAL / "val.npz")["b"])
    train_hits = hit[inv].reshape(2,-1).any(0)
    visit(np.array([board for r in dataset("unlimited")["decisions"]
                   for board in [r["board"],*[m["board"] for m in r.get("moves",[])]]],np.int8))
    def keep(m):
        return ~np.logical_or.reduceat(m, n.cumsum()-n)
    unseen = keep(hit[inv].reshape(2,-1).any(0))
    is_play = np.array([d["kind"]=="checker" for d in rows])
    np.savez(LOCAL / "fresh_novel.npz", play=unseen[is_play], cube=unseen[~is_play])
    report = dict(positions=len(n), candidates=int(n.sum()-len(n)), unique_boards=len(target)//2,
                  excluded_training=int((~keep(train_hits)).sum()), retained=int(unseen.sum()),
                  plays=int(unseen[is_play].sum()), cubes=int(unseen[~is_play].sum()))
    (LOCAL / "fresh_audit.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == "__main__":
    audit()
