"""New training turns from existing Bellman boards. No evaluation labels."""
import numpy as np
from base import DATA,OUT,ROOT
from prepare import keys,excluded,reference_keys
from fresh import games
from reply_data import pack
import bgbot_cpp as cpp


def blocked():
    extra = np.array([b for r in games() for b in [r["board"],*[m["board"] for m in r.get("moves",[])]]],np.int8)
    return np.unique(np.concatenate([reference_keys(),excluded(extra),excluded(np.load(DATA/"val.npz")["b"])]))


def generate(size=120000):
    rng = np.random.default_rng(191210)
    samples = []
    for i in range(5,11):
        with np.load(DATA/f"cube{i}.npz") as f:
            c = f["ctx"]
            eligible = np.flatnonzero((c[:,2:4]==0).all(1)&((c[:,4]&2)!=0))
            samples.append(f["boards"][rng.choice(eligible,size//6,replace=False)])
    b = np.concatenate(samples)
    # Draw one dice pair per unique board. Give both owners examples regardless
    # of the cube decisions in the source corpus.
    forbid = blocked()
    k = keys(b)
    idx = np.unique(k,return_index=True)[1]
    idx = idx[~np.isin(k[idx],forbid)]
    b = b[rng.permutation(idx)]
    dice = rng.integers(1,7,(len(b),2),dtype=np.int8)
    ctx = np.tile(np.array([1,0,0,0,6,0],np.int16),(len(b),1))
    ctx[:,1] = rng.choice(3,len(b),p=[.65,.175,.175])
    ctx[:,0] = 1+(ctx[:,1]!=0).astype(int)
    engine = cpp.DirectCubefulEngine(str(ROOT/"models/sl_s13_cubeful.dcfn"))
    holds = []
    for i in range(0,len(b),2048):
        sl = slice(i,i+2048)
        keep,off,boards,scores = engine.select_dagger_turns(b[sl],dice[sl],ctx[sl],
                                                            top_k=512,foil_k=0,seed=0,n_threads=1)
        n = np.diff(off)
        ok = (n<512)&~np.logical_or.reduceat(np.isin(keys(boards),forbid),off[:-1])
        ok &= (n>=2)
        t = i+keep[ok]
        m = np.repeat(ok,n)
        holds.append([b[t],dice[t],ctx[t],n[ok],boards[m],scores[m]])
        if i%20480==0:
            print("generated",i,len(b),flush=True)
    b,dice,ctx,n,post,score = [np.concatenate(z) for z in zip(*holds)]
    off = np.cumsum(n)-n
    assert np.all(n>=2) and n.sum()==len(post)
    for j in range(0,len(n),199):
        assert set(map(tuple,cpp.possible_moves(b[j].tolist(),*map(int,dice[j]))))==set(map(tuple,post[off[j]:off[j]+n[j]]))
    print("complete turns",len(n),"moves",len(post),flush=True)
    np.savez(OUT/"parents.npz",b=b,dice=dice,ctx=ctx,n=n,post=post,score=score)
    ids = np.lib.format.open_memmap(OUT/"parents_ids.npy","w+",np.int8,(len(post),24))
    aux = np.lib.format.open_memmap(OUT/"parents_aux.npy","w+",np.float16,(len(post),128))
    c = np.repeat(ctx,n,axis=0)
    for i in range(0,len(post),65536):
        sl = slice(i,i+65536)
        ids[sl],aux[sl] = pack(post[sl],c[sl])
    print("encoded",flush=True)


if __name__=="__main__":
    generate()
