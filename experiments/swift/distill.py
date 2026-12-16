"""Cache whole-turn teacher labels in original move order for both DAgger partitions."""
import numpy as np
import torch
from paths import DATA,OUT
from teacher import restore
from reply_model import point_lookup,unpack
from doubling import load_cube


@torch.no_grad()
def run():
    models = [restore(tag).eval() for tag in ("large_1_replay","wide_1")]
    lut = point_lookup("cuda")
    col = torch.arange(6,device="cuda")[None]
    for prefix in ("unl","extra"):
        for i in range(10,4,-1):
            name = f"{prefix}{i}"
            n = torch.from_numpy(np.load(DATA/f"{name}.npz")["lens"]).cuda()
            offset = n.cumsum(0)-n
            tok,aux = [torch.from_numpy(np.load(DATA/f"{name}_{k}.npy",mmap_mode="c")).cuda() for k in ("ids","aux")]
            out = torch.empty(len(tok),device="cuda")
            for sl in torch.arange(len(n),device="cuda").split(3072):
                mask = col<n[sl,None]
                idx = offset[sl,None]+col*mask
                x = unpack(tok[idx],aux[idx].float(),lut)
                scores = []
                for model in models:
                    with torch.autocast("cuda",torch.float16):
                        z,_ = model.embed(x)
                    v = model.value(z.float()).squeeze(-1)
                    scores.append(model.read(z.float(),v,mask))
                out[idx[mask]] = .5*(scores[0]+scores[1])[mask]
            assert torch.isfinite(out).all()
            np.save(OUT/f"{name}.npy",out.cpu().numpy())
            print(name,len(out),flush=True)
            del tok,aux
    cube = load_cube("large_1")
    x = np.load(DATA/"unl_cube.npy",mmap_mode="c")
    y = torch.cat([cube(t.cuda().float()).cpu() for t in torch.from_numpy(x).split(8192)]).numpy()
    np.save(OUT/"cube.npy",y)
    print("cube",y.shape,flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    run()
