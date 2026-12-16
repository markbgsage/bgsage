"""Select scalar trust on development turns only. No reference answers enter scoring."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from contrast import load
from panel_score import tensors, result
from prepare import LOCAL
from student import Student


def model(arm):
    if arm.startswith("swing_forecast_"):
        from swings import Forecast
        net = Forecast()
    else:
        net = Student()
    stem = arm if arm.startswith("swing_") else f"student_{arm}"
    ck = torch.load(LOCAL / f"{stem}_2.pt", map_location="cpu", weights_only=True)
    net.load_state_dict(ck["weights"])
    return net.eval()


def quantize(x):
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-8)/127.
    return (x/scale).round()*scale


def packed(net, x):
    # FP16 first layer can be folded to sparse point tables. Simulate per-row
    # dynamic INT8 and per-output weights for the remaining hidden layers.
    def linear(layer, z):
        return F.linear(quantize(z), quantize(layer.weight), layer.bias)
    a,b = F.linear(F.pad(x[..., :283], (0,5)), net.stem.weight.half().float(), net.stem.bias).chunk(2,-1)
    h = a*b.relu()
    z = linear(net.proj, h)
    a,b = linear(net.up, z).chunk(2,-1)
    z = z+linear(net.down, a*b.relu())
    body = F.pad(z[..., :27],(0,165)) if hasattr(net,"predict") else torch.cat((z,h),-1)
    inp = torch.cat((body,F.pad(x[..., -23:], (0,9))),-1)
    a,b = linear(net.gate, inp).chunk(2,-1)
    return net.out(a*b.relu()).squeeze(-1)


def adjusted(s, pred, mask, weight):
    avg = ((pred-s)*mask).sum(1, True)/mask.sum(1, True).clamp_min(1)
    change = (weight*(pred-s-avg)).clamp(-.035, .035)
    return s+change*mask


@torch.no_grad()
def test():
    vx, vs, y, _, vm = [a.cpu() for a in load(["val"])]
    results = {}
    for arm in ("latent","value"):
        net = model(arm)
        for source in ("float","int8"):
            def predict(x):
                return net(x)[0] if source=="float" else packed(net,x)
            vp = predict(vx.float())
            # Robust least-squares estimate on relative equity errors, no benchmark tuning.
            def dev(z):
                centered = z-(z*vm).sum(1,True)/vm.sum(1,True)
                return centered.clamp(-.04,.04)*vm
            diff = dev(vp-vs)
            weight = float(((diff*dev(y-vs)).sum()/diff.square().sum()).clamp(0,.4))
            tag = arm+"_"+source
            print(tag, weight)
            row = {"weight":weight}
            for name in ("unlimited","pasko","fresh"):
                with np.load(LOCAL / f"panel_{name}.npz") as panel:
                    x,s,m = tensors(panel)
                    pred = torch.zeros_like(s)
                    pred[m] = predict(x[m])
                    score = adjusted(s,pred,m,weight)
                    pick = score.masked_fill(~torch.from_numpy(panel["valid"]), -torch.inf).argmax(1)
                    r = result(panel, pick.numpy())
                    r["additional_boards"] = int(m.sum())
                    row[name] = r
                    print(name, r["pr"], r["changed"], r["ci_s13"])
            results[tag] = row
    (LOCAL / "student_scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    test()
