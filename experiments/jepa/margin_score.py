import json
import numpy as np
import torch
from cube import losses
from freeze_data import extract, recover
from margin import Margin
from panel_score import result
from prepare import LOCAL
from trial_score import panels


@torch.no_grad()
def run():
    results = {}
    for name,d in panels():
        x,c = d["cx"],d["cube"]
        values = c[:,4:6]
        ref = np.column_stack((c[:,6:],d["double"],d["take"]))
        ordinary = extract(recover(x),cube=True)["ids"]<29
        keep = ordinary & (np.minimum(abs(values[:,0]-values[:,1].clip(max=1)),
                                      abs(values[:,1]-1))<=.12)
        results[name] = {}
        picks = np.zeros(len(d["y"]), int)
        np.testing.assert_allclose(losses(values,ref),c[:,3],atol=1e-6)
        for arm in ("global","plain","board"):
            net = Margin(arm=="board")
            net.load_state_dict(torch.load(LOCAL / f"margin_{arm}.pt",weights_only=True,map_location="cpu"))
            pred = values.copy()
            pred[keep] = net(torch.from_numpy(x[keep]).float(),torch.from_numpy(values[keep]).float()).numpy()
            err = losses(pred,ref)
            row = result(d,picks,err)
            row.update(tested=int(keep.sum()),improved_cubes=int((err<c[:,3]).sum()),
                       worsened_cubes=int((err>c[:,3]).sum()))
            results[name][arm] = row
            print(name,arm,round(row["pr"],5),round(row["cube"],5),row["improved_cubes"],
                  row["worsened_cubes"],flush=True)
    (LOCAL / "margin_scores.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    run()
