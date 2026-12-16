"""Replay native INT8 candidate scores and check the post-board encoding."""
import argparse
import hashlib
import json
import numpy as np
import torch

from compact import Compact, export, rerank
from freeze_data import recover
from prepare import LOCAL, flip
from student_score import model, packed
from panel_score import result
from trial_score import panels
from final_score import interval


@torch.no_grad()
def run(swing=False,forecast=False):
    results = {}
    prefix = "swing_forecast_" if forecast else "swing_"
    swing = swing or forecast
    arms = [prefix+k for k in ("jepa","direct","jepa_repeat","direct_repeat")] if swing else ("value","qat","joint")
    if forecast:
        arms.extend([prefix+"decorrelated",prefix+"decorrelated_repeat"])
    errors = {}
    for arm in arms:
        path = export(arm)
        native = Compact(path)
        net = model(arm)
        output = {"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
        results[arm] = output
        for name,panel in panels():
            x,s = panel["x"], panel["scores"]
            # Recover the mover's post-board and cube owner. For live uncapped
            # money the absolute stake doesn't change the normalized inputs.
            a = x.reshape(-1,320)
            owner = np.array([0,2,1])[a[:,297:300].argmax(1)]
            assert (a[:,297:300].sum(1)==1).all()
            alt,ids = native.predict(flip(recover(a)),np.column_stack((1+(owner!=0),owner)))
            np.testing.assert_array_equal(ids.reshape(s.shape),panel["ids"])
            pred = packed(net,torch.from_numpy(a[ids<29]))
            diff = np.abs(pred.numpy()-alt[ids<29])
            # Small discrepancies are expected from rounding point table rows
            # and the precise summation order before dynamic quantization.
            discrepancy = np.quantile(diff,[.5,.95,.99,1]).tolist()
            if discrepancy[1]>.01:
                raise ValueError(discrepancy)
            score = rerank(s,alt.reshape(s.shape),panel["ids"],panel["valid"])
            pick = np.where(panel["valid"],score,-np.inf).argmax(1)
            errors[arm,name] = panel["y"][np.arange(len(pick)),pick]
            row = result(panel,pick)
            row["packed_gap"] = discrepancy
            output[name] = row
            print(arm,name,round(row["pr"],5),row["changed"],row["ci_s13"],flush=True)
    if swing:
        for name,panel in panels():
            c = panel["cube"]
            groups,idx = np.unique(np.r_[panel["seed"],c[:,0]],return_inverse=True)
            n = len(panel["seed"])
            totals = np.bincount(idx,weights=np.r_[np.ones(n),c[:,1]])
            for arm in arms:
                if arm.startswith(prefix+"direct"):
                    continue
                ref = prefix+"direct"+("_repeat" if arm.endswith("_repeat") else "")
                diff = errors[arm,name]-errors[ref,name]
                grouped = np.bincount(idx[:n],weights=diff,minlength=len(groups))
                results[arm][name].update(delta_direct=500*diff.sum()/totals.sum(),
                                          ci_direct=interval(grouped[:,None],totals)[0])
    file = prefix+"scores.json" if swing else "compact_scores.json"
    (LOCAL / file).write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--swing",action="store_true")
    parser.add_argument("--forecast",action="store_true")
    args = parser.parse_args()
    run(args.swing,args.forecast)
