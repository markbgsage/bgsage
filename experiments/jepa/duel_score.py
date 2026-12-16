"""Offline test of a two-finalist correction to cached native S13 decisions."""
import json
import numpy as np
import torch
from duel import Duel, features
from final_score import interval
from freeze_data import extract, recover
from prepare import LOCAL
from score import pick, report


@torch.no_grad()
def run():
    net = Duel()
    net.load_state_dict(torch.load(LOCAL / "duel.pt", weights_only=True, map_location="cpu"))
    net.eval()
    d = np.load(LOCAL / "unlimited.npz")
    scores = np.load(LOCAL / "unlimited_base.npz")["s13"]
    top = pick(scores, d["lens"])
    other = scores.copy()
    other[top] = -np.inf
    second = pick(other, d["lens"])
    assert d["lens"].min() >= 2
    np.testing.assert_allclose(d["regret"][top], d["s13"])
    gap = scores[top]-scores[second]
    pairs = np.column_stack([top, second])[gap < .04]
    x = np.load(LOCAL / "unlimited.npy", mmap_mode="r")[pairs]
    # The normal native evaluator already computes the specialist ID. Recover
    # it here only because the cached baseline file doesn't contain that field.
    ids = extract(recover(x.reshape(-1, 320)))["ids"].reshape(-1, 2)
    inputs = features(torch.from_numpy(x).float(), torch.from_numpy(scores[pairs]).float())
    delta = net(inputs).numpy()
    switch = np.zeros(len(top), bool)
    switch[gap < .04] = (ids.max(1) < 29) & (gap[gap < .04]+delta < 0)
    changed = d["regret"][np.where(switch, second, top)]
    row = report("unlimited", "duel", d, changed)
    cube_counts = np.load(LOCAL / "unlimited_cube.npz")["refs"][:, 3:].sum(1)
    counts = np.r_[np.ones(len(top)), cube_counts]
    diffs = np.r_[changed-d["s13"], np.zeros(len(cube_counts))]
    row.update(switches=int(switch.sum()), improved=int((diffs < 0).sum()),
               worsened=int((diffs > 0).sum()), paired_interval=interval(diffs[:, None], counts)[0])
    print(row["switches"], row["improved"], row["worsened"], row["paired_interval"])
    (LOCAL / "duel_score.json").write_text(json.dumps(row, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    run()
