"""Linear game-plan probes trained on disjoint turns after freezing each scorer."""
import argparse
import json

import numpy as np
import torch
from prepare import LOCAL
from model import Scorer
import bgbot_cpp as cpp


def sample(name, size):
    with np.load(LOCAL / f"{name}.npz") as d:
        lens = d["lens"]
        ids = np.random.default_rng(155).choice(len(lens), size, replace=False)
        idx = (np.cumsum(lens) - lens)[ids]
        boards = d["b"][idx].astype(np.int32)
    x = np.load(LOCAL / f"{name}.npy", mmap_mode="r")[idx].astype(np.float32)
    return x, np.stack(cpp.classify_game_plan_pairs_batch(boards), axis=1)


def linear_probe(x, y, v, labels):
    # Class-balanced ridge, standardized using only probe training examples.
    avg, sd = x.mean(0), x.std(0).clip(min=1e-5)
    z = np.column_stack([(x-avg)/sd, np.ones(len(x))])
    u = np.column_stack([(v-avg)/sd, np.ones(len(v))])
    w = len(y) / (5*np.bincount(y)[y])
    lhs = z.T * w
    coef = np.linalg.solve(lhs @ z + np.eye(z.shape[1])*10, lhs @ np.eye(5)[y])
    pred = (u @ coef).argmax(1)
    recall = [float((pred[labels == k] == k).mean()) for k in range(5)]
    return dict(balanced_accuracy=float(np.mean(recall)), recall=recall)


@torch.no_grad()
def run(tag):
    x, y = sample("train", 60000)
    v, labels = sample("val", 20000)
    results = {}
    for arm in ("input", "control", "jepa"):
        if arm == "input":
            z, u = x, v
        else:
            net = Scorer()
            net.load_state_dict(torch.load(LOCAL / f"{tag}_{arm}.pt", map_location="cpu",
                                           weights_only=True)["weights"])
            net.cuda().eval()
            z, u = (net(torch.from_numpy(rows).cuda())[1].cpu().numpy() for rows in (x, v))
        results[arm] = {key: linear_probe(z, y[:, i], u, labels[:, i])
                        for i, key in enumerate(("mover", "opponent"))}
    print(json.dumps(results, indent=2))
    (LOCAL / f"{tag}_probe.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="run")
    torch.set_num_threads(1)
    run(parser.parse_args().tag)
