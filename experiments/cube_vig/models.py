"""Training-only estimators for an additive 1P cube-vig correction."""
from __future__ import annotations

import copy

import numpy as np
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler


def bound(pred, f):
    return np.clip(pred, f["hard_lower"], f["hard_upper"])


class LearnedLife:
    """Fit a bounded life index in equity units rather than regressing noisy implied indices."""

    def __init__(self, leaves, stages):
        self.model = HistGradientBoostingRegressor(max_leaf_nodes=leaves, max_iter=stages,
            learning_rate=.065, min_samples_leaf=30, l2_regularization=.05,
            early_stopping=False, random_state=1304)

    def fit(self, rows, f, target, train, w):
        span = f["live"] - f["dead"]
        # Exact squared equity error plus a small prior on x; well-defined at span zero.
        curvature = span ** 2 + .003 ** 2
        response = (span * (target - f["dead"]) + .003 ** 2 * f["cube_x"]) / curvature
        weights = (w * curvature)[train]
        self.model.fit(f["small"][train], response[train], sample_weight=weights / weights.mean())
        return self

    def predict(self, rows, f):
        x = np.clip(self.model.predict(f["small"]), 0., 1.)
        return bound(f["dead"] + x * (f["live"] - f["dead"]), f)


def coordinates(f):
    p = f["probs"]
    pips = f["pips"]
    return np.column_stack([p * [4, 2, 3, 2, 3], pips / 125,
                            (pips[:, 0] - pips[:, 1]) / 60, f["race"] * .8,
                            .65 * f["dead"], .65 * f["live"],
                            f["baseline"] - f["cubeless"]])


def donor_groups(rows):
    groups = {}
    for i, row in enumerate(rows):
        key = (row["owner"], bool(row["away1"]), row["perspective"],
               bool(row["jacoby"] and row["owner"] == "centered"), row["is_crawford"])
        groups.setdefault(key, []).append(i)
    return {key: np.array(ids) for key, ids in groups.items()}


class AnalogueVig:
    """Shrink the local, distance-weighted error of Janowski toward zero."""

    def __init__(self, k, shrinkage):
        self.k = k
        self.shrinkage = shrinkage
        self.donors = {}

    def fit(self, rows, f, target, train, w):
        state = coordinates(f)
        for key, ids in donor_groups(rows).items():
            ids = ids[train[ids]]
            if ids.size:
                self.donors[key] = (cKDTree(state[ids]), (target - f["baseline"])[ids],
                                    w[ids] / w[ids].mean())
        return self

    def predict(self, rows, f):
        state = coordinates(f)
        pred = f["baseline"].copy()
        for key, ids in donor_groups(rows).items():
            if key not in self.donors:
                continue
            tree, residual, weights = self.donors[key]
            k = min(self.k, len(weights))
            d, ix = tree.query(state[ids], k=list(range(1, k + 1)), workers=2)
            bandwidth = np.maximum(d[:, -1:], .03)
            local = weights[ix] * np.exp(-2 * (d / bandwidth) ** 2)
            reliability = np.exp(-self.shrinkage * bandwidth[:, 0] ** 2)
            pred[ids] += reliability * (local * residual[ix]).sum(axis=1) / (
                local.sum(axis=1) + self.shrinkage)
        return bound(pred, f)


class BoardNet:
    """Two dense hidden layers, a scalar vig output and a Janowski skip connection."""

    def __init__(self, width):
        self.width = width
        self.scaler = StandardScaler()

    def matrix(self, f, train=None):
        if train is not None:
            self.scaler.fit(f["small"][train])
        small = np.clip(self.scaler.transform(f["small"]), -8, 8)
        return np.column_stack([small, f["board_inputs"]]).astype("float32")

    def network(self):
        from torch import nn
        return nn.Sequential(nn.Linear(self.dim, self.width), nn.SiLU(),
                             nn.Linear(self.width, self.width // 2), nn.SiLU(),
                             nn.Linear(self.width // 2, 1))

    def fit(self, rows, f, y, train, w, valid):
        import torch
        torch.set_num_threads(3)
        torch.manual_seed(44107)
        rng = np.random.default_rng(44107)
        x = torch.from_numpy(self.matrix(f, train))
        self.dim = x.shape[1]
        net = self.network()
        torch.nn.init.zeros_(net[-1].weight)
        torch.nn.init.zeros_(net[-1].bias)
        optim = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.004)
        residual = torch.tensor(y - f["baseline"], dtype=torch.float32)
        weights = torch.tensor(w / w[train].mean(), dtype=torch.float32)
        train_ids = np.flatnonzero(train)
        x_val = x[np.flatnonzero(valid)]
        best = float("inf")
        for epoch in range(1, 101):
            ids = rng.permutation(train_ids)
            for pos in range(0, len(ids), 384):
                ix = ids[pos:pos + 384]
                pred = net(x[ix]).flatten()
                loss = ((pred - residual[ix]).square() * weights[ix]).mean()
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
                optim.step()
            with torch.no_grad():
                pred = f["baseline"][valid] + net(x_val).flatten().numpy()
            pred = np.clip(pred, f["hard_lower"][valid], f["hard_upper"][valid])
            score = np.average((pred - y[valid]) ** 2, weights=w[valid])
            if score < best - 1e-9:
                best = score
                self.epoch = epoch
                self.state = copy.deepcopy(net.state_dict())
            if epoch - self.epoch >= 12:
                break
        return self

    def predict(self, rows, f):
        import torch
        net = self.network()
        net.load_state_dict(self.state)
        with torch.no_grad():
            x = torch.from_numpy(self.matrix(f))
            residual = np.concatenate([net(chunk).flatten().numpy() for chunk in x.split(4096)])
        return bound(f["baseline"] + residual, f)


def select_models(rows, f, y, train, valid, w):
    selected, choices = {}, {}
    specs = {"learned_life": [(l, n) for l in (7, 23) for n in (90, 190)],
             "analogue": [(k, s) for k in (16, 48, 128) for s in (1, 4)],
             "board_net": [(n,) for n in (48, 96)]}
    validation_rows = [rows[i] for i in np.flatnonzero(valid)]
    vf = {k: v[valid] for k, v in f.items() if np.asarray(v).ndim and len(v) == len(rows)}
    for name, grid in specs.items():
        best = float("inf")
        candidates = []
        for params in grid:
            if name == "board_net":
                model = BoardNet(*params).fit(rows, f, y, train, w, valid)
            else:
                cls = LearnedLife if name == "learned_life" else AnalogueVig
                model = cls(*params).fit(rows, f, y, train, w)
            pred = model.predict(validation_rows, vf)
            mse = float(np.average((pred - y[valid]) ** 2, weights=w[valid]))
            detail = {"parameters": list(params), "validation_rmse": np.sqrt(mse)}
            if name == "board_net":
                detail["epoch"] = model.epoch
            candidates.append(detail)
            if mse < best:
                selected[name], choice, best = model, detail, mse
        choices[name] = {"selected": choice, "candidates": candidates}
        print(name, choice, flush=True)
    return selected, choices

