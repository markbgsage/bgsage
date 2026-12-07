"""Linear Higgins jump model for unlimited play, arXiv:1203.5692, Appendix 1.

All equities use one current cube unit from the row player's perspective.
The optional match extension transfers the unlimited implied cube efficiency
to score-specific Janowski endpoints. It is fitted and validated separately
from the choice to keep the engine's current match estimate.
"""

import numpy as np


def linear_jump(p, win_value, loss_value, alpha, owner, jacoby=False):
    """Paper's piecewise-linear continuation with one effective jump volatility.

    alpha supplies both local and remote expected absolute jump size. For
    centered Jacoby play, extend the outer segments to the terminal values
    +/-1; a turned cube still uses full gammon values.
    """
    w, l = win_value, loss_value
    s = w + l + 0.5
    live_take = (l - 0.5) / s
    live_cash = (l + 1) / s

    # Each side's lower owned-cube line connects its loss endpoint to its
    # volatility-adjusted live cash point. Taking at the take point is worth
    # -1/2 current cube to the new owner, expressed in the doubled stake.
    owned_slope = s - 0.25 * alpha * s**2 / ((w - 0.5) * (l + 1))
    reverse_slope = s - 0.25 * alpha * s**2 / ((l - 0.5) * (w + 1))
    take = (l - 0.5) / owned_slope
    cash = 1 - (w - 0.5) / reverse_slope

    owned_at_cash = owned_slope * cash - l
    owned = np.where(p <= cash, owned_slope * p - l,
                     w + (owned_at_cash - w) * (1 - p) / (1 - cash))
    unavailable_at_take = w - reverse_slope * (1 - take)
    unavailable = np.where(p >= take, w - reverse_slope * (1 - p),
                           -l + (unavailable_at_take + l) * p / take)

    # The paper specifies middle-segment values at the *live* take and cash
    # points, then joins the middle segment to the terminal awards at the
    # *model* take and cash points. Thus all three segments meet continuously.
    center_low = -1 + alpha * s * (l + 1) / (6 * (l - 0.5))
    center_high = 1 - alpha * s * (w + 1) / (6 * (w - 0.5))
    center_slope = (center_high - center_low) / (live_cash - live_take)
    start = center_low - center_slope * live_take
    low_end = np.where(jacoby, -1.0, -l)
    high_end = np.where(jacoby, 1.0, w)
    center = np.where(
        p < take, low_end + (start + center_slope * take - low_end) * p / take,
        np.where(p > cash, high_end + (start + center_slope * cash - high_end)
                 * (1 - p) / (1 - cash), start + center_slope * p),
    )
    return np.where(owner == 1, owned, np.where(owner == 2, unavailable, center))


class _Inputs:
    def __init__(self, rows, features):
        p, gw, bw, gl, bl = np.asarray(features["probs"], dtype=float).T
        self.p = p
        self.w = 1 + np.divide(gw + bw, p, out=np.zeros_like(p), where=p > 1e-7)
        self.l = 1 + np.divide(gl + bl, 1-p, out=np.zeros_like(p), where=(1-p) > 1e-7)
        # The five NN heads may slightly violate nesting, especially near
        # terminal positions. The conditional award on a win/loss must lie
        # in [1, 3]; this also keeps the jump-model slopes well-conditioned.
        np.clip(self.w, 1., 3., out=self.w)
        np.clip(self.l, 1., 3., out=self.l)
        codes = {"centered": 0, "player": 1, "opponent": 2}
        self.owner = np.array([codes[r["owner"]] for r in rows])
        self.jacoby = np.array([r["jacoby"] for r in rows], dtype=bool)
        self.beaver = np.array([r["beaver"] for r in rows], dtype=bool)
        self.match = np.array([r["away1"] > 0 or r["away2"] > 0 for r in rows])
        post = np.array([r["perspective"] == "post_move" for r in rows])
        self.opp_can_double = post & (self.owner != 1)
        self.dead = np.asarray(features["dead"])
        self.live = np.asarray(features["live"])
        self.baseline = np.asarray(features["baseline"])
        self.native_x = np.asarray(features["cube_x"], dtype=float)
        self.lower = np.asarray(features.get("hard_lower", features["lower"]))
        self.upper = np.asarray(features.get("hard_upper", features["upper"]))
        self.money_dead = p * self.w - (1 - p) * self.l
        self.money_live = linear_jump(p, self.w, self.l, 0., self.owner)

    def values(self, alpha, cube_response, match_transfer):
        raw = linear_jump(self.p, self.w, self.l, alpha, self.owner, self.jacoby)
        if match_transfer:
            # Match rows have Jacoby disabled. Transfer only the implied
            # efficiency to the score-aware intervals computed using the MET.
            span = self.money_live - self.money_dead
            implied = np.divide(raw - self.money_dead, span, out=self.native_x.copy(),
                                where=np.abs(span) > 1e-5)
            match_cf = self.dead + np.clip(implied, 0, 1) * (self.live - self.dead)
        else:
            match_cf = self.baseline
        if cube_response:
            # After a checker move the opponent has first access to the cube.
            # Passing costs the mover one point. Taking makes the mover owner
            # of the doubled cube. An eligible mover may elect to beaver.
            take = 2 * linear_jump(self.p, self.w, self.l, alpha, 1)
            take = np.where(self.beaver & (take > 0), 2 * take, take)
            raw = np.where(self.opp_can_double, np.minimum(raw, np.maximum(-1, take)), raw)
        return np.clip(np.where(self.match, match_cf, raw), self.lower, self.upper)


def _contexts(features):
    race = np.asarray(features["race"], dtype=bool)
    plan = np.asarray(features["plan"]).astype(str)
    opp = np.asarray(features["opp_plan"]).astype(str)
    pips = np.asarray(features["pips"]).mean(axis=1)
    # Volatility proxy is symmetric under relabeling players.
    pairs = ["race" if r else "+".join(sorted((a, b))) for r, a, b in zip(race, plan, opp)]
    zone = np.digitize(pips, [30, 55, 85, 125, 165])
    return {
        "constant": np.full(len(race), "all"),
        "plan": np.asarray(pairs),
        "plan_pips": np.asarray([f"{pair}/{z}" for pair, z in zip(pairs, zone)]),
    }


def predict(rows, features, state):
    inputs = _Inputs(rows, features)
    labels = _contexts(features)[state["context"]]
    alpha = np.array([state["by_context"].get(label, state["global_alpha"]) for label in labels])
    return inputs.values(alpha, state["cube_response"], state["match_transfer"])


def fit_predict(rows, features, target_cf, train_mask, valid_mask, weights):
    """Fit to training rows, selecting the estimator on weighted validation RMSE."""
    inputs = _Inputs(rows, features)
    y = np.asarray(target_cf)
    train = np.asarray(train_mask, dtype=bool)
    valid = np.asarray(valid_mask, dtype=bool)
    weights = np.asarray(weights, dtype=float)
    train_w = weights[train] / np.mean(weights[train])
    contexts = {}
    for name, labels in _contexts(features).items():
        keys, inverse = np.unique(labels, return_inverse=True)
        contexts[name] = (keys, inverse)
    grid = np.arange(31) / 100
    has_match = bool(np.any(inputs.match[train]) and np.any(inputs.match[valid]))
    has_post = bool(np.any(inputs.opp_can_double[train] & ~inputs.match[train]))
    best = None
    best_constant = None
    best_conditioned = None
    scores = []
    for cube_response in ([False, True] if has_post else [False]):
        for match_transfer in ([False, True] if has_match else [False]):
            losses = {name: np.empty((len(grid), len(keys))) for name, (keys, _) in contexts.items()}
            for i, alpha in enumerate(grid):
                pred = inputs.values(alpha, cube_response, match_transfer)
                loss = train_w * (pred[train] - y[train])**2
                for name, (keys, ix) in contexts.items():
                    losses[name][i] = np.bincount(ix[train], weights=loss, minlength=len(keys))
            global_loss = losses["constant"][:, 0] / train_w.sum()
            global_index = int(np.argmin(global_loss))
            for context, (keys, ix) in contexts.items():
                # Shrink toward the aggregate training loss curve, inheriting
                # the global volatility exactly when a stratum has no training rows.
                for shrink in ([0] if context == "constant" else [30, 150]):
                    indices = np.argmin(losses[context] + shrink * global_loss[:, None], axis=0)
                    alphas = grid[indices]
                    pred = inputs.values(alphas[ix], cube_response, match_transfer)
                    mse = float(np.average((pred[valid] - y[valid])**2, weights=weights[valid]))
                    seen = np.bincount(ix[train], minlength=len(keys)) > 0
                    state = dict(context=context, global_alpha=float(grid[global_index]),
                                 by_context={str(k): float(a) for k, a in zip(keys[seen], alphas[seen])},
                                 cube_response=cube_response, match_transfer=match_transfer,
                                 shrinkage_effective_rows=shrink)
                    scores.append(dict(context=context, cube_response=cube_response,
                                       match_transfer=match_transfer, shrinkage=shrink,
                                       global_alpha=state["global_alpha"], validation_rmse=mse**0.5))
                    if best is None or mse < best[0]:
                        best = (mse, state)
                    if context == "constant" and (best_constant is None or mse < best_constant[0]):
                        best_constant = (mse, state)
                    if context != "constant" and (best_conditioned is None or mse < best_conditioned[0]):
                        best_conditioned = (mse, state)
    meta = {"grid": [float(grid.min()), float(grid.max()), .01],
            "selection": "weighted validation RMSE", "variants": scores,
            "constant_ablation_state": best_constant[1], "conditioned_ablation_state": best_conditioned[1]}
    return predict(rows, features, best[1]), meta, best[1]


def native_response(rows, features):
    """Native Janowski with the same unlimited immediate cube response and hard bounds."""
    inputs = _Inputs(rows, features)
    live_if_taken = linear_jump(inputs.p, inputs.w, inputs.l, 0., 1)
    taken = 2 * (inputs.money_dead + inputs.native_x * (live_if_taken - inputs.money_dead))
    response = np.maximum(-1., np.where(inputs.beaver & (taken > 0), 2*taken, taken))
    cf = np.where(inputs.opp_can_double & ~inputs.match,
                  np.minimum(inputs.baseline, response), inputs.baseline)
    return np.clip(cf, inputs.lower, inputs.upper)
