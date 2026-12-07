"""Fit a constant Janowski cube-life index to one routing class.

Run this file directly to check the optimizer against an independent interval
enumeration. All inputs and the returned SSE are in the caller's equity units.
"""

import numpy as np


def _active_coefficients(left, right, a, b, n_intervals):
    """Sum quadratic and linear coefficients over active intervals [left,right).

    Add each row to disjoint nodes of an interval tree, then propagate downward.
    This avoids subtracting departed large curvatures from a running total,
    which can hide much smaller rows that remain informative.
    """
    width = 1 << (n_intervals - 1).bit_length()
    tree = np.zeros((2 * width, 2))
    terms = np.column_stack((a, b))
    start, stop = left + width, right + width
    while np.any(start < stop):
        active = start < stop
        take_left = active & (start % 2 == 1)
        take_right = active & (stop % 2 == 1)
        np.add.at(tree, start[take_left], terms[take_left])
        np.add.at(tree, stop[take_right] - 1, terms[take_right])
        start = (start + 1) // 2
        stop = stop // 2
    level = 1
    while level < width:
        tree[2 * level:4 * level] += np.repeat(tree[level:2 * level], 2, axis=0)
        level *= 2
    return tree[width:width + n_intervals].T


def _prefix(values):
    """Compensated cumulative sum of SSE changes, starting at zero."""
    result = np.empty(len(values) + 1)
    result[0] = 0.
    total = correction = 0.
    for i, value in enumerate(values, start=1):
        updated = total + value
        if abs(total) >= abs(value):
            correction += (total - updated) + value
        else:
            correction += (value - updated) + total
        total = updated
        result[i] = total + correction
    return result


def fit_index(dead, live, target_cf, weights, lower, upper, default=.68):
    """Globally minimize sum w * (clip(dead + x * (live-dead), lo, hi)-y)^2.

    Inputs are aligned 1-D arrays for a single route. Nonnegative weights,
    zero-width clipping intervals and open-ended bounds are supported. Among
    tied minima choose the point closest to default (the smaller x breaks a
    remaining tie). All optima are reported up to floating-point precision.
    """
    dead, live, target, w, lo, hi = (np.asarray(v, dtype=float) for v in
                                     (dead, live, target_cf, weights, lower, upper))
    if dead.ndim != 1 or any(v.shape != dead.shape for v in (live, target, w, lo, hi)):
        raise ValueError("Expected aligned one-dimensional arrays")
    if not (0 <= default <= 1) or not all(np.isfinite(v).all() for v in (dead, live, target, w)):
        raise ValueError("Invalid default or nonfinite input")
    if np.any(w < 0) or not np.all(lo <= hi) or np.any(np.isposinf(lo) | np.isneginf(hi)):
        raise ValueError("Invalid weights or clipping bounds")
    d = live - dead
    start_value = np.clip(dead, lo, hi)
    end_value = np.clip(live, lo, hi)
    active = (w > 0) & (end_value != start_value)
    stats = {"rows": len(w), "weight": float(w.sum()), "informative_rows": int(active.sum()),
             "informative_weight": float(w[active].sum())}
    minima = [[0., 1.]]
    knots = np.array([0., 1.])
    curvature = np.zeros(1)
    if np.any(active):
        wa, da = w[active], d[active]
        base, y = dead[active], target[active]
        with np.errstate(over="ignore"):
            crossing_lo = (lo[active] - base) / da
            crossing_hi = (hi[active] - base) / da
        enter = np.clip(np.minimum(crossing_lo, crossing_hi), 0., 1.)
        leave = np.clip(np.maximum(crossing_lo, crossing_hi), 0., 1.)
        knots = np.unique(np.r_[0., enter, leave, 1.])
        left, right = knots[:-1], knots[1:]
        curvature, linear = _active_coefficients(
            np.searchsorted(knots, enter), np.searchsorted(knots, leave),
            wa * da**2, wa * da * (base - y), len(left))
        # On each interval dSSE/dx = 2*(curvature*x + linear). Include the
        # constrained vertex on EVERY interval; clipping need not be convex.
        vertex = np.divide(-linear, curvature, out=left.copy(), where=curvature > 0)
        vertex = np.clip(vertex, left, right)
        step = (right - left) * (curvature * (left + right) + 2 * linear)
        offset = (vertex - left) * (curvature * (left + vertex) + 2 * linear)
        relative_sse = _prefix(step)[:-1] + offset
        # Compare differences in SSE only. Large constant-error rows must
        # never make an unrelated informative row look flat by roundoff.
        scale = float(np.abs(step).sum() + np.abs(offset).max())
        tolerance = 32 * np.finfo(float).eps * scale
        best = np.flatnonzero(relative_sse <= relative_sse.min() + tolerance)
        minima = []
        for i in best:
            low, high = (left[i], right[i]) if curvature[i] == 0 else (vertex[i], vertex[i])
            if minima and low <= minima[-1][1]:
                minima[-1][1] = max(minima[-1][1], float(high))
            else:
                minima.append([float(low), float(high)])
        if len(minima) > 1:
            # Absolute accumulated loss can obscure a small difference between
            # nearly tied basins. Compare only rows moving between those x's.
            # A heavily weighted but already saturated row then cancels exactly.
            ref = minima[0][0]
            ref_x = np.clip(ref, enter, leave)
            ref_residual = np.clip(base + da*ref, lo[active], hi[active]) - y
            relative, tolerances = [], []
            for low, _ in minima:
                delta = da * (np.clip(low, enter, leave) - ref_x)
                terms = wa * delta * (2 * ref_residual + delta)
                relative.append(float(np.sum(terms)))
                roundoff_scale = wa * abs(delta) * (2 * abs(ref_residual) + abs(delta) + abs(y))
                tolerances.append(8 * np.finfo(float).eps * float(roundoff_scale.sum()))
            best_i = int(np.argmin(relative))
            minima = [part for i, part in enumerate(minima)
                      if relative[i] - relative[best_i] <= tolerances[i] + tolerances[best_i]]
    x = min((min(high, max(low, float(default))) for low, high in minima),
            key=lambda value: (abs(value - default), value))
    sse = float(w @ (np.clip(dead + d*x, lo, hi) - target)**2)
    # One-sided half-Hessians inform callers at clipping kinks. The excluded
    # side of the [0,1] domain returns None.
    i_left = int(np.searchsorted(knots, x, side="left") - 1)
    i_right = int(np.searchsorted(knots, x, side="right") - 1)
    left_info = float(curvature[i_left]) if i_left >= 0 else None
    right_info = float(curvature[i_right]) if i_right < len(curvature) else None
    stats.update(x=x, sse=sse, rmse=(sse / stats["weight"])**.5 if stats["weight"] else None,
                 intervals=len(curvature), minimizer_intervals=minima,
                 unique=(len(minima) == 1 and minima[0][0] == minima[0][1]),
                 objective_flat=not bool(np.any(active)), local_curvature_left=left_info,
                 local_curvature_right=right_info)
    return stats


def _verify():
    """Exhaustively refit each differentiable interval from its active rows."""
    rng = np.random.default_rng(3421)
    for n in (1, 3, 13, 42):
        for _ in range(100):
            dead, live, target = rng.normal(size=(3, n))
            weights = rng.lognormal(sigma=1.2, size=n)
            lo, hi = np.sort(rng.normal(size=(2, n)), axis=0)
            fit = fit_index(dead, live, target, weights, lo, hi)
            span = live - dead
            knots = np.unique(np.clip(np.r_[0., 1., (lo - dead) / span, (hi - dead) / span], 0., 1.))
            candidates = list(knots)
            for a, b in zip(knots[:-1], knots[1:]):
                middle = dead + (a + b)/2 * span
                movable = (lo < middle) & (middle < hi)
                if np.any(movable):
                    r = span[movable]
                    w = weights[movable]
                    v = np.sum(w*r*(target[movable]-dead[movable])) / np.sum(w*r*r)
                    candidates.append(np.clip(v, a, b))
            fitted = np.clip(dead + np.outer(candidates, span), lo, hi)
            sse = np.min(np.sum(weights*(fitted-target)**2, axis=1))
            np.testing.assert_allclose(fit["sse"], sse, atol=3e-13, rtol=3e-14)
    # Boundaries, a constrained optimum, two disconnected flat minima,
    # one-sided clipping, and saturation despite a nonzero raw span.
    assert fit_index([0], [1], [-1], [1], [-np.inf], [np.inf])["x"] == 0.
    assert fit_index([0], [1], [2], [1], [-np.inf], [np.inf])["x"] == 1.
    flat = fit_index([0], [1], [2], [3], [0], [.3])
    assert flat["minimizer_intervals"] == [[.3, 1.]] and flat["x"] == .68
    dual = fit_index([-1, -3], [4, 2], [0, 1], [1, 1], [0, 0], [1, 1])
    np.testing.assert_allclose(dual["minimizer_intervals"], [[0,.2], [.8,1.]])
    np.testing.assert_allclose(dual["x"], .8)
    fixed = fit_index([2, 0], [12, 4], [0, 10], [1, 0], [0, 0], [1, 10])
    assert fixed["x"] == .68 and fixed["objective_flat"] and fixed["informative_rows"] == 0
    assert fit_index([], [], [], [], [], [])["rmse"] is None
    # Flat high-weight component followed by an informative low-weight
    # component. A global absolute tolerance must not erase the latter.
    tiny = fit_index([0., -1.], [2., 1.], [1., .9], [1e19, 1.], [0., 0.], [1.,1.])
    np.testing.assert_allclose(tiny["x"], .95, atol=1e-14, rtol=0.)
    print("Passed 400 independent exhaustive comparisons and clipping/tie edge cases.")


if __name__ == "__main__":
    _verify()
