"""Run `python verify_jump.py` from any directory (NumPy is the only dependency)."""
import numpy as np
from jump_model import fit_predict, linear_jump, native_response, predict


def main():
    # Current-cube units. Reference values from Mark Higgins's 2012
    # cubefulEquityApproxLinear with Jacoby off, for each of three segments.
    p = np.array([.12, .48, .92])[:, None]
    owner = np.arange(3)
    expected = [
        [-1.020003441393, -0.879706730769, -1.053571896322],
        [ 0.098573399730,  0.261173076923, -0.093129040613],
        [ 1.358734396906,  1.375643521061,  1.288749378367],
    ]
    np.testing.assert_allclose(linear_jump(p, 1.54, 1.26, .113, owner), expected,
                               atol=6e-13, rtol=0)
    # Gammonless live-cube knots (TP=1/5, CP=4/5) yield three distinct
    # values at 30% GWC. Zero volatility reproduces full live equity.
    np.testing.assert_allclose(linear_jump(.30, 1., 1., 0., owner), [-2/3, -.25, -.75])

    # Across all conditional award extremes and the full fitted volatility
    # range, the lines meet in a finite, strictly ordered take/cash window.
    w, l, alpha = np.meshgrid(np.linspace(1, 3, 31), np.linspace(1, 3, 31),
                              np.arange(31)/100, indexing="ij")
    s = w+l+.5
    take = (l-.5)/(s-alpha*s**2/(4*(w-.5)*(l+1)))
    cash = 1-(w-.5)/(s-alpha*s**2/(4*(l-.5)*(w+1)))
    assert np.all((0 < take) & (take < cash) & (cash < 1))
    for o in range(3):
        opp = (0, 2, 1)[o]
        for jacoby in (True, False):
            for p in (.0, .21, .49, .78, 1.):
                e = linear_jump(p, w, l, alpha, o, jacoby)
                mirror = linear_jump(1-p, l, w, alpha, opp, jacoby)
                assert np.isfinite(e).all()
                np.testing.assert_allclose(e, -mirror, atol=5e-14, rtol=0)
                if p == 0 or p == 1:
                    end = (2*p-1) if jacoby and o == 0 else (w if p == 1 else -l)
                    np.testing.assert_allclose(e, end, atol=1e-13, rtol=0)
            for seam in (take, cash):
                left = linear_jump(seam-1e-9, w, l, alpha, o, jacoby)
                right = linear_jump(seam+1e-9, w, l, alpha, o, jacoby)
                assert np.max(abs(left-right)) < 1e-7

    # End-to-end training consumes no benchmark labels and can recover the
    # true grid volatility using every ownership state.
    n = 600
    rng = np.random.default_rng(12035692)
    p, w, l = rng.uniform(size=n), rng.uniform(1., 2., n), rng.uniform(1., 2., n)
    o = rng.integers(0, 3, n)
    probs = np.column_stack((p, p*(w-1), p*0, (1-p)*(l-1), p*0))
    dead = p*w-(1-p)*l
    full = linear_jump(p, w, l, 0., o)
    features = dict(probs=probs, dead=dead, live=full, baseline=.32*dead+.68*full,
                    cube_x=np.full(n,.68), lower=np.full(n,-3.), upper=np.full(n,3.),
                    race=np.zeros(n,bool), plan=np.ones(n,int), opp_plan=np.ones(n,int),
                    pips=np.full((n,2),120.))
    rows = [dict(owner=("centered","player","opponent")[k], jacoby=False, beaver=False,
                 away1=0, away2=0, perspective="pre_roll") for k in o]
    target = linear_jump(p, w, l, .13, o)
    train = np.arange(n) < 400
    valid = (np.arange(n) >= 400) & (np.arange(n) < 500)
    target[~(train | valid)] = np.nan
    est, _, state = fit_predict(rows, features, target, train, valid, np.ones(n))
    assert state["global_alpha"] == .13
    np.testing.assert_allclose(est[:500], target[:500], atol=5e-14, rtol=0)
    np.testing.assert_array_equal(est, predict(rows, features, state))
    # Native response control: a 10% gammonless underdog facing the
    # opponent's immediate double passes (-1), and the identical pre-roll
    # ND continuation retains its native estimate. Match rows also retain it.
    p = np.full(3, .10)
    dead = 2*p - 1
    live = linear_jump(p, 1., 1., 0., 0)
    baseline = dead + .68 * (live - dead)
    probe = dict(probs=np.column_stack((p,p*0,p*0,p*0,p*0)), dead=dead, live=live,
                 baseline=baseline, cube_x=np.full(3,.68), lower=-np.ones(3),
                 upper=np.ones(3))
    rhs = [dict(owner="centered",jacoby=False,beaver=False,away1=0,away2=0,
                perspective="post_move") for _ in range(3)]
    rhs[1]["perspective"] = "pre_roll"
    rhs[2].update(away1=5, away2=5)
    np.testing.assert_allclose(native_response(rhs, probe), [-1.,baseline[1],baseline[2]])
    print("Verified published-model reference, live and terminal endpoints, ownership "
          "symmetry, seam continuity, volatility recovery, and state round-trip.")


if __name__ == "__main__":
    main()
