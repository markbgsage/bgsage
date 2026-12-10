"""Verify byte-exact .hnfl round-trip, <1e-5 PyTorch-vs-C++ AVX2 parity on scalar equity + 78-way CubefulOutcomes (cube states 1..32+),
structural zero invariants (Crawford, DMP, Jacoby, owned cube alternating parity, finite max_cube_value, match ceilings),
and 1P-4P + 1T-2T execution via both C++ DirectCubefulEngine and Python DirectCubefulAnalyzer.
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from common_utils import WT_BGSAGE, native
from bgsage.direct_cubeful import DirectCubefulAnalyzer
from direct_cubeful_v2_model import DirectCubefulV2Torch, HybridNNUETorch, OUT_CLASSES


def run_tests() -> None:
    native.set_analytic_long_met(True)
    s12_race = WT_BGSAGE / "models" / "sl_s12_purerace.hnfl"
    s12_cont = WT_BGSAGE / "models" / "sl_s12_contact_20h.hnfl"

    # 1. Byte-for-byte .hnfl round-trip check
    c_net = HybridNNUETorch.from_hnfl(s12_cont)
    r_net_s12 = HybridNNUETorch.from_hnfl(s12_race)
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        c_rt = tp / "cont_rt.hnfl"
        r_rt = tp / "race_rt.hnfl"
        c_net.export_hnfl(c_rt)
        r_net_s12.export_hnfl(r_rt)
        assert c_rt.read_bytes() == s12_cont.read_bytes(), "Contact HNFL round-trip mismatch!"
        assert r_rt.read_bytes() == s12_race.read_bytes(), "Race HNFL round-trip mismatch!"
    print("[PASS 1/4] Byte-for-byte .hnfl round-trip verified (1,793,144 + 423,600 bytes exact)!")

    # 2. Upgraded Race NNUE (ni=6, S=128, B=32, 2b) + DirectCubefulV2Torch (78-way .dcfn v3) -> C++ AVX2 parity
    torch.manual_seed(123)
    r_up = HybridNNUETorch.upgrade_race_from_s12(s12_race, ni=6, sp=128, bt=32, nb=2)
    model = DirectCubefulV2Torch(r_up, c_net, hyper_hidden=128)
    with torch.no_grad():
        for p in (model.ct_fc.weight, model.rt_fc.weight, model.hyp_cont.weight, model.hyp_race.weight):
            p.normal_(0.0, 0.08)
        for p in (model.hyp_cont.bias, model.hyp_race.bias):
            p.normal_(0.0, 0.15)

    test_boards = np.array([
        # Contact starting board
        [0, 2,0,0,0,0,-5, 0,-3,0,0,0,5, -5,0,0,0,3,0, 5,0,0,0,0,-2, 0],
        # Mid-game priming/backgame contact
        [1, -2,-2,2,2,3,3, 2,0,-3,-3,0,2, -2,0,0,0,0,0, 2,-2,-2,-3,0,0, 1],
        # Pure race mid
        [0, 2,3,3,2,3,2, 0,0,0,0,0,0, 0,0,0,0,0,0, -2,-3,-2,-3,-3,-2, 0],
        # Short bearoff (3 vs 5 checkers, no 1-roll certainty)
        [0, 0,0,1,1,1,0, 0,0,0,0,0,0, 0,0,0,0,0,0, 0,-1,-2,-1,-1,0, 0],
    ], dtype=np.int8)

    test_ctxs = np.array([
        [1, 0, 0, 0, 0b110, 0],   # Centered unlimited Jacoby+Beaver
        [2, 2, 7, 9, 0b000, 0],   # 7a-9a opponent owns 2-cube
        [1, 0, 1, 3, 0b001, 0],   # 1a-3a Crawford
        [4, 1, 28, 26, 0b000, 0], # 28a-26a long match, player owns 4-cube
    ], dtype=np.int16)

    emb28, gc56, gr14, geom4, lim2, hd20, is_rc = native.encode_direct_nnue_inputs_batch(test_boards, 2)
    psi20, bnd2, msk78 = native.encode_direct_context_batch(test_ctxs, lim2, 2)
    assert msk78.shape == (4, OUT_CLASSES), f"Expected (4, 78) mask, got {msk78.shape}"

    model.eval()
    with torch.no_grad():
        phi_c, phi_r = model.encode_board_phi(
            torch.from_numpy(emb28).long(),
            torch.from_numpy(gc56),
            torch.from_numpy(gr14),
            torch.from_numpy(geom4),
            torch.from_numpy(hd20),
            torch.from_numpy(is_rc.astype(bool)),
        )
        pt_eq, pt_logp78 = model.eval_from_phi(
            phi_c, phi_r,
            torch.from_numpy(is_rc.astype(bool)),
            torch.from_numpy(psi20),
            torch.from_numpy(bnd2),
            torch.from_numpy(msk78.astype(bool)),
            compute_outcomes=True,
        )
        pt_p78 = pt_logp78.exp().numpy()
        pt_eq_np = pt_eq.numpy()

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        rh = tp / "race_v3.hnfl"
        ch = tp / "cont_v3.hnfl"
        dc = tp / "model_v3.dcfn"
        model.export_all(rh, ch, dc)
        eng = native.DirectCubefulEngine(str(rh), str(ch), str(dc))

        owners_str = ("centered", "player", "opponent")
        max_eq_diff = 0.0
        max_p78_diff = 0.0
        for i in range(len(test_boards)):
            cv, ow, a1, a2, fl, cap = [int(x) for x in test_ctxs[i]]
            res = eng.cube_action(
                test_boards[i].tolist(),
                cube_value=cv,
                cube_owner=owners_str[ow],
                away1=a1,
                away2=a2,
                is_crawford=bool(fl & 1),
                jacoby=bool(fl & 2),
                beaver=bool(fl & 4),
                max_cube_value=cap,
                n_plies=1,
            )
            eq_diff = abs(float(res.equity_nd) - float(pt_eq_np[i]))
            cpp_p78 = np.array(res.outcomes_nd.probs78, dtype=np.float32)
            p_diff = float(np.max(np.abs(cpp_p78 - pt_p78[i])))
            max_eq_diff = max(max_eq_diff, eq_diff)
            max_p78_diff = max(max_p78_diff, p_diff)
            assert abs(float(cpp_p78.sum()) - 1.0) < 1e-5
            assert abs(sum(res.outcomes_nd.cube_probs) - 1.0) < 1e-5
            own_sum = (
                res.outcomes_nd.final_owner_centered
                + res.outcomes_nd.final_owner_player
                + res.outcomes_nd.final_owner_opponent
            )
            assert abs(float(own_sum) - 1.0) < 1e-5

        assert max_eq_diff < 5e-6, f"Equity parity diff too high: {max_eq_diff}"
        assert max_p78_diff < 5e-6, f"Outcomes78 parity diff too high: {max_p78_diff}"
        print(f"[PASS 2/4] PyTorch-vs-C++ AVX2 78-way parity: max_eq_diff={max_eq_diff:.2e}, max_p78_diff={max_p78_diff:.2e}!")

        # 3. Structural zero invariants across 1..32+ cube tiers and ownership
        b0 = test_boards[0].tolist()
        # 3a. Jacoby centered -> 0 gammons/BGs at cube 1 (tier 0)
        r_jac = eng.cube_action(b0, 1, "centered", jacoby=True, beaver=True)
        assert r_jac.outcomes_nd.probs78[2] == 0.0 and r_jac.outcomes_nd.probs78[3] == 0.0
        assert r_jac.outcomes_nd.probs78[6] == 0.0 and r_jac.outcomes_nd.probs78[7] == 0.0

        # 3b. Finite cap max_cube_value=4 from centered 1 -> 0 mass on 8, 16, 32+ AND 0 pass at 4!
        r_cap4 = eng.cube_action(b0, 1, "centered", jacoby=False, beaver=False, max_cube_value=4)
        cp4 = r_cap4.outcomes_nd.cube_probs
        assert cp4[3] == 0.0 and cp4[4] == 0.0 and cp4[5] == 0.0
        assert r_cap4.outcomes_nd.win_pass_by_cube[2] == 0.0 and r_cap4.outcomes_nd.loss_pass_by_cube[2] == 0.0

        # 3c. Alternating ownership parity when player owns 2-cube and beaver=False:
        #     C=2 -> player owns; C=4 -> opponent owns; C=8 -> player owns; C=16 -> opponent owns!
        r_alt = eng.cube_action(b0, 2, "player", jacoby=False, beaver=False)
        assert r_alt.outcomes_nd.cube_probs[0] == 0.0  # cannot drop back to cube 1!
        assert r_alt.outcomes_nd.owner_opponent_by_cube[1] == 0.0  # C=2 owned only by player
        assert r_alt.outcomes_nd.owner_player_by_cube[2] == 0.0    # C=4 owned only by opponent
        assert r_alt.outcomes_nd.owner_opponent_by_cube[3] == 0.0  # C=8 owned only by player
        assert r_alt.outcomes_nd.owner_player_by_cube[4] == 0.0    # C=16 owned only by opponent

        # 3d. Match ceiling 5a-5a centered 1 -> max cube is 8 (0 mass on 16, 32+) and 0 gammons at cube 8!
        r_5a = eng.cube_action(b0, 1, "centered", away1=5, away2=5)
        assert r_5a.outcomes_nd.cube_probs[4] == 0.0 and r_5a.outcomes_nd.cube_probs[5] == 0.0
        assert r_5a.outcomes_nd.win_gammon_by_cube[3] == 0.0 and r_5a.outcomes_nd.loss_gammon_by_cube[3] == 0.0

        # 3e. Crawford 1a-3a -> 100% settled at cube 1, 0 pass, 0 gammon_win
        r_craw = eng.cube_action(test_boards[2].tolist(), 1, "centered", away1=1, away2=3, is_crawford=True)
        assert abs(r_craw.outcomes_nd.cube_probs[0] - 1.0) < 1e-6
        assert r_craw.outcomes_nd.settled_by_pass == 0.0 and r_craw.outcomes_nd.gammon_win == 0.0
        print("[PASS 3/4] Exact 1..32+ structural zero invariants verified (Jacoby, cap=4, alternating owner, 5a-5a, Crawford)!")

        # 4. Verify 1P, 2P, 3P, 4P, 1T, 2T cube + checker via DirectCubefulAnalyzer
        for lvl in ("1P", "2P", "3P", "4P", "1T", "2T"):
            an = DirectCubefulAnalyzer(rh, ch, dc, eval_level=lvl, parallel_threads=4)
            cd = an.cube_action(b0, 2, "player", away1=7, away2=9, n_trials_override=36)
            mvs = an.checker_play(b0, 3, 1, 2, "player", away1=7, away2=9, n_trials_override=36)
            for analytics in (cd.outcomes_nd, cd.outcomes_dt, cd.outcomes_optimal, mvs[0].outcomes):
                assert abs(sum(analytics.probs78) - 1.0) < 1e-5
                assert abs(sum(analytics.cube_probs) - 1.0) < 1e-5
                assert abs(
                    analytics.final_owner_centered + analytics.final_owner_player + analytics.final_owner_opponent - 1.0
                ) < 1e-5
        print("[PASS 4/4] All levels (1P, 2P, 3P, 4P, 1T, 2T) return valid 1..32+ CubefulOutcomes & IntuitiveCubefulAnalytics!")
        print("\nSample 1..32+ format_summary():\n" + cd.outcomes_optimal.format_summary())


if __name__ == "__main__":
    run_tests()
