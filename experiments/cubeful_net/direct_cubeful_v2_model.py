"""End-to-End PyTorch module, .hnfl/.dcfn v3 exporter, and 1P-2T benchmark scorer for DirectCubefulEngine v3 (78-way Cube 1..32+ outcomes).

Key properties:
  - Unfrozen sparse NNUE stems (808-slot EmbeddingBag + exact tactical globals) trained end-to-end.
  - Upgraded 100% pure-neural Race NNUE (ni=6, S=128, B=32, 2 ResReGLU blocks + 8 exact O(1) bearoff
    roll-count/crossover features; ZERO BearoffDB or endgame lookup table!).
  - Jointly predicts scalar cubeful branch equity V(board, psi20) AND 78-way mutually exclusive
    cubeful game & cube-state outcome probabilities out to 32+ (CubefulOutcomes), with exact structural masking.
  - Zero traditional cubeless probabilities [W, GW, BW, GL, BL] anywhere in the engine.
"""
from __future__ import annotations

import struct
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_utils import BLUNDER_THRESHOLD, TRIVIAL_SPREAD, _is_trivial_cube, native
from pcdovn_model import outcome_limits_fast

HNFL_MAGIC = 0x484E464C
DCFN_MAGIC = 0x4E464344
DCFN_VERSION = 3

PSI_DIM = 20
OUT_CLASSES = 78
RACE_EXTRA_GEOM = 8

CONT_PHI_DIM = 64
RACE_PHI_DIM = 48
CONT_KINKS = 24
RACE_KINKS = 16

CONT_OUT_FEAT = CONT_PHI_DIM + CONT_KINKS  # 88
RACE_OUT_FEAT = RACE_PHI_DIM + RACE_KINKS  # 64

CONT_EQ_OUT = CONT_PHI_DIM + 1 + CONT_KINKS * CONT_PHI_DIM + CONT_KINKS + CONT_KINKS  # 1649
RACE_EQ_OUT = RACE_PHI_DIM + 1 + RACE_KINKS * RACE_PHI_DIM + RACE_KINKS + RACE_KINKS  # 849

CONT_PROB_OUT = CONT_OUT_FEAT * OUT_CLASSES + OUT_CLASSES  # 88 * 78 + 78 = 6942
RACE_PROB_OUT = RACE_OUT_FEAT * OUT_CLASSES + OUT_CLASSES  # 64 * 78 + 78 = 5070

CONT_HEAD_OUT = CONT_EQ_OUT + CONT_PROB_OUT  # 8591
RACE_HEAD_OUT = RACE_EQ_OUT + RACE_PROB_OUT  # 5919

CUBE_LEVEL_LABELS = ("1", "2", "4", "8", "16", "32+")
TIER_MULT_LABELS = ("1x", "2x", "4x", "8x", "16x", "32x+")


def _build_outcome78_names() -> tuple[str, ...]:
    names = [
        "win_pass_0",
        "win_single_0",
        "win_gammon_0",
        "win_bg_0",
        "loss_pass_0",
        "loss_single_0",
        "loss_gammon_0",
        "loss_bg_0",
    ]
    for k, tl in enumerate(TIER_MULT_LABELS[1:], start=1):
        _ = k
        names.extend([
            f"win_pass_{tl}",
            f"win_single_pown_{tl}",
            f"win_gammon_pown_{tl}",
            f"win_bg_pown_{tl}",
            f"win_single_oown_{tl}",
            f"win_gammon_oown_{tl}",
            f"win_bg_oown_{tl}",
            f"loss_pass_{tl}",
            f"loss_single_pown_{tl}",
            f"loss_gammon_pown_{tl}",
            f"loss_bg_pown_{tl}",
            f"loss_single_oown_{tl}",
            f"loss_gammon_oown_{tl}",
            f"loss_bg_oown_{tl}",
        ])
    assert len(names) == OUT_CLASSES
    return tuple(names)


OUTCOME78_NAMES = _build_outcome78_names()

OUTCOME14_NAMES = (
    "win_pass_1x",
    "win_pass_mult",
    "win_single_1x",
    "win_gammon_1x",
    "win_bg_1x",
    "win_single_mult",
    "win_gammon_mult",
    "loss_pass_1x",
    "loss_pass_mult",
    "loss_single_1x",
    "loss_gammon_1x",
    "loss_bg_1x",
    "loss_single_mult",
    "loss_gammon_mult",
)


def pack_contrast12_torch(raw6: torch.Tensor) -> torch.Tensor:
    """Bit-for-bit PyTorch match to DirectCubefulEngine::pack_contrast12_no_prob
    (4th-order rational resonance + active contrasts, zero expf, zero softmax, zero extinct-channel tail noise!).
    """
    m = raw6.max(dim=-1, keepdim=True).values
    u = m - raw6
    u2 = u * u
    r = 1.0 / (1.0 + u + 0.5 * u2 + 0.16666667 * (u2 * u) + 0.04166667 * (u2 * u2))
    c6 = r[:, 2] - r[:, 3]
    c7 = r[:, 1] - r[:, 4]
    c8 = r[:, 0] - r[:, 5]
    c9 = (r[:, 0] + r[:, 1] + r[:, 2]) - (r[:, 3] + r[:, 4] + r[:, 5])
    sw_sl = 0.5 * (raw6[:, 2] - raw6[:, 3])
    c10 = sw_sl / (1.0 + sw_sl.abs())
    c11 = (r[:, 0] + r[:, 1] + r[:, 2] + r[:, 3] + r[:, 4] + r[:, 5]) * 0.25
    return torch.cat([r, torch.stack([c6, c7, c8, c9, c10, c11], dim=-1)], dim=-1)


class HybridNNUETorch(nn.Module):
    """Exact differentiable PyTorch mirror of C++ HybridNNUENet (.hnfl FP32)."""

    def __init__(self, ni: int, sp: int, bt: int, nb: int, nh: int):
        super().__init__()
        self.ni = int(ni)
        self.sp = int(sp)
        self.sw = 2 * int(sp)
        self.bt = int(bt)
        self.nb = int(nb)
        self.nh = int(nh)

        # Row 808 is padding_idx (fixed zero)
        self.emb = nn.EmbeddingBag(809, self.sw, mode="sum", padding_idx=808)
        nn.init.zeros_(self.emb.weight)
        if self.ni > 0:
            self.w0_T = nn.Parameter(torch.zeros(self.ni, self.sw))
        else:
            self.register_parameter("w0_T", None)
        self.b0 = nn.Parameter(torch.zeros(self.sw))

        # Multi-head parameters batched cleanly as [nh, ...] for single-kernel GPU execution
        self.w_skip_rm = nn.Parameter(torch.zeros(self.nh, 6, self.sp))
        self.b_out_6 = nn.Parameter(torch.zeros(self.nh, 6))
        self.w_down_T = nn.Parameter(torch.zeros(self.nh, self.sp, self.bt))
        self.b_down = nn.Parameter(torch.zeros(self.nh, self.bt))

        self.w_gate_T = nn.ParameterList([
            nn.Parameter(torch.zeros(self.nh, self.bt, 2 * self.bt)) for _ in range(self.nb)
        ])
        self.b_gate = nn.ParameterList([
            nn.Parameter(torch.zeros(self.nh, 2 * self.bt)) for _ in range(self.nb)
        ])
        self.w_proj_T = nn.ParameterList([
            nn.Parameter(torch.zeros(self.nh, self.bt, self.bt)) for _ in range(self.nb)
        ])
        self.b_proj = nn.ParameterList([
            nn.Parameter(torch.zeros(self.nh, self.bt)) for _ in range(self.nb)
        ])
        self.w_out_rm = nn.Parameter(torch.zeros(self.nh, 6, self.bt))

    @classmethod
    def from_hnfl(cls, path: Path) -> "HybridNNUETorch":
        raw = path.read_bytes()
        magic, ni, sp, bt, nb, nh = struct.unpack_from("<I5i", raw, 0)
        assert magic == HNFL_MAGIC, f"Expected HNFL magic in {path}, got {hex(magic)}"
        m = cls(ni=ni, sp=sp, bt=bt, nb=nb, nh=nh)
        off = 24

        def take(shape):
            nonlocal off
            cnt = int(np.prod(shape))
            arr = np.frombuffer(raw, dtype=np.float32, count=cnt, offset=off).copy().reshape(shape)
            off += cnt * 4
            return torch.from_numpy(arr)

        with torch.no_grad():
            m.emb.weight[:808].copy_(take((808, 2 * sp)))
            m.emb.weight[808].zero_()
            if ni > 0:
                m.w0_T.copy_(take((ni, 2 * sp)))
            m.b0.copy_(take((2 * sp,)))

            for h in range(nh):
                m.w_skip_rm[h].copy_(take((6, sp)))
                m.b_out_6[h].copy_(take((6,)))
                m.w_down_T[h].copy_(take((sp, bt)))
                m.b_down[h].copy_(take((bt,)))
                for b in range(nb):
                    m.w_gate_T[b][h].copy_(take((bt, 2 * bt)))
                    m.b_gate[b][h].copy_(take((2 * bt,)))
                    m.w_proj_T[b][h].copy_(take((bt, bt)))
                    m.b_proj[b][h].copy_(take((bt,)))
                m.w_out_rm[h].copy_(take((6, bt)))

        assert off == len(raw), f"Unparsed trailing bytes in {path}: {off} != {len(raw)}"
        return m

    @classmethod
    def upgrade_race_from_s12(
        cls, s12_race_path: Path, *, ni: int = 6, sp: int = 128, bt: int = 32, nb: int = 2, seed: int = 42
    ) -> "HybridNNUETorch":
        """Warm-starts a high-capacity pure-neural race net (ni=6, S=128, B=32, 2 blocks)
        from Stage 12's (ni=0, S=64, B=16, 1 block) race trunk so step-0 outputs preserve
        Stage 12's race features while unlocking 2x width, 2x depth, and RACE6_GLOBALS!
        """
        base = cls.from_hnfl(s12_race_path)
        assert base.nh == 1 and base.sp <= sp and base.bt <= bt and base.nb <= nb
        gen = torch.Generator().manual_seed(seed)
        m = cls(ni=ni, sp=sp, bt=bt, nb=nb, nh=1)

        s0, b0 = base.sp, base.bt
        with torch.no_grad():
            # Copy first s0 pairs (both u in [0..s0) and v in [sp..sp+s0))
            m.emb.weight[:808, :s0].copy_(base.emb.weight[:808, :s0])
            m.emb.weight[:808, sp : sp + s0].copy_(base.emb.weight[:808, s0 : 2 * s0])
            # Small random symmetry-breaking init on new stem pairs [s0..sp)
            m.emb.weight[:808, s0:sp].normal_(0.0, 0.015, generator=gen)
            m.emb.weight[:808, sp + s0 : 2 * sp].normal_(0.0, 0.015, generator=gen)
            m.emb.weight[808].zero_()

            if ni > 0:
                m.w0_T[:, s0:sp].normal_(0.0, 0.02, generator=gen)
                m.w0_T[:, sp + s0 : 2 * sp].normal_(0.0, 0.02, generator=gen)

            m.b0[:s0].copy_(base.b0[:s0])
            m.b0[sp : sp + s0].copy_(base.b0[s0 : 2 * s0])
            m.b0[s0:sp].fill_(0.05)

            m.w_skip_rm[0, :, :s0].copy_(base.w_skip_rm[0])
            m.b_out_6[0].copy_(base.b_out_6[0])

            m.w_down_T[0, :s0, :b0].copy_(base.w_down_T[0])
            m.w_down_T[0, s0:, b0:].normal_(0.0, 0.04, generator=gen)
            m.w_down_T[0, :s0, b0:].normal_(0.0, 0.03, generator=gen)
            m.b_down[0, :b0].copy_(base.b_down[0])
            m.b_down[0, b0:].fill_(0.05)

            # Block 0: copy existing 16-dim block + gentle init on dims [16..32)
            m.w_gate_T[0][0, :b0, :b0].copy_(base.w_gate_T[0][0, :, :b0])
            m.w_gate_T[0][0, :b0, bt : bt + b0].copy_(base.w_gate_T[0][0, :, b0 : 2 * b0])
            m.w_gate_T[0][0, b0:, b0:bt].normal_(0.0, 0.05, generator=gen)
            m.w_gate_T[0][0, b0:, bt + b0 :].normal_(0.0, 0.05, generator=gen)
            m.b_gate[0][0, :b0].copy_(base.b_gate[0][0, :b0])
            m.b_gate[0][0, bt : bt + b0].copy_(base.b_gate[0][0, b0 : 2 * b0])

            m.w_proj_T[0][0, :b0, :b0].copy_(base.w_proj_T[0][0])
            m.w_proj_T[0][0, b0:, b0:].normal_(0.0, 0.03, generator=gen)
            m.b_proj[0][0, :b0].copy_(base.b_proj[0][0])

            # Additional blocks >= 1: ReGLU gate initialized active, w_proj zero-init (exact residual identity at step 0!)
            for blk_i in range(1, nb):
                m.w_gate_T[blk_i][0].normal_(0.0, 0.06, generator=gen)
                m.b_gate[blk_i][0, :bt].fill_(0.05)
                m.w_proj_T[blk_i][0].zero_()
                m.b_proj[blk_i][0].zero_()

            m.w_out_rm[0, :, :b0].copy_(base.w_out_rm[0])
        return m

    @torch.no_grad()
    def export_hnfl(self, out_path: Path) -> Path:
        dev = next(self.parameters()).device
        self.cpu()
        hdr = struct.pack("<I5i", HNFL_MAGIC, self.ni, self.sp, self.bt, self.nb, self.nh)
        parts = [
            hdr,
            np.ascontiguousarray(self.emb.weight[:808].numpy(), dtype=np.float32).tobytes(),
        ]
        if self.ni > 0:
            parts.append(np.ascontiguousarray(self.w0_T.numpy(), dtype=np.float32).tobytes())
        parts.append(np.ascontiguousarray(self.b0.numpy(), dtype=np.float32).tobytes())

        for h in range(self.nh):
            parts.append(np.ascontiguousarray(self.w_skip_rm[h].numpy(), dtype=np.float32).tobytes())
            parts.append(np.ascontiguousarray(self.b_out_6[h].numpy(), dtype=np.float32).tobytes())
            parts.append(np.ascontiguousarray(self.w_down_T[h].numpy(), dtype=np.float32).tobytes())
            parts.append(np.ascontiguousarray(self.b_down[h].numpy(), dtype=np.float32).tobytes())
            for b in range(self.nb):
                parts.append(np.ascontiguousarray(self.w_gate_T[b][h].numpy(), dtype=np.float32).tobytes())
                parts.append(np.ascontiguousarray(self.b_gate[b][h].numpy(), dtype=np.float32).tobytes())
                parts.append(np.ascontiguousarray(self.w_proj_T[b][h].numpy(), dtype=np.float32).tobytes())
                parts.append(np.ascontiguousarray(self.b_proj[b][h].numpy(), dtype=np.float32).tobytes())
            parts.append(np.ascontiguousarray(self.w_out_rm[h].numpy(), dtype=np.float32).tobytes())

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"".join(parts))
        self.to(dev)
        return out_path

    def forward_latents(
        self, emb28: torch.Tensor, globals_x: torch.Tensor | None, head_idx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (h0 [N, S], raw6 [N, 6], z_bot [N, B]) with zero softmax/exp!"""
        # Guarantee padding row 808 stays exact zero even if optimizer had momentum
        if self.training:
            with torch.no_grad():
                self.emb.weight[808].zero_()
        stem = self.emb(emb28) + self.b0
        if self.ni > 0 and globals_x is not None:
            stem = stem + globals_x @ self.w0_T
        h0 = F.relu(stem[:, : self.sp]) * stem[:, self.sp :]

        if self.nh == 1:
            z = F.relu(h0 @ self.w_down_T[0] + self.b_down[0])
            for b in range(self.nb):
                gp = z @ self.w_gate_T[b][0] + self.b_gate[b][0]
                g = F.relu(gp[:, : self.bt]) * gp[:, self.bt :]
                z = z + (g @ self.w_proj_T[b][0] + self.b_proj[b][0])
            raw6 = self.b_out_6[0] + h0 @ self.w_skip_rm[0].T + z @ self.w_out_rm[0].T
            return h0, raw6, z

        assert head_idx is not None
        h_long = head_idx.long()
        wd = self.w_down_T[h_long]  # [N, S, B]
        bd = self.b_down[h_long]    # [N, B]
        z = F.relu(torch.bmm(h0.unsqueeze(1), wd).squeeze(1) + bd)
        for b in range(self.nb):
            wg = self.w_gate_T[b][h_long]
            bg = self.b_gate[b][h_long]
            gp = torch.bmm(z.unsqueeze(1), wg).squeeze(1) + bg
            g = F.relu(gp[:, : self.bt]) * gp[:, self.bt :]
            wp = self.w_proj_T[b][h_long]
            bp = self.b_proj[b][h_long]
            z = z + (torch.bmm(g.unsqueeze(1), wp).squeeze(1) + bp)

        ws = self.w_skip_rm[h_long]  # [N, 6, S]
        wo = self.w_out_rm[h_long]   # [N, 6, B]
        bo = self.b_out_6[h_long]    # [N, 6]
        raw6 = (
            bo
            + torch.bmm(ws, h0.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(wo, z.unsqueeze(-1)).squeeze(-1)
        )
        return h0, raw6, z


class DirectCubefulV2Torch(nn.Module):
    """End-to-End PyTorch mirror of C++ DirectCubefulEngine (.dcfn v2 + .hnfl trunks)."""

    def __init__(
        self,
        race_trunk: HybridNNUETorch,
        cont_trunk: HybridNNUETorch,
        hyper_hidden: int = 128,
    ):
        super().__init__()
        self.race_trunk = race_trunk
        self.cont_trunk = cont_trunk
        self.hyper_hidden = int(hyper_hidden)

        dc = cont_trunk.sp + cont_trunk.ni                      # 160 + 56 = 216
        dr = race_trunk.sp + race_trunk.ni + RACE_EXTRA_GEOM    # 128 + 6 + 8 = 142

        self.ct_fc = nn.Linear(dc, 24)
        self.rt_fc = nn.Linear(dr, 32)
        nn.init.normal_(self.ct_fc.weight, std=0.02)
        nn.init.zeros_(self.ct_fc.bias)
        nn.init.normal_(self.rt_fc.weight, std=0.02)
        nn.init.zeros_(self.rt_fc.bias)

        self.hyp_fc1 = nn.Linear(PSI_DIM, self.hyper_hidden)
        self.hyp_fc2 = nn.Linear(self.hyper_hidden, self.hyper_hidden)
        self.hyp_cont = nn.Linear(self.hyper_hidden, CONT_HEAD_OUT)
        self.hyp_race = nn.Linear(self.hyper_hidden, RACE_HEAD_OUT)
        nn.init.normal_(self.hyp_cont.weight, std=0.01)
        nn.init.zeros_(self.hyp_cont.bias)
        nn.init.normal_(self.hyp_race.weight, std=0.01)
        nn.init.zeros_(self.hyp_race.bias)

    def encode_board_phi(
        self,
        emb28: torch.Tensor,
        gc56: torch.Tensor,
        gr14: torch.Tensor,
        geom4: torch.Tensor,
        head20: torch.Tensor,
        is_race: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Computes phi_c [N, 64] and phi_r [N, 48] end-to-end through unfrozen sparse NNUE trunks."""
        n = emb28.shape[0]
        dev = emb28.device
        phi_c = torch.zeros((n, CONT_PHI_DIM), dtype=torch.float32, device=dev)
        phi_r = torch.zeros((n, RACE_PHI_DIM), dtype=torch.float32, device=dev)

        c_idx = torch.nonzero(~is_race, as_tuple=True)[0]
        if c_idx.numel() > 0:
            h0_c, raw6_c, z24_c = self.cont_trunk.forward_latents(
                emb28[c_idx], gc56[c_idx, : self.cont_trunk.ni], head20[c_idx]
            )
            c12 = pack_contrast12_torch(raw6_c)
            z_cl = torch.clamp(0.25 * z24_c, -4.0, 4.0)
            ztac = F.relu(self.ct_fc(torch.cat([h0_c, gc56[c_idx, : self.cont_trunk.ni]], dim=-1)))
            phi_c[c_idx] = torch.cat([c12, z_cl, geom4[c_idx], ztac], dim=-1)

        r_idx = torch.nonzero(is_race, as_tuple=True)[0]
        if r_idx.numel() > 0:
            g_r_stem = gr14[r_idx, : self.race_trunk.ni] if self.race_trunk.ni > 0 else None
            extra8 = gr14[r_idx, 6:14]
            h0_r, raw6_r, z_r = self.race_trunk.forward_latents(emb28[r_idx], g_r_stem, None)
            c12_r = pack_contrast12_torch(raw6_r)
            z_r_cl = torch.clamp(0.25 * z_r, -4.0, 4.0)
            if z_r_cl.shape[1] < 32:
                z_r_cl = F.pad(z_r_cl, (0, 32 - z_r_cl.shape[1]))
            rt_in_parts = [h0_r]
            if self.race_trunk.ni > 0:
                rt_in_parts.append(gr14[r_idx, : self.race_trunk.ni])
            rt_in_parts.append(extra8)
            ztac_r = F.relu(self.rt_fc(torch.cat(rt_in_parts, dim=-1)))
            phi_r[r_idx] = torch.cat([c12_r, z_r_cl[:, :32] + ztac_r, geom4[r_idx]], dim=-1)

        return phi_c, phi_r

    def eval_from_phi(
        self,
        phi_c: torch.Tensor,
        phi_r: torch.Tensor,
        is_race: torch.Tensor,
        psi20: torch.Tensor,
        bounds2: torch.Tensor,
        mask78: torch.Tensor | None = None,
        compute_outcomes: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Evaluates branch cubeful equity (and optional masked 78-way outcome log-probs)."""
        h = F.silu(self.hyp_fc2(F.silu(self.hyp_fc1(psi20))))
        rc_out = self.hyp_cont(h)
        rr_out = self.hyp_race(h)

        # Contact scalar equity
        wc_lin = rc_out[:, :64]
        bc0 = rc_out[:, 64]
        wc1 = rc_out[:, 65 : 65 + 64 * 24].view(-1, 64, 24)
        bc1 = rc_out[:, 65 + 64 * 24 : 65 + 64 * 24 + 24]
        vc1 = rc_out[:, 65 + 64 * 24 + 24 : CONT_EQ_OUT]
        rk_c = F.relu(torch.bmm(phi_c.unsqueeze(1), wc1).squeeze(1) + bc1)
        val_c = bc0 + (phi_c * wc_lin).sum(dim=-1) + (rk_c * vc1).sum(dim=-1)

        # Race scalar equity
        wr_lin = rr_out[:, :48]
        br0 = rr_out[:, 48]
        wr1 = rr_out[:, 49 : 49 + 48 * 16].view(-1, 48, 16)
        br1 = rr_out[:, 49 + 48 * 16 : 49 + 48 * 16 + 16]
        vr1 = rr_out[:, 49 + 48 * 16 + 16 : RACE_EQ_OUT]
        rk_r = F.relu(torch.bmm(phi_r.unsqueeze(1), wr1).squeeze(1) + br1)
        val_r = br0 + (phi_r * wr_lin).sum(dim=-1) + (rk_r * vr1).sum(dim=-1)

        raw_val = torch.where(is_race, val_r, val_c)
        lo = bounds2[:, 0]
        hi = bounds2[:, 1]
        eq = torch.where((hi - lo) <= 1e-6, lo, torch.max(lo, torch.min(hi, raw_val)))

        if not compute_outcomes:
            return eq, None

        # Contact 78-way outcome logits
        pc_raw = rc_out[:, CONT_EQ_OUT:]
        wc_prob = pc_raw[:, : CONT_OUT_FEAT * OUT_CLASSES].view(-1, CONT_OUT_FEAT, OUT_CLASSES)
        bc_prob = pc_raw[:, CONT_OUT_FEAT * OUT_CLASSES :]
        fc_out = torch.cat([phi_c, rk_c], dim=-1)  # [N, 88]
        logits_c = torch.bmm(fc_out.unsqueeze(1), wc_prob).squeeze(1) + bc_prob

        # Race 78-way outcome logits
        pr_raw = rr_out[:, RACE_EQ_OUT:]
        wr_prob = pr_raw[:, : RACE_OUT_FEAT * OUT_CLASSES].view(-1, RACE_OUT_FEAT, OUT_CLASSES)
        br_prob = pr_raw[:, RACE_OUT_FEAT * OUT_CLASSES :]
        fr_out = torch.cat([phi_r, rk_r], dim=-1)  # [N, 64]
        logits_r = torch.bmm(fr_out.unsqueeze(1), wr_prob).squeeze(1) + br_prob

        logits = torch.where(is_race.unsqueeze(-1), logits_r, logits_c)
        if mask78 is not None:
            logits = logits.masked_fill(~mask78, -1e9)
        log_p78 = F.log_softmax(logits, dim=-1)
        return eq, log_p78

    @torch.no_grad()
    def export_all(
        self,
        race_hnfl_path: Path,
        cont_hnfl_path: Path,
        dcfn_path: Path,
        *,
        canonical_1ply: bool = False,
    ) -> None:
        self.race_trunk.export_hnfl(race_hnfl_path)
        self.cont_trunk.export_hnfl(cont_hnfl_path)

        dev = next(self.parameters()).device
        self.cpu()
        flags = (1 if canonical_1ply else 0) | 2
        hdr = struct.pack(
            "<16I",
            DCFN_MAGIC,
            DCFN_VERSION,
            flags,
            self.cont_trunk.sp,
            self.cont_trunk.ni,
            self.cont_trunk.bt,
            24,
            self.race_trunk.sp,
            self.race_trunk.ni,
            self.race_trunk.bt,
            32,
            PSI_DIM,
            self.hyper_hidden,
            CONT_KINKS,
            RACE_KINKS,
            OUT_CLASSES,
        )
        assert len(hdr) == 64

        tensors = [
            self.ct_fc.weight.T.contiguous().numpy(),
            self.ct_fc.bias.contiguous().numpy(),
            self.rt_fc.weight.T.contiguous().numpy(),
            self.rt_fc.bias.contiguous().numpy(),
            self.hyp_fc1.weight.T.contiguous().numpy(),
            self.hyp_fc1.bias.contiguous().numpy(),
            self.hyp_fc2.weight.T.contiguous().numpy(),
            self.hyp_fc2.bias.contiguous().numpy(),
            self.hyp_cont.weight.T.contiguous().numpy(),
            self.hyp_cont.bias.contiguous().numpy(),
            self.hyp_race.weight.T.contiguous().numpy(),
            self.hyp_race.bias.contiguous().numpy(),
        ]
        dcfn_path.parent.mkdir(parents=True, exist_ok=True)
        with dcfn_path.open("wb") as f:
            f.write(hdr)
            for arr in tensors:
                f.write(np.ascontiguousarray(arr, dtype=np.float32).tobytes())
        self.to(dev)


def score_direct_v2_benchmark(
    decs: list[dict],
    eng,
    *,
    level: str = "1P",
    is_match: bool = False,
    n_threads: int = 8,
    jacoby: bool = True,
    beaver: bool = True,
    n_trials_override: int = 0,
) -> dict:
    """Official PR + wall-clock + CubefulOutcomes invariant scorer across 1P, 2P, 3P, 4P, 1T, 2T."""
    t0 = time.perf_counter()
    chk_idx, chk_inp = [], []
    cub_idx, cub_inp = [], []
    for i, d in enumerate(decs):
        kind = d.get("kind", d.get("decision_type", "checker"))
        if kind == "checker":
            if len(d["moves"]) < 2:
                continue
            chk_idx.append(i)
            inp = dict(
                board=d["board"],
                die1=d["dice"][0],
                die2=d["dice"][1],
                cube_value=d["cube_value"],
                cube_owner=d["cube_owner"],
            )
            if is_match or d.get("away1", 0) > 0:
                inp.update(away1=d["away1"], away2=d["away2"], is_crawford=d.get("is_crawford", False))
            chk_inp.append(inp)
        elif kind == "cube":
            if d["cube_owner"] == "opponent":
                continue
            cub_idx.append(i)
            inp = dict(board=d["board"], cube_value=d["cube_value"], cube_owner=d["cube_owner"])
            if is_match or d.get("away1", 0) > 0:
                inp.update(away1=d["away1"], away2=d["away2"], is_crawford=d.get("is_crawford", False))
            cub_inp.append(inp)

    lvl = level.upper()
    eng.clear_search_cache()
    if lvl in ("1P", "2P", "3P", "4P"):
        n_plies = int(lvl[0])
        chk_out = (
            eng.batch_checker_play(
                chk_inp, n_plies=n_plies, n_threads=n_threads,
                jacoby=not is_match and jacoby, beaver=not is_match and beaver,
            )
            if chk_inp else []
        )
        cub_out = (
            eng.batch_cube_action(
                cub_inp, n_plies=n_plies, n_threads=n_threads,
                jacoby=not is_match and jacoby, beaver=not is_match and beaver,
            )
            if cub_inp else []
        )
    elif lvl in ("1T", "2T"):
        lcode = int(lvl[0])
        chk_out = (
            eng.batch_rollout_checker(
                chk_inp, level_code=lcode, n_trials_override=n_trials_override, n_threads=n_threads,
                jacoby=not is_match and jacoby, beaver=not is_match and beaver,
            )
            if chk_inp else []
        )
        cub_out = (
            eng.batch_rollout_cube(
                cub_inp, level_code=lcode, n_trials_override=n_trials_override, n_threads=n_threads,
                jacoby=not is_match and jacoby, beaver=not is_match and beaver,
            )
            if cub_inp else []
        )
    else:
        raise ValueError(f"Unsupported level: {level}")
    elapsed = time.perf_counter() - t0

    chk_err, chk_n, chk_bl = 0.0, 0, 0
    ro_chk_err, ro_chk_n, filt_chk_err = 0.0, 0, 0
    has_ro_labels = False
    div_err, div_n = 0.0, 0
    aln_err, aln_n = 0.0, 0
    chk_contact_err, chk_contact_n = 0.0, 0
    chk_race_err, chk_race_n = 0.0, 0
    dbl_err, dbl_n, dbl_bl = 0.0, 0, 0
    owned_err, owned_n = 0.0, 0
    tak_err, tak_n, tak_bl = 0.0, 0, 0
    cube_errs_detail = Counter()
    max_outcome_sum_err = 0.0

    for r_i, i in enumerate(chk_idx):
        d = decs[i]
        moves = d["moves"]
        best_eq = max(m["equity"] for m in moves)
        best_cf_b = tuple(max(moves, key=lambda m: m["equity"])["board"])
        has_cl = all("cubeless_equity" in m and m["cubeless_equity"] is not None for m in moves)
        is_div = False
        if has_cl:
            best_cl_b = tuple(max(moves, key=lambda m: m["cubeless_equity"])["board"])
            is_div = best_cf_b != best_cl_b
        ref_map = {tuple(m["board"]): m for m in moves}
        mvs = chk_out[r_i]
        if not mvs:
            continue
        p78 = mvs[0].outcomes.probs78
        c6 = mvs[0].outcomes.cube_probs
        max_outcome_sum_err = max(max_outcome_sum_err, abs(sum(p78) - 1.0), abs(sum(c6) - 1.0))
        pick = tuple(mvs[0].board)
        picked_ref = ref_map.get(pick)
        if picked_ref is None:
            continue
        err = max(0.0, best_eq - picked_ref["equity"])
        chk_err += err
        chk_n += 1
        if "eval_level" in picked_ref:
            has_ro_labels = True
            if picked_ref["eval_level"] == "Rollout":
                ro_chk_err += err
                ro_chk_n += 1
            else:
                filt_chk_err += err
        if err > BLUNDER_THRESHOLD:
            chk_bl += 1
        if is_div:
            div_err += err
            div_n += 1
        else:
            aln_err += err
            aln_n += 1
        _, _, _, _, rc, _, _ = outcome_limits_fast(d["board"])
        if rc:
            chk_race_err += err
            chk_race_n += 1
        else:
            chk_contact_err += err
            chk_contact_n += 1

    for r_i, i in enumerate(cub_idx):
        d = decs[i]
        nd, dt, dp = d["equity_nd"], d["equity_dt"], d["equity_dp"]
        has_double = d.get("has_double")
        has_take = d.get("has_take")
        if has_double is None:
            has_double = not _is_trivial_cube(nd, dt, dp)
            sh_dbl_ref = bool(d["should_double_ref"]) if "should_double_ref" in d else (min(dt, dp) > nd)
            has_take = sh_dbl_ref and (abs(dt - dp) >= TRIVIAL_SPREAD or bool(d.get("is_beaver")))
        res = cub_out[r_i]
        p78 = res.outcomes_optimal.probs78
        c6 = res.outcomes_optimal.cube_probs
        max_outcome_sum_err = max(max_outcome_sum_err, abs(sum(p78) - 1.0), abs(sum(c6) - 1.0))
        if has_double:
            opt = max(nd, min(dt, dp))
            act = min(dt, dp) if res.should_double else nd
            err = max(0.0, opt - act)
            dbl_err += err
            dbl_n += 1
            if err > BLUNDER_THRESHOLD:
                dbl_bl += 1
            if d["cube_owner"] == "player":
                owned_err += err
                owned_n += 1
            if err > 1e-6:
                cube_errs_detail["missed_double" if not res.should_double else "wrong_double"] += 1
        if has_take:
            opt_t = min(dt, dp)
            act_t = dt if res.should_take else dp
            err_t = max(0.0, act_t - opt_t)
            tak_err += err_t
            tak_n += 1
            if err_t > BLUNDER_THRESHOLD:
                tak_bl += 1
            if err_t > 1e-6:
                cube_errs_detail["wrong_take" if res.should_take else "wrong_pass"] += 1

    tot_n = chk_n + dbl_n + tak_n
    tot_err = chk_err + dbl_err + tak_err
    cub_n = dbl_n + tak_n
    cub_err = dbl_err + tak_err
    pr_ro = (
        round(((ro_chk_err + cub_err) / max(1, ro_chk_n + cub_n)) * 500.0, 4)
        if has_ro_labels else None
    )
    return {
        "level": lvl,
        "total_pr": round((tot_err / max(1, tot_n)) * 500.0, 4),
        "pr_rollout_graded": pr_ro,
        "rollout_grade_pct": round(100.0 * ro_chk_n / max(1, chk_n), 2) if has_ro_labels else None,
        "filter_graded_mass_pct": round(100.0 * filt_chk_err / max(1e-12, tot_err), 2) if has_ro_labels and tot_err > 0 else None,
        "checker_pr": round((chk_err / max(1, chk_n)) * 500.0, 4),
        "checker_contact_pr": round((chk_contact_err / max(1, chk_contact_n)) * 500.0, 4) if chk_contact_n else None,
        "checker_race_pr": round((chk_race_err / max(1, chk_race_n)) * 500.0, 4) if chk_race_n else None,
        "checker_div_pr": round((div_err / max(1, div_n)) * 500.0, 4) if div_n else None,
        "checker_aln_pr": round((aln_err / max(1, aln_n)) * 500.0, 4) if aln_n else None,
        "cube_pr": round((cub_err / max(1, cub_n)) * 500.0, 4) if cub_n else None,
        "double_pr": round((dbl_err / max(1, dbl_n)) * 500.0, 4) if dbl_n else None,
        "take_pr": round((tak_err / max(1, tak_n)) * 500.0, 4) if tak_n else None,
        "owned_cube_pr": round((owned_err / max(1, owned_n)) * 500.0, 4) if owned_n else None,
        "blunders": int(chk_bl + dbl_bl + tak_bl),
        "n_decisions": int(tot_n),
        "cube_errors": dict(cube_errs_detail),
        "max_outcome_sum_err": round(float(max_outcome_sum_err), 7),
        "elapsed_s": round(elapsed, 3),
    }
