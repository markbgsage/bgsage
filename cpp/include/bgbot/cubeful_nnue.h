// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// Payoff-Conditioned Distributional & Option Value Network (PC-DOVN / .pcfn):
//   - 18-D Universal Payoff-Algebra state descriptor psi(c, owner, rules/MET)
//   - Pre-folded TLS-cached Score-FiLM outcome logit tilt
//   - Smooth specialist routing modes (HARD_20H, MARGIN_BLEND_20H, SOFT_EXPERTS_NH)
//   - Zero-loop O(1) board volatility & option-basis projection from NNUE (h0, globals)
//   - 16-unit (2 AVX2 __m256 register) Precompiled Option-Spline readout (~6 ns/branch)
#pragma once

#include "bgbot/board.h"
#include "bgbot/cube.h"
#include "bgbot/cube_vig_ridge.h"
#include "bgbot/match_equity.h"
#include "bgbot/strategy.h"

#if (defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))) || (defined(_MSC_VER) && defined(_M_X64))
#include <immintrin.h>
#define BGBOT_PCFN_AVX2 1
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bgbot {

enum class PcRoutingMode : uint32_t {
    Hard20H = 0,
    MarginBlend20H = 1,
    SoftExpertsNH = 2,
};

struct PcfnHeader {
    uint32_t magic = 0;            // "PCFN" = 0x4E464350
    uint32_t version = 1;
    uint32_t routing_mode = 0;     // PcRoutingMode
    uint32_t flags = 0;            // bit 0: has_score_film, bit 1: canonical_1ply_checker, bit 2: has_race_spline
    uint32_t cont_stem_pairs = 160;
    uint32_t cont_globals = 44;
    uint32_t race_stem_pairs = 64;
    uint32_t race_globals = 6;
    uint32_t n_contact_heads = 20;
    uint32_t psi_dim = 18;
    uint32_t spline_k = 16;        // Fixed 16 = two AVX2 __m256 registers
    uint32_t hyper_hidden = 128;
    uint32_t board_hidden = 32;
    uint32_t film_rank = 8;
    uint32_t film_hidden = 64;
    uint32_t reserved = 0;
};

namespace pcfn_detail {

constexpr uint32_t PCFN_MAGIC = 0x4E464350u; // "PCFN"
constexpr int PSI_DIM = 18;
constexpr int SPLINE_K = 16;

inline float silu_scalar(float x) {
    return x / (1.0f + std::exp(-x));
}

inline uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 12) + (h >> 4);
    return h;
}

inline uint64_t cube_context_key(uint64_t model_id, const CubeInfo& ci) {
    uint64_t h = mix64(0x517cc1b727220a95ULL, model_id);
    h = mix64(h, static_cast<uint64_t>(ci.cube_value));
    h = mix64(h, static_cast<uint64_t>(ci.owner) + 11ULL);
    h = mix64(h, (static_cast<uint64_t>(static_cast<uint32_t>(ci.match.away1)) << 32) |
                 static_cast<uint32_t>(ci.match.away2));
    uint64_t flags = (ci.match.is_crawford ? 1ULL : 0ULL) |
                     (ci.jacoby ? 2ULL : 0ULL) |
                     (ci.beaver ? 4ULL : 0ULL) |
                     (static_cast<uint64_t>(static_cast<uint32_t>(ci.max_cube_value)) << 8);
    return mix64(h, flags);
}

// Exact 18-D Universal Payoff-Algebra state descriptor psi(c, owner, rules/MET)
inline std::array<float, PSI_DIM> universal_payoff_psi(const CubeInfo& ci, bool* out_dead = nullptr) {
    const bool is_match = !ci.is_money();
    const int cv = std::max(1, ci.cube_value);
    const int cap = ci.max_cube_value;
    const bool struct_dead = (cap > 0 && cv >= cap);

    bool can_p = false, can_o = false, is_dead = true;
    float gw0 = 1.f, bw0 = 2.f, gl0 = 1.f, bl0 = 2.f;
    float dWp1 = 0.f, dLp1 = 0.f, dWo1 = 0.f, dLo1 = 0.f;
    float dWp2 = 0.f, dLo2 = 0.f;
    float rem_depth = 0.f, bev_flag = 0.f, jac_jump = 0.f;

    if (!is_match) {
        const bool jac_act = ci.jacoby && (ci.owner == CubeOwner::CENTERED) && !struct_dead;
        can_p = !struct_dead && (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER);
        can_o = !struct_dead && (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::OPPONENT);
        is_dead = !can_p && !can_o;
        gw0 = jac_act ? 0.f : 1.f;
        bw0 = jac_act ? 0.f : 2.f;
        gl0 = jac_act ? 0.f : 1.f;
        bl0 = jac_act ? 0.f : 2.f;
        dWp1 = dLp1 = can_p ? 1.f : 0.f;
        dWo1 = dLo1 = can_o ? 1.f : 0.f;
        dWp2 = (can_o && (cap == 0 || 2 * cv < cap)) ? 1.f : 0.f;
        dLo2 = (can_p && (cap == 0 || 2 * cv < cap)) ? 1.f : 0.f;
        if (!is_dead && cap == 0) {
            rem_depth = 1.0f;
        } else if (!is_dead) {
            rem_depth = std::min(4.0f, std::log2(std::max(1.0f, static_cast<float>(cap) / static_cast<float>(cv)))) * 0.25f;
        }
        bev_flag = (ci.beaver && can_p && (cap == 0 || cv <= cap / 4)) ? 1.f : 0.f;
        jac_jump = jac_act ? 1.f : 0.f;
    } else {
        const int a1 = ci.match.away1;
        const int a2 = ci.match.away2;
        const bool craw = ci.match.is_crawford;
        auto phi = [&](int pts, bool win) -> float {
            return mwc2eq(get_met_after(a1, a2, pts, win, craw), a1, a2, cv, craw);
        };
        can_p = !struct_dead && !craw &&
                (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER) && (a1 > cv);
        can_o = !struct_dead && !craw &&
                (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::OPPONENT) && (a2 > cv);
        is_dead = !can_p && !can_o;
        gw0 = std::max(0.f, phi(2 * cv, true) - 1.f);
        bw0 = std::max(0.f, phi(3 * cv, true) - 1.f);
        gl0 = std::max(0.f, -1.f - phi(2 * cv, false));
        bl0 = std::max(0.f, -1.f - phi(3 * cv, false));
        dWp1 = can_p ? std::max(0.f, phi(2 * cv, true) - 1.f) : 0.f;
        dLp1 = can_p ? std::max(0.f, -1.f - phi(2 * cv, false)) : 0.f;
        dWo1 = can_o ? std::max(0.f, -1.f - phi(2 * cv, false)) : 0.f;
        dLo1 = can_o ? std::max(0.f, phi(2 * cv, true) - 1.f) : 0.f;
        dLo2 = (can_p && a2 > 2 * cv) ? std::max(0.f, -1.f - phi(4 * cv, false) - dLp1) : 0.f;
        dWp2 = (can_o && a1 > 2 * cv) ? std::max(0.f, phi(4 * cv, true) - 1.f - dLo1) : 0.f;
        const int max_need = std::max(can_p ? a1 : 0, can_o ? a2 : 0);
        rem_depth = is_dead ? 0.f
            : std::min(4.0f, std::ceil(std::log2(std::max(1.0f, static_cast<float>(max_need) / static_cast<float>(cv))))) * 0.25f;
    }

    if (out_dead) *out_dead = is_dead;
    const float tau_p = can_p ? (dLp1 / std::max(1e-4f, dWp1 + dLp1)) : 0.5f;
    return {
        (ci.owner == CubeOwner::CENTERED && !is_dead) ? 1.f : 0.f,
        (ci.owner == CubeOwner::PLAYER   && !is_dead) ? 1.f : 0.f,
        (ci.owner == CubeOwner::OPPONENT && !is_dead) ? 1.f : 0.f,
        is_match ? 1.f : 0.f,
        gw0, bw0, gl0, bl0,
        dWp1, dLp1, dWo1, dLo1,
        dWp2, dLo2,
        rem_depth, bev_flag, jac_jump,
        tau_p
    };
}

inline bool has_nonstandard_incentives(const std::array<float, PSI_DIM>& psi) {
    // True strictly in match play (psi[3] > 0.5f) where score asymmetry tilts outcome trade-offs
    return psi[3] > 0.5f;
}

inline ridge_detail::EquityBounds exact_rule_bounds(
    const ridge_detail::OutcomeLimits& limits, const CubeInfo& ci, float cl)
{
    if (ci.is_money()) {
        if (ci.jacoby_active() && !cube_is_dead(ci)) return {-1.f, 1.f};
        const float l0 = -limits.max_loss, h0 = limits.max_win;
        const float anc = std::clamp(cl, l0, h0);
        const float lo = (!cube_is_dead(ci) && ci.owner == CubeOwner::PLAYER) ? anc : l0;
        const float hi = (!cube_is_dead(ci) && ci.owner == CubeOwner::OPPONENT) ? anc : h0;
        return {lo, hi};
    }
    const int a1 = ci.match.away1, a2 = ci.match.away2, cv = ci.cube_value;
    const bool craw = ci.match.is_crawford;
    auto pay = [&](int signed_mult) -> float {
        const int pts = cv * std::abs(signed_mult);
        return mwc2eq(get_met_after(a1, a2, pts, signed_mult > 0, craw), a1, a2, cv, craw);
    };
    const float l0 = pay(-static_cast<int>(limits.max_loss));
    const float h0 = pay(static_cast<int>(limits.max_win));
    const float anc = std::clamp(cl, l0, h0);
    const bool can_p = !cube_is_dead(ci) && can_double_match(a1, a2, cv, ci.owner, craw);
    const bool can_o = !cube_is_dead(ci) && can_double_match(a2, a1, cv, flip_owner(ci.owner), craw);
    if (!can_p && !can_o) return {anc, anc};
    const float lo = (ci.owner == CubeOwner::PLAYER) ? anc : l0;
    const float hi = (ci.owner == CubeOwner::OPPONENT) ? anc : h0;
    return {lo, hi};
}

inline CubeDecision combine_nd_take(float nd, float take, const CubeInfo& ci) {
    CubeDecision cd{};
    cd.equity_nd = nd;
    const bool legal = can_double(ci);
    if (ci.is_money()) {
        cd.equity_dp = 1.0f;
        const float dt_ord = 2.0f * take;
        if (can_beaver(ci) && take < 0.0f) {
            cd.is_beaver = true;
            cd.equity_dt = 4.0f * take;
        } else {
            cd.is_beaver = false;
            cd.equity_dt = dt_ord;
        }
        const float offer = std::min(1.0f, cd.equity_dt);
        cd.should_double = legal && (offer > nd);
        cd.should_take = !legal || (cd.equity_dt <= 1.0f);
        cd.optimal_equity = cd.should_double ? offer : nd;
        return cd;
    }
    const int a1 = ci.match.away1, a2 = ci.match.away2, cv = ci.cube_value;
    const bool craw = ci.match.is_crawford;
    cd.equity_dp = 1.0f;
    cd.is_beaver = false;
    const float take_mwc = eq2mwc(take, a1, a2, 2 * cv, craw);
    cd.equity_dt = mwc2eq(take_mwc, a1, a2, cv, craw);
    const float offer = std::min(1.0f, cd.equity_dt);
    cd.should_double = legal && (offer > nd);
    cd.should_take = !legal || (cd.equity_dt <= 1.0f);
    cd.optimal_equity = cd.should_double ? offer : nd;
    return cd;
}

inline float award_equity_norm(int signed_award, const CubeInfo& ci) {
    if (ci.is_money()) {
        if (ci.jacoby_active() && !cube_is_dead(ci))
            return signed_award > 0 ? 1.0f : -1.0f;
        return static_cast<float>(signed_award);
    }
    const int pts = ci.cube_value * std::abs(signed_award);
    const float mwc = get_met_after(ci.match.away1, ci.match.away2, pts,
                                    signed_award > 0, ci.match.is_crawford);
    return mwc2eq(mwc, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
}

#if defined(BGBOT_PCFN_AVX2)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}
#endif

} // namespace pcfn_detail

struct CompiledOptionSpline16 {
    alignas(32) float w_s[6][16];  // 6 branch scalars -> 16 ReLU kinks (2 YMM regs each)
    alignas(32) float b_q[16];     // Score/rule strike thresholds
    alignas(32) float g_b[16];     // Board volatility FiLM gate: 1 + 0.5*tanh(.)
    alignas(32) float v_out[16];   // Output readout slopes
    float c0 = 0.0f;
};

struct CompiledCubeContext {
    uint64_t key = 0;
    bool is_dead = false;
    CompiledOptionSpline16 contact;
    CompiledOptionSpline16 race;
};

struct CompiledScoreFiLM {
    uint64_t key = 0;
    bool active = false;
    int d_cont = 0;
    alignas(32) std::array<float, 8> b_tilt{};
    std::vector<float> w_tilt_T8; // [d_cont, 8] column-major for 1-YMM FMA sweep
};

class PcDovnModel {
public:
    PcDovnModel() : model_id_(next_id_.fetch_add(1, std::memory_order_relaxed)) {}

    void load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open PCFN file: " + path);
        f.read(reinterpret_cast<char*>(&hdr_), sizeof(PcfnHeader));
        if (!f || hdr_.magic != pcfn_detail::PCFN_MAGIC || hdr_.version != 1) {
            throw std::runtime_error("Invalid PCFN header in: " + path);
        }
        if (hdr_.psi_dim != pcfn_detail::PSI_DIM || hdr_.spline_k != pcfn_detail::SPLINE_K) {
            throw std::runtime_error("Unsupported PCFN psi_dim/spline_k in: " + path);
        }
        if ((hdr_.board_hidden % 8) != 0 || hdr_.board_hidden > 64) {
            throw std::runtime_error("PCFN board_hidden must be multiple of 8 <= 64");
        }

        d_cont_ = static_cast<int>(hdr_.cont_stem_pairs + hdr_.cont_globals);
        d_race_ = static_cast<int>(hdr_.race_stem_pairs + hdr_.race_globals);
        const int hb = static_cast<int>(hdr_.board_hidden);
        const int hh = static_cast<int>(hdr_.hyper_hidden);

        auto read_vec = [&](std::vector<float>& v, size_t n) {
            v.resize(n);
            if (n > 0) f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
        };

        // 1. Optional Soft-Expert Gate (if routing_mode == SoftExpertsNH)
        if (routing_mode() == PcRoutingMode::SoftExpertsNH) {
            const int nh = static_cast<int>(hdr_.n_contact_heads);
            read_vec(w_soft_gate_T_, static_cast<size_t>(d_cont_) * nh);
            read_vec(b_soft_gate_, nh);
        } else {
            w_soft_gate_T_.clear();
            b_soft_gate_.clear();
        }

        // 2. Optional Pre-Folded Score-FiLM Outcome Adapter (if flags & 1)
        if (has_score_film_weights()) {
            const int fh = static_cast<int>(hdr_.film_hidden);
            const int fr = static_cast<int>(hdr_.film_rank);
            read_vec(film_w1_, static_cast<size_t>(pcfn_detail::PSI_DIM) * fh);
            read_vec(film_b1_, fh);
            read_vec(film_w2_, static_cast<size_t>(fh) * fr);
            read_vec(film_b2_, fr);
            read_vec(film_u_cont_, static_cast<size_t>(fr) * d_cont_ * 6);
            read_vec(film_ub_cont_, static_cast<size_t>(fr) * 6);
        }

        // 3. Contact Board Basis Projector (pre-folded standardization: x_c[d_cont] -> z[hb] -> u_B[16] + v8[8])
        read_vec(cb_w1_T_, static_cast<size_t>(d_cont_) * hb);
        read_vec(cb_b1_, hb);
        read_vec(cb_w_ub_T_, static_cast<size_t>(hb) * 16);
        read_vec(cb_b_ub_, 16);
        read_vec(cb_w_v8_T_, static_cast<size_t>(hb) * 8);
        read_vec(cb_b_v8_, 8);

        // 4. Pure-Race Board Basis Projector (x_r[d_race] -> z_r[16] -> u_B[16])
        if (has_race_spline()) {
            read_vec(rb_w1_T_, static_cast<size_t>(d_race_) * 16);
            read_vec(rb_b1_, 16);
            read_vec(rb_w_ub_T_, 16 * 16);
            read_vec(rb_b_ub_, 16);
        }

        // 5. Context HyperNetwork H(psi[18]) -> 128 -> 128 -> 145 (contact) [+ 145 (race)]
        read_vec(hyp_w1_, static_cast<size_t>(pcfn_detail::PSI_DIM) * hh);
        read_vec(hyp_b1_, hh);
        read_vec(hyp_w2_, static_cast<size_t>(hh) * hh);
        read_vec(hyp_b2_, hh);
        read_vec(hyp_w_cont_, static_cast<size_t>(hh) * 145);
        read_vec(hyp_b_cont_, 145);
        if (has_race_spline()) {
            read_vec(hyp_w_race_, static_cast<size_t>(hh) * 145);
            read_vec(hyp_b_race_, 145);
        }

        if (!f) throw std::runtime_error("Truncated PCFN file: " + path);
        model_id_ = next_id_.fetch_add(1, std::memory_order_relaxed);
    }

    uint64_t model_id() const { return model_id_; }
    const PcfnHeader& header() const { return hdr_; }
    PcRoutingMode routing_mode() const { return static_cast<PcRoutingMode>(hdr_.routing_mode); }
    bool has_score_film_weights() const { return (hdr_.flags & 1u) != 0; }
    bool default_canonical_1ply_checker() const { return (hdr_.flags & 2u) != 0; }
    bool has_race_spline() const { return (hdr_.flags & 4u) != 0; }
    int d_cont() const { return d_cont_; }
    int d_race() const { return d_race_; }

    // Compute Soft-Expert top-2 gating weights (or full N-way) from (h0, g44)
    inline void compute_soft_expert_weights(
        const float* __restrict h0, const float* __restrict g44,
        float* __restrict weights_out) const
    {
        const int nh = static_cast<int>(hdr_.n_contact_heads);
        const int sc = static_cast<int>(hdr_.cont_stem_pairs);
        const int gc = static_cast<int>(hdr_.cont_globals);
        float logits[32];
        for (int h = 0; h < nh; ++h) logits[h] = b_soft_gate_[h];
        for (int i = 0; i < sc; ++i) {
            const float x = h0[i];
            const float* w = w_soft_gate_T_.data() + i * nh;
            for (int h = 0; h < nh; ++h) logits[h] += x * w[h];
        }
        for (int i = 0; i < gc; ++i) {
            const float x = g44[i];
            const float* w = w_soft_gate_T_.data() + (sc + i) * nh;
            for (int h = 0; h < nh; ++h) logits[h] += x * w[h];
        }
        float mx = logits[0];
        for (int h = 1; h < nh; ++h) if (logits[h] > mx) mx = logits[h];
        float sum = 0.f;
        for (int h = 0; h < nh; ++h) {
            weights_out[h] = std::exp(logits[h] - mx);
            sum += weights_out[h];
        }
        const float inv = 1.0f / std::max(sum, 1e-12f);
        for (int h = 0; h < nh; ++h) weights_out[h] *= inv;
    }

    // Retrieve TLS-cached pre-folded Score-FiLM weights for mover's CubeInfo
    const CompiledScoreFiLM& get_compiled_score_film(const CubeInfo& mover_ci) const {
        static constexpr int N_SLOTS = 16;
        static thread_local std::array<CompiledScoreFiLM, N_SLOTS> cache;
        const uint64_t key = pcfn_detail::cube_context_key(model_id_, mover_ci);
        auto& slot = cache[static_cast<size_t>(key) & (N_SLOTS - 1)];
        if (slot.key == key) return slot;

        slot.key = key;
        slot.d_cont = d_cont_;
        if (!has_score_film_weights()) {
            slot.active = false;
            return slot;
        }
        const auto psi = pcfn_detail::universal_payoff_psi(mover_ci);
        if (!pcfn_detail::has_nonstandard_incentives(psi)) {
            slot.active = false;
            return slot;
        }

        const int fh = static_cast<int>(hdr_.film_hidden);
        const int fr = static_cast<int>(hdr_.film_rank);
        float h1[128];
        for (int j = 0; j < fh; ++j) {
            float acc = film_b1_[j];
            for (int i = 0; i < pcfn_detail::PSI_DIM; ++i)
                acc += psi[i] * film_w1_[i * fh + j];
            h1[j] = pcfn_detail::silu_scalar(acc);
        }
        float eta[32];
        float norm_eta = 0.f;
        for (int r = 0; r < fr; ++r) {
            float acc = film_b2_[r];
            for (int j = 0; j < fh; ++j)
                acc += h1[j] * film_w2_[j * fr + r];
            eta[r] = 0.5f * std::tanh(acc);
            norm_eta += std::abs(eta[r]);
        }
        if (norm_eta < 1e-6f) {
            slot.active = false;
            return slot;
        }

        slot.active = true;
        slot.b_tilt.fill(0.f);
        for (int r = 0; r < fr; ++r) {
            for (int o = 0; o < 6; ++o)
                slot.b_tilt[o] += eta[r] * film_ub_cont_[r * 6 + o];
        }
        slot.w_tilt_T8.assign(static_cast<size_t>(d_cont_) * 8, 0.f);
        for (int r = 0; r < fr; ++r) {
            const float er = eta[r];
            const float* ur = film_u_cont_.data() + static_cast<size_t>(r) * d_cont_ * 6;
            for (int d = 0; d < d_cont_; ++d) {
                float* dst = slot.w_tilt_T8.data() + d * 8;
                const float* src = ur + d * 6;
                for (int o = 0; o < 6; ++o) dst[o] += er * src[o];
            }
        }
        return slot;
    }

    // Apply Score-FiLM log-odds tilt to cumulative 5-probs [W, GW, BW, GL, BL] (~10 ns AVX2)
    inline void apply_score_film_tilt(
        std::array<float, NUM_OUTPUTS>& probs,
        const float* __restrict h0,
        const float* __restrict g44,
        const CompiledScoreFiLM& film) const
    {
        if (!film.active) return;
        const int sc = static_cast<int>(hdr_.cont_stem_pairs);
        const int gc = static_cast<int>(hdr_.cont_globals);
        alignas(32) float dlog[8];
#if defined(BGBOT_PCFN_AVX2)
        __m256 acc0 = _mm256_load_ps(film.b_tilt.data());
        __m256 acc1 = _mm256_setzero_ps();
        const float* wt = film.w_tilt_T8.data();
        int i = 0;
        for (; i + 1 < sc; i += 2) {
            acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + i),     _mm256_loadu_ps(wt + i * 8), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + i + 1), _mm256_loadu_ps(wt + (i + 1) * 8), acc1);
        }
        for (; i < sc; ++i) {
            acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(h0 + i), _mm256_loadu_ps(wt + i * 8), acc0);
        }
        const float* wtg = wt + sc * 8;
        for (int g = 0; g < gc; ++g) {
            acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(g44 + g), _mm256_loadu_ps(wtg + g * 8), acc0);
        }
        _mm256_store_ps(dlog, _mm256_add_ps(acc0, acc1));
#else
        for (int o = 0; o < 6; ++o) dlog[o] = film.b_tilt[o];
        for (int i = 0; i < sc; ++i) {
            const float* w = film.w_tilt_T8.data() + i * 8;
            for (int o = 0; o < 6; ++o) dlog[o] += h0[i] * w[o];
        }
        for (int g = 0; g < gc; ++g) {
            const float* w = film.w_tilt_T8.data() + (sc + g) * 8;
            for (int o = 0; o < 6; ++o) dlog[o] += g44[g] * w[o];
        }
#endif
        // Exclusive 6-way probs matching HybridNNUENet: [Bw, Gw_only, Sw, Sl, Gl_only, Bl]
        float q[6] = {
            std::max(0.f, probs[2]),
            std::max(0.f, probs[1] - probs[2]),
            std::max(0.f, probs[0] - probs[1]),
            std::max(0.f, (1.0f - probs[0]) - probs[3]),
            std::max(0.f, probs[3] - probs[4]),
            std::max(0.f, probs[4])
        };
        float sum = 0.f;
        for (int o = 0; o < 6; ++o) {
            const float tilt = std::clamp(dlog[o], -2.5f, 2.5f);
            q[o] *= std::exp(tilt);
            sum += q[o];
        }
        if (sum <= 1e-12f) return;
        const float inv = 1.0f / sum;
        const float q0 = q[0] * inv, q1 = q[1] * inv, q2 = q[2] * inv;
        const float q4 = q[4] * inv, q5 = q[5] * inv;
        probs = {q0 + q1 + q2, q0 + q1, q0, q4 + q5, q5};
    }

    // Fast AVX2 Contact Board Basis: (h0[S_c], g44[44]) -> u_B[16] (+ optional v8[8]) (~18 ns)
    inline void compute_u_board_contact(
        const float* __restrict h0,
        const float* __restrict g44,
        float* __restrict u_B_out,
        float* __restrict v8_out = nullptr) const
    {
        const int sc = static_cast<int>(hdr_.cont_stem_pairs);
        const int gc = static_cast<int>(hdr_.cont_globals);
        const int hb = static_cast<int>(hdr_.board_hidden);
        alignas(32) float z[64];

#if defined(BGBOT_PCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        if (hb == 32) {
            __m256 a0 = _mm256_loadu_ps(cb_b1_.data());
            __m256 a1 = _mm256_loadu_ps(cb_b1_.data() + 8);
            __m256 a2 = _mm256_loadu_ps(cb_b1_.data() + 16);
            __m256 a3 = _mm256_loadu_ps(cb_b1_.data() + 24);
            __m256 b0 = zero, b1 = zero, b2 = zero, b3 = zero;
            const float* w1 = cb_w1_T_.data();
            int i = 0;
            for (; i + 1 < sc; i += 2) {
                const __m256 x0 = _mm256_broadcast_ss(h0 + i);
                const __m256 x1 = _mm256_broadcast_ss(h0 + i + 1);
                const float* p0 = w1 + i * 32;
                const float* p1 = p0 + 32;
                a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0),      a0);
                a1 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 8),  a1);
                a2 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 16), a2);
                a3 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 24), a3);
                b0 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1),      b0);
                b1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1 + 8),  b1);
                b2 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1 + 16), b2);
                b3 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1 + 24), b3);
            }
            for (; i < sc; ++i) {
                const __m256 x0 = _mm256_broadcast_ss(h0 + i);
                const float* p0 = w1 + i * 32;
                a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0),      a0);
                a1 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 8),  a1);
                a2 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 16), a2);
                a3 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 24), a3);
            }
            const float* wg = w1 + sc * 32;
            int g = 0;
            for (; g + 1 < gc; g += 2) {
                const __m256 x0 = _mm256_broadcast_ss(g44 + g);
                const __m256 x1 = _mm256_broadcast_ss(g44 + g + 1);
                const float* p0 = wg + g * 32;
                const float* p1 = p0 + 32;
                a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0),      a0);
                a1 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 8),  a1);
                a2 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 16), a2);
                a3 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 24), a3);
                b0 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1),      b0);
                b1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1 + 8),  b1);
                b2 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1 + 16), b2);
                b3 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(p1 + 24), b3);
            }
            for (; g < gc; ++g) {
                const __m256 x0 = _mm256_broadcast_ss(g44 + g);
                const float* p0 = wg + g * 32;
                a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0),      a0);
                a1 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 8),  a1);
                a2 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 16), a2);
                a3 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(p0 + 24), a3);
            }
            _mm256_store_ps(z,      _mm256_max_ps(_mm256_add_ps(a0, b0), zero));
            _mm256_store_ps(z + 8,  _mm256_max_ps(_mm256_add_ps(a1, b1), zero));
            _mm256_store_ps(z + 16, _mm256_max_ps(_mm256_add_ps(a2, b2), zero));
            _mm256_store_ps(z + 24, _mm256_max_ps(_mm256_add_ps(a3, b3), zero));

            __m256 u0 = _mm256_loadu_ps(cb_b_ub_.data());
            __m256 u1 = _mm256_loadu_ps(cb_b_ub_.data() + 8);
            const float* wu = cb_w_ub_T_.data();
            for (int k = 0; k < 32; ++k) {
                const __m256 zk = _mm256_broadcast_ss(z + k);
                u0 = _mm256_fmadd_ps(zk, _mm256_loadu_ps(wu + k * 16),     u0);
                u1 = _mm256_fmadd_ps(zk, _mm256_loadu_ps(wu + k * 16 + 8), u1);
            }
            _mm256_storeu_ps(u_B_out,     u0);
            _mm256_storeu_ps(u_B_out + 8, u1);

            if (v8_out) {
                __m256 v0 = _mm256_loadu_ps(cb_b_v8_.data());
                const float* wv = cb_w_v8_T_.data();
                for (int k = 0; k < 32; ++k) {
                    v0 = _mm256_fmadd_ps(_mm256_broadcast_ss(z + k), _mm256_loadu_ps(wv + k * 8), v0);
                }
                _mm256_storeu_ps(v8_out, v0);
            }
            return;
        }
#endif
        for (int j = 0; j < hb; ++j) z[j] = cb_b1_[j];
        for (int i = 0; i < sc; ++i) {
            const float x = h0[i];
            const float* w = cb_w1_T_.data() + i * hb;
            for (int j = 0; j < hb; ++j) z[j] += x * w[j];
        }
        for (int g = 0; g < gc; ++g) {
            const float x = g44[g];
            const float* w = cb_w1_T_.data() + (sc + g) * hb;
            for (int j = 0; j < hb; ++j) z[j] += x * w[j];
        }
        for (int j = 0; j < hb; ++j) z[j] = std::max(0.f, z[j]);
        for (int k = 0; k < 16; ++k) u_B_out[k] = cb_b_ub_[k];
        for (int j = 0; j < hb; ++j) {
            const float* wu = cb_w_ub_T_.data() + j * 16;
            for (int k = 0; k < 16; ++k) u_B_out[k] += z[j] * wu[k];
        }
        if (v8_out) {
            for (int k = 0; k < 8; ++k) v8_out[k] = cb_b_v8_[k];
            for (int j = 0; j < hb; ++j) {
                const float* wv = cb_w_v8_T_.data() + j * 8;
                for (int k = 0; k < 8; ++k) v8_out[k] += z[j] * wv[k];
            }
        }
    }

    // Fast AVX2 Pure-Race Board Basis: (h0_r[S_r], race6[6]) -> u_B[16] (~6 ns)
    inline void compute_u_board_race(
        const float* __restrict h0_r,
        const float* __restrict race6,
        float* __restrict u_B_out) const
    {
        if (!has_race_spline()) {
            std::memset(u_B_out, 0, 16 * sizeof(float));
            return;
        }
        const int sr = static_cast<int>(hdr_.race_stem_pairs);
        const int gr = static_cast<int>(hdr_.race_globals);
        alignas(32) float z[16];
#if defined(BGBOT_PCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        __m256 a0 = _mm256_loadu_ps(rb_b1_.data());
        __m256 a1 = _mm256_loadu_ps(rb_b1_.data() + 8);
        const float* w1 = rb_w1_T_.data();
        for (int i = 0; i < sr; ++i) {
            const __m256 x = _mm256_broadcast_ss(h0_r + i);
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w1 + i * 16),     a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(w1 + i * 16 + 8), a1);
        }
        const float* wg = w1 + sr * 16;
        for (int g = 0; g < gr; ++g) {
            const __m256 x = _mm256_broadcast_ss(race6 + g);
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wg + g * 16),     a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wg + g * 16 + 8), a1);
        }
        _mm256_store_ps(z,     _mm256_max_ps(a0, zero));
        _mm256_store_ps(z + 8, _mm256_max_ps(a1, zero));

        __m256 u0 = _mm256_loadu_ps(rb_b_ub_.data());
        __m256 u1 = _mm256_loadu_ps(rb_b_ub_.data() + 8);
        const float* wu = rb_w_ub_T_.data();
        for (int k = 0; k < 16; ++k) {
            const __m256 zk = _mm256_broadcast_ss(z + k);
            u0 = _mm256_fmadd_ps(zk, _mm256_loadu_ps(wu + k * 16),     u0);
            u1 = _mm256_fmadd_ps(zk, _mm256_loadu_ps(wu + k * 16 + 8), u1);
        }
        _mm256_storeu_ps(u_B_out,     u0);
        _mm256_storeu_ps(u_B_out + 8, u1);
#else
        for (int j = 0; j < 16; ++j) z[j] = rb_b1_[j];
        for (int i = 0; i < sr; ++i) {
            const float* w = rb_w1_T_.data() + i * 16;
            for (int j = 0; j < 16; ++j) z[j] += h0_r[i] * w[j];
        }
        for (int g = 0; g < gr; ++g) {
            const float* w = rb_w1_T_.data() + (sr + g) * 16;
            for (int j = 0; j < 16; ++j) z[j] += race6[g] * w[j];
        }
        for (int j = 0; j < 16; ++j) z[j] = std::max(0.f, z[j]);
        for (int k = 0; k < 16; ++k) u_B_out[k] = rb_b_ub_[k];
        for (int j = 0; j < 16; ++j) {
            const float* wu = rb_w_ub_T_.data() + j * 16;
            for (int k = 0; k < 16; ++k) u_B_out[k] += z[j] * wu[k];
        }
#endif
    }

    // Retrieve L1 TLS-cached Precompiled Option-Spline for CubeInfo (~1.5 ns hit; ~180 ns miss)
    const CompiledCubeContext& get_compiled_cube_context(const CubeInfo& ci) const {
        static constexpr int N_SLOTS = 64;
        static thread_local std::array<CompiledCubeContext, N_SLOTS> cache;
        const uint64_t key = pcfn_detail::cube_context_key(model_id_, ci);
        auto& slot = cache[static_cast<size_t>(key) & (N_SLOTS - 1)];
        if (slot.key == key) return slot;

        slot.key = key;
        bool is_dead = false;
        const auto psi = pcfn_detail::universal_payoff_psi(ci, &is_dead);
        slot.is_dead = is_dead;
        if (is_dead) return slot;

        const int hh = static_cast<int>(hdr_.hyper_hidden);
        float h1[256], h2[256];
        for (int j = 0; j < hh; ++j) {
            float acc = hyp_b1_[j];
            for (int i = 0; i < pcfn_detail::PSI_DIM; ++i)
                acc += psi[i] * hyp_w1_[i * hh + j];
            h1[j] = pcfn_detail::silu_scalar(acc);
        }
        for (int j = 0; j < hh; ++j) {
            float acc = hyp_b2_[j];
            for (int i = 0; i < hh; ++i)
                acc += h1[i] * hyp_w2_[i * hh + j];
            h2[j] = pcfn_detail::silu_scalar(acc);
        }

        auto unpack_spline = [&](const std::vector<float>& w_out,
                                 const std::vector<float>& b_out,
                                 CompiledOptionSpline16& sp) {
            float raw[145];
            for (int o = 0; o < 145; ++o) {
                float acc = b_out[o];
                for (int i = 0; i < hh; ++i) acc += h2[i] * w_out[i * 145 + o];
                raw[o] = acc;
            }
            for (int s = 0; s < 6; ++s)
                std::memcpy(sp.w_s[s], raw + s * 16, 16 * sizeof(float));
            std::memcpy(sp.b_q, raw + 96, 16 * sizeof(float));
            for (int k = 0; k < 16; ++k)
                sp.g_b[k] = 1.0f + 0.5f * std::tanh(raw[112 + k]);
            std::memcpy(sp.v_out, raw + 128, 16 * sizeof(float));
            sp.c0 = raw[144];
        };

        unpack_spline(hyp_w_cont_, hyp_b_cont_, slot.contact);
        if (has_race_spline()) {
            unpack_spline(hyp_w_race_, hyp_b_race_, slot.race);
        } else {
            slot.race = slot.contact;
        }
        return slot;
    }

    // 2-YMM AVX2 Option-Spline evaluation for a single cube branch (~6 ns!)
    inline float evaluate_branch(
        const std::array<float, NUM_OUTPUTS>& p_bounded,
        const ridge_detail::OutcomeLimits& limits,
        bool race, int roller_pips, int other_pips,
        const float* __restrict u_B,
        const CubeInfo& ci,
        float* out_cl = nullptr,
        float* out_life = nullptr) const
    {
        float cl = cube_vig_cubeless(p_bounded, ci);
        const auto bounds = pcfn_detail::exact_rule_bounds(limits, ci, cl);
        if (!ci.is_money()) cl = std::clamp(cl, bounds.low, bounds.high);
        if (out_cl) *out_cl = cl;

        if (bounds.high - bounds.low <= 1e-6f) {
            if (out_life) *out_life = 0.f;
            return bounds.low;
        }

        const auto& ctx = get_compiled_cube_context(ci);
        if (ctx.is_dead) {
            if (out_life) *out_life = 0.f;
            return bounds.apply(cl);
        }

        const float life_u = cube_efficiency(p_bounded, race, roller_pips, other_pips, CubeVigModel::Janowski, false);
        const float life_m = ridge_detail::reference_cube_life(race, roller_pips, other_pips);
        if (out_life) *out_life = ci.is_money() ? life_u : life_m;

        const auto rev = invert_probs(p_bounded);
        float dead = cl, live = cl, jan = cl, nxt = cl, base = cl;

        if (ci.is_money()) {
            const bool jac_act = ci.jacoby_active();
            dead = jac_act ? (2.0f * p_bounded[0] - 1.0f) : cl;
            live = cl2cf_money(p_bounded, ci.owner, 1.0f, jac_act);
            jan = bounds.apply(dead + life_u * (live - dead));
            CubeInfo opp_ci = ci;
            opp_ci.owner = flip_owner(ci.owner);
            nxt = bounds.apply(-cube_decision_1ply(rev, opp_ci, life_u).optimal_equity);
            base = jan;
        } else {
            const int a1 = ci.match.away1, a2 = ci.match.away2, cv = ci.cube_value;
            const bool craw = ci.match.is_crawford;
            dead = cl;
            live = mwc2eq(cl2cf_match(p_bounded, ci, 1.0f), a1, a2, cv, craw);
            jan = bounds.apply(mwc2eq(cl2cf_match(p_bounded, ci, life_m), a1, a2, cv, craw));
            CubeInfo opp_ci = flip_cube_perspective(ci);
            const float nxt_m = -cube_decision_1ply(rev, opp_ci, life_m).optimal_equity;
            const float jan_u = cl2cf_money(p_bounded, ci.owner, life_m, ci.owner == CubeOwner::CENTERED);
            nxt = bounds.apply(jan + (nxt_m - jan_u));
            base = nxt;
        }

        const float s6[6] = {
            cl,
            p_bounded[0] - 0.5f,
            p_bounded[1] - p_bounded[3],
            p_bounded[1] + p_bounded[3],
            live - dead,
            nxt - jan
        };

        const CompiledOptionSpline16& sp = (race && has_race_spline()) ? ctx.race : ctx.contact;
        float delta = sp.c0;
#if defined(BGBOT_PCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        __m256 pre0 = _mm256_fmadd_ps(_mm256_loadu_ps(u_B),     _mm256_load_ps(sp.g_b),     _mm256_load_ps(sp.b_q));
        __m256 pre1 = _mm256_fmadd_ps(_mm256_loadu_ps(u_B + 8), _mm256_load_ps(sp.g_b + 8), _mm256_load_ps(sp.b_q + 8));
        for (int j = 0; j < 6; ++j) {
            const __m256 sj = _mm256_broadcast_ss(s6 + j);
            pre0 = _mm256_fmadd_ps(sj, _mm256_load_ps(sp.w_s[j]),     pre0);
            pre1 = _mm256_fmadd_ps(sj, _mm256_load_ps(sp.w_s[j] + 8), pre1);
        }
        const __m256 z0 = _mm256_max_ps(zero, pre0);
        const __m256 z1 = _mm256_max_ps(zero, pre1);
        const __m256 prod = _mm256_add_ps(_mm256_mul_ps(z0, _mm256_load_ps(sp.v_out)),
                                          _mm256_mul_ps(z1, _mm256_load_ps(sp.v_out + 8)));
        delta += pcfn_detail::hsum256_ps(prod);
#else
        for (int k = 0; k < 16; ++k) {
            float pre = u_B[k] * sp.g_b[k] + sp.b_q[k];
            for (int j = 0; j < 6; ++j) pre += s6[j] * sp.w_s[j][k];
            if (pre > 0.f) delta += pre * sp.v_out[k];
        }
#endif
        return bounds.apply(base + delta);
    }

    // Complete pre-roll CubeDecision + FittedCubeVig evaluation on `board` (roller's POV)
    inline FittedCubeVig evaluate_cube_vig(
        const Board& board,
        const std::array<float, NUM_OUTPUTS>& raw_roller_probs,
        const CubeInfo& cube,
        bool need_take,
        const float* __restrict u_B,
        ridge_detail::BoardFacts& facts) const
    {
        FittedCubeVig fit{};
        const GameResult over = check_game_over(board);
        fit.exact_outcome = static_cast<int>(over);
        if (!fit.exact_outcome) {
            fit.exact_outcome = ridge_detail::certain_next_award(board, player_borne_off(board));
        }

        CubeInfo taken = cube;
        taken.cube_value = 2 * cube.cube_value;
        taken.owner = CubeOwner::OPPONENT;

        if (fit.exact_outcome != 0) {
            const int award = fit.exact_outcome;
            fit.cubeless = pcfn_detail::award_equity_norm(award, cube);
            fit.take = pcfn_detail::award_equity_norm(award, taken);
            const float nd = (cube.is_money() && cube.jacoby_active() && !cube_is_dead(cube))
                           ? (award > 0 ? 1.f : -1.f) : fit.cubeless;
            if (over == GameResult::NOT_OVER) {
                fit.decision = pcfn_detail::combine_nd_take(nd, fit.take, cube);
            } else {
                fit.decision.equity_nd = fit.decision.equity_dt = fit.decision.optimal_equity = nd;
                fit.decision.equity_dp = 1.f;
                fit.decision.should_double = false;
                fit.decision.should_take = true;
            }
            return fit;
        }

        facts.race = is_race(board);
        facts.limits = ridge_detail::outcome_limits(board, facts.race);
        const auto [rp, op] = pip_counts(board);
        facts.roller_pips = rp;
        facts.other_pips = op;
        const auto p_bounded = ridge_detail::bounded_probs(raw_roller_probs, facts.limits);

        const float nd = evaluate_branch(
            p_bounded, facts.limits, facts.race, rp, op, u_B, cube, &fit.cubeless, &facts.life);
        const bool legal = need_take && can_double(cube);
        if (legal) {
            fit.take = evaluate_branch(
                p_bounded, facts.limits, facts.race, rp, op, u_B, taken, nullptr, nullptr);
            fit.decision = pcfn_detail::combine_nd_take(nd, fit.take, cube);
        } else {
            fit.take = 0.f;
            fit.decision.equity_nd = nd;
            fit.decision.equity_dt = nd;
            fit.decision.equity_dp = 1.f;
            fit.decision.should_double = false;
            fit.decision.should_take = true;
            fit.decision.optimal_equity = nd;
        }
        return fit;
    }

private:
    inline static std::atomic<uint64_t> next_id_{1};
    uint64_t model_id_ = 0;
    PcfnHeader hdr_{};
    int d_cont_ = 204;
    int d_race_ = 70;

    // Soft-expert gate
    std::vector<float> w_soft_gate_T_;
    std::vector<float> b_soft_gate_;

    // Pre-folded Score-FiLM hypernet + low-rank factors
    std::vector<float> film_w1_, film_b1_, film_w2_, film_b2_;
    std::vector<float> film_u_cont_, film_ub_cont_;

    // Board basis projectors
    std::vector<float> cb_w1_T_, cb_b1_, cb_w_ub_T_, cb_b_ub_, cb_w_v8_T_, cb_b_v8_;
    std::vector<float> rb_w1_T_, rb_b1_, rb_w_ub_T_, rb_b_ub_;

    // Context HyperNetwork
    std::vector<float> hyp_w1_, hyp_b1_, hyp_w2_, hyp_b2_;
    std::vector<float> hyp_w_cont_, hyp_b_cont_;
    std::vector<float> hyp_w_race_, hyp_b_race_;
};

} // namespace bgbot
