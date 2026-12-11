// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
//
// DirectCubefulEngine (.dcfn v3/v4): Pure-neural direct cubeful backgammon engine
// with detailed 78-way cubeful game & cube outcome analytics (CubefulOutcomes),
// optional frozen-trunk 5-way read-only cubeless probability readout (v4 flags & 2u),
// and O(1) cross-roll post-move board deduplication + fused 21-roll leaf batching.
//
// Models scalar cubeful continuation equity V(board, psi(cube, score, rules))
// directly as the fundamental ranking and cube-decision calculation across all
// evaluation levels (1P-4P, 1T-3T, Rollout) with ZERO Janowski cl2cf formulas
// and ZERO BearoffDB lookup tables at runtime.
#pragma once

#include "board.h"
#include "cube.h"
#include "cube_vig_ridge.h"
#include "dcfn_v4_unified.h"
#include "dcfn_v5_funnel.h"
#include "hybrid_nnue.h"
#include "match_equity.h"
#include "moves.h"
#include "multipy.h"
#include "pubeval.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define BGBOT_DCFN_AVX2 1
#endif

namespace bgbot {

// 14-way mutually exclusive & exhaustive cubeful game and cube outcome distribution
// measured relative to the evaluated position's current cube c_here (sum == 1.0f):
//   Wins (0..6):
//     0: win_pass_1x      (mover doubles c_here -> 2*c_here, opponent passes)
//     1: win_pass_mult    (cube turns >= 2*c_here, mover later wins by pass)
//     2: win_single_1x    (cube stays c_here, mover wins 1x single at bear-off, incl. Jacoby)
//     3: win_gammon_1x    (cube stays c_here, mover wins realized 2x gammon at bear-off)
//     4: win_bg_1x        (cube stays c_here, mover wins realized 3x backgammon at bear-off)
//     5: win_single_mult  (cube turns >= 2*c_here, mover wins single at bear-off)
//     6: win_gammon_mult  (cube turns >= 2*c_here, mover wins realized gammon/BG at bear-off)
//   Losses (7..13):
//     7: loss_pass_1x     (opponent doubles c_here -> 2*c_here, mover passes)
//     8: loss_pass_mult   (cube turns >= 2*c_here, opponent later wins by pass)
//     9: loss_single_1x   (cube stays c_here, opponent wins 1x single at bear-off, incl. Jacoby)
//    10: loss_gammon_1x   (cube stays c_here, opponent wins realized 2x gammon at bear-off)
//    11: loss_bg_1x       (cube stays c_here, opponent wins realized 3x backgammon at bear-off)
//    12: loss_single_mult (cube turns >= 2*c_here, opponent wins single at bear-off)
//    13: loss_gammon_mult (cube turns >= 2*c_here, opponent wins realized gammon/BG at bear-off)
// 78-way mutually exclusive & exhaustive cubeful game and cube-state outcome simplex
// covering settled cube tiers out to 32+ (1, 2, 4, 8, 16, 32+), final cube ownership
// (centered, player, opponent), settlement mode (pass vs bearoff), and realized
// game multiplier (single, gammon-only, backgammon) (sum(p) == 1.0f):
//
//   Tier k = 0 (settled at start_cube, 0 further accepted turns; final bearoff owner == start_owner):
//     0: win_pass_0        (player doubles start_cube -> 2*start_cube, opponent passes)
//     1: win_single_0      (bearoff single win at start_cube, incl. Jacoby)
//     2: win_gammon_0      (bearoff realized gammon-only win at start_cube)
//     3: win_bg_0          (bearoff realized backgammon win at start_cube)
//     4: loss_pass_0       (opponent doubles start_cube -> 2*start_cube, player passes)
//     5: loss_single_0     (bearoff single loss at start_cube, incl. Jacoby)
//     6: loss_gammon_0     (bearoff realized gammon-only loss at start_cube)
//     7: loss_bg_0         (bearoff realized backgammon loss at start_cube)
//
//   Escalated Tiers k in {1, 2, 3, 4, 5} (settled at start_cube * 2^k, base = 8 + (k - 1) * 14):
//     base +  0: win_pass[k]          (player owned 2^k*start_cube, redoubled to 2^(k+1), opp passed)
//     base +  1: win_single_pown[k]   (bearoff single win at 2^k*start_cube, player owns final cube)
//     base +  2: win_gammon_pown[k]   (bearoff realized gammon-only win, player owns final cube)
//     base +  3: win_bg_pown[k]       (bearoff realized backgammon win, player owns final cube)
//     base +  4: win_single_oown[k]   (bearoff single win at 2^k*start_cube, opponent owns final cube)
//     base +  5: win_gammon_oown[k]   (bearoff realized gammon-only win, opponent owns final cube)
//     base +  6: win_bg_oown[k]       (bearoff realized backgammon win, opponent owns final cube)
//     base +  7: loss_pass[k]         (opponent owned 2^k*start_cube, redoubled to 2^(k+1), player passed)
//     base +  8: loss_single_pown[k]  (bearoff single loss at 2^k*start_cube, player owns final cube)
//     base +  9: loss_gammon_pown[k]  (bearoff realized gammon-only loss, player owns final cube)
//     base + 10: loss_bg_pown[k]      (bearoff realized backgammon loss, player owns final cube)
//     base + 11: loss_single_oown[k]  (bearoff single loss at 2^k*start_cube, opponent owns final cube)
//     base + 12: loss_gammon_oown[k]  (bearoff realized gammon-only loss, opponent owns final cube)
//     base + 13: loss_bg_oown[k]      (bearoff realized backgammon loss, opponent owns final cube)
struct CubefulOutcomes {
    static constexpr int NUM_OUTCOMES = 78;
    std::array<float, NUM_OUTCOMES> p{};
    int32_t start_cube = 1;
    int8_t start_owner = 0; // 0 = centered, 1 = player, 2 = opponent

    static inline int base_cube_slot(int cv) {
        if (cv <= 1) return 0;
        if (cv <= 2) return 1;
        if (cv <= 4) return 2;
        if (cv <= 8) return 3;
        if (cv <= 16) return 4;
        return 5; // 32+
    }

    inline int abs_slot_for_tier(int k) const {
        return std::min(5, base_cube_slot(start_cube) + std::max(0, k));
    }

    float win() const {
        float s = p[0] + p[1] + p[2] + p[3];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 0; j < 7; ++j) s += p[b + j];
        }
        return s;
    }
    float loss() const {
        float s = p[4] + p[5] + p[6] + p[7];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 7; j < 14; ++j) s += p[b + j];
        }
        return s;
    }
    float win_by_pass() const {
        float s = p[0];
        for (int k = 1; k <= 5; ++k) s += p[8 + (k - 1) * 14];
        return s;
    }
    float loss_by_pass() const {
        float s = p[4];
        for (int k = 1; k <= 5; ++k) s += p[8 + (k - 1) * 14 + 7];
        return s;
    }
    float win_at_bearoff() const { return win() - win_by_pass(); }
    float loss_at_bearoff() const { return loss() - loss_by_pass(); }

    float single_win() const {
        float s = p[1];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 1] + p[b + 4];
        }
        return s;
    }
    float gammon_only_win() const {
        float s = p[2];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 2] + p[b + 5];
        }
        return s;
    }
    float bg_win() const {
        float s = p[3];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 3] + p[b + 6];
        }
        return s;
    }
    float gammon_win() const { return gammon_only_win() + bg_win(); }

    float single_loss() const {
        float s = p[5];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 8] + p[b + 11];
        }
        return s;
    }
    float gammon_only_loss() const {
        float s = p[6];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 9] + p[b + 12];
        }
        return s;
    }
    float bg_loss() const {
        float s = p[7];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            s += p[b + 10] + p[b + 13];
        }
        return s;
    }
    float gammon_loss() const { return gammon_only_loss() + bg_loss(); }

    float settled_by_pass() const { return win_by_pass() + loss_by_pass(); }
    float cube_unturned() const { return p[1] + p[2] + p[3] + p[5] + p[6] + p[7]; }
    float cube_escalated() const {
        float s = 0.0f;
        for (int i = 8; i < NUM_OUTCOMES; ++i) s += p[i];
        return s;
    }

    // Relative tier probabilities [1x, 2x, 4x, 8x, 16x, >=32x] from start_cube
    std::array<float, 6> relative_tier_probs() const {
        std::array<float, 6> r{};
        for (int j = 0; j < 8; ++j) r[0] += p[j];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            for (int j = 0; j < 14; ++j) r[k] += p[b + j];
        }
        return r;
    }

    // Exact settled absolute cube distribution across {1, 2, 4, 8, 16, 32+} (sum == 1.0f)
    std::array<float, 6> cube_probs() const {
        std::array<float, 6> c{};
        const auto rt = relative_tier_probs();
        for (int k = 0; k <= 5; ++k) c[abs_slot_for_tier(k)] += rt[k];
        return c;
    }

    // Tail survival probabilities [P(C>=1), P(C>=2), P(C>=4), P(C>=8), P(C>=16), P(C>=32)]
    std::array<float, 6> cube_at_least_probs() const {
        const auto c = cube_probs();
        std::array<float, 6> ge{};
        float run = 0.0f;
        for (int a = 5; a >= 0; --a) {
            run += c[a];
            ge[a] = run;
        }
        return ge;
    }

    // Per-cube-level {1, 2, 4, 8, 16, 32+} win/loss/pass/bearoff/owner breakdowns!
    std::array<float, 6> win_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[0] + p[1] + p[2] + p[3];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            for (int j = 0; j < 7; ++j) c[a] += p[b + j];
        }
        return c;
    }
    std::array<float, 6> loss_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[4] + p[5] + p[6] + p[7];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            for (int j = 7; j < 14; ++j) c[a] += p[b + j];
        }
        return c;
    }
    std::array<float, 6> win_pass_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[0];
        for (int k = 1; k <= 5; ++k) c[abs_slot_for_tier(k)] += p[8 + (k - 1) * 14];
        return c;
    }
    std::array<float, 6> loss_pass_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[4];
        for (int k = 1; k <= 5; ++k) c[abs_slot_for_tier(k)] += p[8 + (k - 1) * 14 + 7];
        return c;
    }
    std::array<float, 6> win_single_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[1];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 1] + p[b + 4];
        }
        return c;
    }
    std::array<float, 6> win_gammon_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[2];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 2] + p[b + 5];
        }
        return c;
    }
    std::array<float, 6> win_bg_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[3];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 3] + p[b + 6];
        }
        return c;
    }
    std::array<float, 6> loss_single_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[5];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 8] + p[b + 11];
        }
        return c;
    }
    std::array<float, 6> loss_gammon_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[6];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 9] + p[b + 12];
        }
        return c;
    }
    std::array<float, 6> loss_bg_by_cube() const {
        std::array<float, 6> c{};
        c[abs_slot_for_tier(0)] += p[7];
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 10] + p[b + 13];
        }
        return c;
    }

    // Final cube ownership across {1, 2, 4, 8, 16, 32+}
    std::array<float, 6> owner_centered_by_cube() const {
        std::array<float, 6> c{};
        if (start_owner == 0) {
            float s0 = 0.0f;
            for (int j = 0; j < 8; ++j) s0 += p[j];
            c[abs_slot_for_tier(0)] += s0;
        }
        return c;
    }
    std::array<float, 6> owner_player_by_cube() const {
        std::array<float, 6> c{};
        if (start_owner == 1) {
            float s0 = 0.0f;
            for (int j = 0; j < 8; ++j) s0 += p[j];
            c[abs_slot_for_tier(0)] += s0;
        }
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 0] + p[b + 1] + p[b + 2] + p[b + 3] + p[b + 8] + p[b + 9] + p[b + 10];
        }
        return c;
    }
    std::array<float, 6> owner_opponent_by_cube() const {
        std::array<float, 6> c{};
        if (start_owner == 2) {
            float s0 = 0.0f;
            for (int j = 0; j < 8; ++j) s0 += p[j];
            c[abs_slot_for_tier(0)] += s0;
        }
        for (int k = 1; k <= 5; ++k) {
            const int a = abs_slot_for_tier(k), b = 8 + (k - 1) * 14;
            c[a] += p[b + 7] + p[b + 4] + p[b + 5] + p[b + 6] + p[b + 11] + p[b + 12] + p[b + 13];
        }
        return c;
    }

    float final_owner_centered() const {
        float s = 0.0f;
        for (float v : owner_centered_by_cube()) s += v;
        return s;
    }
    float final_owner_player() const {
        float s = 0.0f;
        for (float v : owner_player_by_cube()) s += v;
        return s;
    }
    float final_owner_opponent() const {
        float s = 0.0f;
        for (float v : owner_opponent_by_cube()) s += v;
        return s;
    }

    float expected_final_cube() const {
        static constexpr float CUBE_VALS[6] = {1.0f, 2.0f, 4.0f, 8.0f, 16.0f, 32.0f};
        const auto c = cube_probs();
        float e = 0.0f;
        for (int a = 0; a < 6; ++a) e += CUBE_VALS[a] * c[a];
        return e;
    }
    float expected_cube_turns() const {
        const auto rt = relative_tier_probs();
        float e = 0.0f;
        for (int k = 1; k <= 5; ++k) e += static_cast<float>(k) * rt[k];
        return e;
    }

    // Backwards-compatible 14-way projection
    std::array<float, 14> to_probs14() const {
        std::array<float, 14> o14{};
        o14[0] = p[0];
        o14[2] = p[1];
        o14[3] = p[2];
        o14[4] = p[3];
        o14[7] = p[4];
        o14[9] = p[5];
        o14[10] = p[6];
        o14[11] = p[7];
        for (int k = 1; k <= 5; ++k) {
            const int b = 8 + (k - 1) * 14;
            o14[1]  += p[b + 0];
            o14[5]  += p[b + 1] + p[b + 4];
            o14[6]  += p[b + 2] + p[b + 3] + p[b + 5] + p[b + 6];
            o14[8]  += p[b + 7];
            o14[12] += p[b + 8] + p[b + 11];
            o14[13] += p[b + 9] + p[b + 10] + p[b + 12] + p[b + 13];
        }
        return o14;
    }
};

struct DirectCubeDecision {
    float equity_nd = 0.0f;
    float equity_dt = 0.0f;
    float equity_dp = 1.0f;
    float optimal_equity = 0.0f;
    bool should_double = false;
    bool should_take = true;
    bool is_beaver = false;
    CubefulOutcomes outcomes_nd{};
    CubefulOutcomes outcomes_dt{};
    CubefulOutcomes outcomes_optimal{};
    float equity_nd_se = 0.0f;
    float equity_dt_se = 0.0f;
    bool has_cubeless = false;
    std::array<float, 5> probs{};
    float cubeless_equity = 0.0f;
};

struct DirectMoveEval {
    Board board{};
    float equity = 0.0f;
    float equity_diff = 0.0f;
    CubefulOutcomes outcomes{};
    int16_t eval_ply = 1; // 1..4 = ply depth, 0 = Rollout
    float std_error = 0.0f;
    bool has_cubeless = false;
    std::array<float, 5> probs{};
    float cubeless_equity = 0.0f;
};

struct DcfnHeader {
    uint32_t magic = 0x4E464344u; // "DCFN"
    uint32_t version = 3;
    uint32_t flags = 3;           // bit0: canonical_1ply_checker, bit1: has_outcomes78
    uint32_t cont_stem_pairs = 160;
    uint32_t cont_globals = 56;
    uint32_t cont_bottleneck = 24;
    uint32_t cont_tac_dim = 24;
    uint32_t race_stem_pairs = 128;
    uint32_t race_globals = 6;
    uint32_t race_bottleneck = 32;
    uint32_t race_tac_dim = 32;
    uint32_t psi_dim = 20;
    uint32_t hyper_hidden = 128;
    uint32_t cont_kinks = 24;
    uint32_t race_kinks = 16;
    uint32_t out_classes = 78;
};
static_assert(sizeof(DcfnHeader) == 64, "DcfnHeader must be 64 bytes");

namespace dcfn_detail {

struct Roll21 { int d1; int d2; int weight; };
static constexpr Roll21 ROLLS_21[21] = {
    {1,1,1},{2,1,2},{2,2,1},{3,1,2},{3,2,2},{3,3,1},
    {4,1,2},{4,2,2},{4,3,2},{4,4,1},{5,1,2},{5,2,2},
    {5,3,2},{5,4,2},{5,5,1},{6,1,2},{6,2,2},{6,3,2},
    {6,4,2},{6,5,2},{6,6,1}
};

static constexpr int PSI_DIM = 20;
static constexpr int OUT_CLASSES = 78;
static constexpr int OUT_PADDED = 80; // 10 AVX2 YMM registers
static constexpr int RACE_EXTRA_GEOM = 8;

static constexpr int CONT_PHI_DIM = 64;
static constexpr int RACE_PHI_DIM = 48;
static constexpr int CONT_KINKS = 24;
static constexpr int RACE_KINKS = 16;

static constexpr int CONT_OUT_FEAT = CONT_PHI_DIM + CONT_KINKS; // 88
static constexpr int RACE_OUT_FEAT = RACE_PHI_DIM + RACE_KINKS; // 64

static constexpr int CONT_EQ_OUT = CONT_PHI_DIM + 1 + CONT_KINKS * CONT_PHI_DIM + CONT_KINKS + CONT_KINKS; // 1649
static constexpr int RACE_EQ_OUT = RACE_PHI_DIM + 1 + RACE_KINKS * RACE_PHI_DIM + RACE_KINKS + RACE_KINKS; // 849

static constexpr int CONT_PROB_OUT = CONT_OUT_FEAT * OUT_CLASSES + OUT_CLASSES; // 88*78 + 78 = 6942
static constexpr int RACE_PROB_OUT = RACE_OUT_FEAT * OUT_CLASSES + OUT_CLASSES; // 64*78 + 78 = 5070

static constexpr int CONT_HEAD_OUT = CONT_EQ_OUT + CONT_PROB_OUT; // 8591
static constexpr int RACE_HEAD_OUT = RACE_EQ_OUT + RACE_PROB_OUT; // 5919

inline float silu_f(float x) {
    return x / (1.0f + std::exp(-x));
}

inline uint64_t context_key(uint64_t engine_id, const CubeInfo& ci) {
    uint64_t h = engine_id ^ 0x9E3779B97F4A7C15ULL;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<uint64_t>(ci.cube_value));
    mix(static_cast<uint64_t>(ci.owner));
    mix(static_cast<uint64_t>(ci.match.away1));
    mix(static_cast<uint64_t>(ci.match.away2));
    mix(static_cast<uint64_t>(ci.match.is_crawford ? 1 : 0));
    mix(static_cast<uint64_t>(ci.jacoby ? 1 : 0));
    mix(static_cast<uint64_t>(ci.beaver ? 1 : 0));
    mix(static_cast<uint64_t>(ci.max_cube_value));
    return h ? h : 1ULL;
}

// 20-D Universal Payoff-Algebra Context Vector covering all unlimited variations
// (Jacoby on/off, beaver on/off, finite max_cube_value) and all match scores/lengths.
inline std::array<float, PSI_DIM> universal_payoff_psi20(const CubeInfo& ci, bool* out_dead = nullptr) {
    const bool is_match = !ci.is_money();
    const int cv = std::max(1, ci.cube_value);
    const int cap = ci.max_cube_value;
    const bool struct_dead = cube_is_dead(ci);

    float gw0 = 0.f, bw0 = 0.f, gl0 = 0.f, bl0 = 0.f;
    float dWp1 = 0.f, dLp1 = 0.f, dWo1 = 0.f, dLo1 = 0.f;
    float dWp2 = 0.f, dLo2 = 0.f, rem_depth = 0.f;
    float bev_flag = 0.f, jac_jump = 0.f;
    float gw_turn = 1.f, gl_turn = 1.f;
    bool can_p = false, can_o = false, is_dead = false;

    if (!is_match) {
        const bool jac_act = ci.jacoby_active() && !struct_dead;
        can_p = !struct_dead && (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER);
        can_o = !struct_dead && (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::OPPONENT);
        is_dead = !can_p && !can_o;

        gw0 = jac_act ? 0.f : 1.f;
        bw0 = jac_act ? 0.f : 2.f;
        gl0 = jac_act ? 0.f : 1.f;
        bl0 = jac_act ? 0.f : 2.f;

        dWp1 = can_p ? 1.f : 0.f;
        dLp1 = can_p ? 1.f : 0.f;
        dWo1 = can_o ? 1.f : 0.f;
        dLo1 = can_o ? 1.f : 0.f;

        dWp2 = (can_o && (cap == 0 || 2 * cv < cap)) ? 1.f : 0.f;
        dLo2 = (can_p && (cap == 0 || 2 * cv < cap)) ? 1.f : 0.f;
        if (!is_dead && cap == 0) {
            rem_depth = 1.0f;
        } else if (!is_dead) {
            rem_depth = std::min(4.0f, std::log2(std::max(1.0f, static_cast<float>(cap) / static_cast<float>(cv)))) * 0.25f;
        }
        bev_flag = (ci.beaver && can_p && (cap == 0 || cv <= cap / 4)) ? 1.f : 0.f;
        jac_jump = jac_act ? 1.f : 0.f;
        gw_turn = 1.f;
        gl_turn = 1.f;
    } else {
        const int a1 = ci.match.away1;
        const int a2 = ci.match.away2;
        const bool craw = ci.match.is_crawford;
        auto phi = [&](int pts, bool win) -> float {
            return mwc2eq(get_met_after(a1, a2, pts, win, craw), a1, a2, cv, craw);
        };
        can_p = !struct_dead && !craw &&
                (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER) && (a1 > cv) &&
                (cap == 0 || cv < cap);
        can_o = !struct_dead && !craw &&
                (ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::OPPONENT) && (a2 > cv) &&
                (cap == 0 || cv < cap);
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

        auto phi2 = [&](int pts, bool win) -> float {
            return mwc2eq(get_met_after(a1, a2, pts, win, craw), a1, a2, 2 * cv, craw);
        };
        gw_turn = (!is_dead && a1 > 2 * cv) ? std::max(0.f, phi2(4 * cv, true) - 1.f) : 0.f;
        gl_turn = (!is_dead && a2 > 2 * cv) ? std::max(0.f, -1.f - phi2(4 * cv, false)) : 0.f;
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
        tau_p,
        gw_turn, gl_turn
    };
}

// Exact O(1) pure-race / bearoff roll-count & crossover features on post_b (no lookup table!)
inline void compute_race_extra8(const Board& post_b, float* __restrict out8) {
    int p_on = post_b[25], o_on = post_b[0];
    int p_max_pt = (p_on > 0) ? 25 : 0;
    int o_max_pt = (o_on > 0) ? 25 : 0;
    int p_out_home = p_on, o_out_home = o_on;
    for (int i = 1; i <= 24; ++i) {
        const int v = post_b[i];
        if (v > 0) {
            p_on += v;
            p_max_pt = i;
            if (i > 6) p_out_home += v;
        } else if (v < 0) {
            const int av = -v;
            o_on += av;
            const int op = 25 - i;
            if (op > o_max_pt) o_max_pt = op;
            if (op > 6) o_out_home += av;
        }
    }
    const int p_min_rolls = (p_on + 1) / 2;
    const int o_min_rolls = (o_on + 1) / 2;
    out8[0] = static_cast<float>(15 - p_on) * (1.0f / 15.0f);
    out8[1] = static_cast<float>(15 - o_on) * (1.0f / 15.0f);
    out8[2] = static_cast<float>(o_min_rolls - p_min_rolls) * 0.25f;
    out8[3] = (p_on & 1) ? 0.5f : -0.5f;
    out8[4] = (o_on & 1) ? 0.5f : -0.5f;
    out8[5] = static_cast<float>(p_max_pt) * (1.0f / 12.0f);
    out8[6] = static_cast<float>(o_max_pt) * (1.0f / 12.0f);
    out8[7] = static_cast<float>(o_out_home - p_out_home) * (1.0f / 15.0f);
}

// Pure structural game-rule bounds [low, high] using ZERO cubeless probabilities!
inline ridge_detail::EquityBounds structural_bounds(
    const ridge_detail::OutcomeLimits& limits, const CubeInfo& ci)
{
    if (ci.is_money()) {
        if (ci.jacoby_active() && !cube_is_dead(ci)) return {-1.0f, 1.0f};
        return {-limits.max_loss, limits.max_win};
    }
    const int a1 = ci.match.away1, a2 = ci.match.away2, cv = ci.cube_value;
    const bool craw = ci.match.is_crawford;
    const float l0 = mwc2eq(get_met_after(a1, a2, cv * static_cast<int>(limits.max_loss), false, craw), a1, a2, cv, craw);
    const float h0 = mwc2eq(get_met_after(a1, a2, cv * static_cast<int>(limits.max_win),  true,  craw), a1, a2, cv, craw);
    return {l0, h0};
}

inline int8_t owner_to_code(CubeOwner ow) {
    return ow == CubeOwner::PLAYER ? 1 : (ow == CubeOwner::OPPONENT ? 2 : 0);
}

inline CubeOwner code_to_owner(int ow) {
    return ow == 1 ? CubeOwner::PLAYER : (ow == 2 ? CubeOwner::OPPONENT : CubeOwner::CENTERED);
}

inline int tier_from_cubes(int c_branch, int fc) {
    if (fc <= c_branch) return 0;
    int ratio = std::max(1, fc / std::max(1, c_branch));
    int k = 0;
    while (ratio > 1 && k < 5) {
        ratio >>= 1;
        ++k;
    }
    return std::clamp(k, 1, 5);
}

// Exact finite-state reachability mask over all 78 CubefulOutcomes buckets
inline std::array<bool, OUT_CLASSES> outcome_structural_mask78(
    const ridge_detail::OutcomeLimits& limits, const CubeInfo& ci)
{
    std::array<bool, OUT_CLASSES> m{};
    const bool is_money = ci.is_money();
    const int base_cv = std::max(1, ci.cube_value);
    const int lim_w = std::clamp(static_cast<int>(limits.max_win), 1, 3);
    const int lim_l = std::clamp(static_cast<int>(limits.max_loss), 1, 3);

    bool reach[6][3]{};
    reach[0][owner_to_code(ci.owner)] = true;

    for (int k = 0; k <= 5; ++k) {
        const int tier_cv = (base_cv >= (1 << 20)) ? (1 << 20)
                                                   : std::min(1 << 20, base_cv << k);
        for (int ow = 0; ow < 3; ++ow) {
            if (!reach[k][ow]) continue;
            const CubeInfo ci_p{
                tier_cv,
                code_to_owner(ow),
                ci.match,
                -1.0f,
                (k == 0) ? ci.jacoby : false,
                ci.beaver,
                ci.max_cube_value
            };
            const CubeInfo ci_o = flip_cube_perspective(ci_p);

            const bool can_p = can_double(ci_p);
            const bool can_o = can_double(ci_o);

            if (can_p) {
                if (k == 0) m[0] = true;
                else m[8 + (k - 1) * 14 + 0] = true;
                reach[std::min(5, k + 1)][2] = true;
                if (can_beaver(ci_p)) reach[std::min(5, k + 2)][2] = true;
            }
            if (can_o) {
                if (k == 0) m[4] = true;
                else m[8 + (k - 1) * 14 + 7] = true;
                reach[std::min(5, k + 1)][1] = true;
                if (can_beaver(ci_o)) reach[std::min(5, k + 2)][1] = true;
            }

            // Bearoff multiplier limits at (k, ow)
            const bool dead_here = !can_p && !can_o;
            const bool jac_here = is_money && (k == 0) && ci.jacoby_active() && !dead_here;
            int mw = jac_here ? 1 : lim_w;
            int ml = jac_here ? 1 : lim_l;
            if (!is_money) {
                mw = std::min(mw, (ci.match.away1 <= tier_cv) ? 1 : ((ci.match.away1 <= 2 * tier_cv) ? 2 : 3));
                ml = std::min(ml, (ci.match.away2 <= tier_cv) ? 1 : ((ci.match.away2 <= 2 * tier_cv) ? 2 : 3));
            }
            if (k == 0) {
                m[1] = true;
                if (mw >= 2) m[2] = true;
                if (mw >= 3) m[3] = true;
                m[5] = true;
                if (ml >= 2) m[6] = true;
                if (ml >= 3) m[7] = true;
            } else {
                const int bk = 8 + (k - 1) * 14;
                const int w_off = (ow == 1) ? 1 : 4;
                const int l_off = (ow == 1) ? 8 : 11;
                m[bk + w_off + 0] = true;
                if (mw >= 2) m[bk + w_off + 1] = true;
                if (mw >= 3) m[bk + w_off + 2] = true;
                m[bk + l_off + 0] = true;
                if (ml >= 2) m[bk + l_off + 1] = true;
                if (ml >= 3) m[bk + l_off + 2] = true;
            }
        }
    }
    return m;
}

inline CubefulOutcomes pass_outcomes(const CubeInfo& root_ci) {
    CubefulOutcomes o{};
    o.start_cube = std::max(1, root_ci.cube_value);
    o.start_owner = owner_to_code(root_ci.owner);
    o.p[0] = 1.0f;
    return o;
}

inline CubefulOutcomes flip_outcomes(const CubefulOutcomes& in) {
    CubefulOutcomes out{};
    out.start_cube = in.start_cube;
    out.start_owner = (in.start_owner == 1) ? 2 : ((in.start_owner == 2) ? 1 : 0);
    for (int j = 0; j < 4; ++j) {
        out.p[j] = in.p[4 + j];
        out.p[4 + j] = in.p[j];
    }
    for (int k = 1; k <= 5; ++k) {
        const int b = 8 + (k - 1) * 14;
        out.p[b + 0] = in.p[b + 7];
        out.p[b + 7] = in.p[b + 0];
        for (int j = 0; j < 3; ++j) {
            // in win_pown <-> out loss_oown; in win_oown <-> out loss_pown
            out.p[b + 1 + j]  = in.p[b + 11 + j];
            out.p[b + 11 + j] = in.p[b + 1 + j];
            out.p[b + 4 + j]  = in.p[b + 8 + j];
            out.p[b + 8 + j]  = in.p[b + 4 + j];
        }
    }
    return out;
}

inline CubefulOutcomes shift_outcomes_by_tiers(
    const CubefulOutcomes& sub, int delta_k, const CubeInfo& root_ci)
{
    if (delta_k <= 0) {
        CubefulOutcomes cpy = sub;
        cpy.start_cube = std::max(1, root_ci.cube_value);
        cpy.start_owner = owner_to_code(root_ci.owner);
        return cpy;
    }
    CubefulOutcomes out{};
    out.start_cube = std::max(1, root_ci.cube_value);
    out.start_owner = owner_to_code(root_ci.owner);

    const int k0_dst = std::min(5, delta_k);
    const int bd0 = 8 + (k0_dst - 1) * 14;
    const bool sub_p_owns = (sub.start_owner == 1);
    out.p[bd0 + 0] += sub.p[0];
    out.p[bd0 + 7] += sub.p[4];
    for (int j = 0; j < 3; ++j) {
        out.p[bd0 + (sub_p_owns ? 1 : 4) + j]  += sub.p[1 + j];
        out.p[bd0 + (sub_p_owns ? 8 : 11) + j] += sub.p[5 + j];
    }

    for (int k = 1; k <= 5; ++k) {
        const int bs = 8 + (k - 1) * 14;
        const int kd = std::min(5, k + delta_k);
        const int bd = 8 + (kd - 1) * 14;
        for (int j = 0; j < 14; ++j) {
            out.p[bd + j] += sub.p[bs + j];
        }
    }
    return out;
}

inline CubefulOutcomes escalate_take_outcomes(const CubefulOutcomes& tk, const CubeInfo& root_ci) {
    return shift_outcomes_by_tiers(tk, 1, root_ci);
}

inline CubefulOutcomes escalate_beaver_outcomes(const CubefulOutcomes& bv, const CubeInfo& root_ci) {
    return shift_outcomes_by_tiers(bv, 2, root_ci);
}

inline CubefulOutcomes terminal_award_outcomes(int signed_award, const CubeInfo& ci) {
    CubefulOutcomes out{};
    out.start_cube = std::max(1, ci.cube_value);
    out.start_owner = owner_to_code(ci.owner);
    const bool win = (signed_award > 0);
    int m = std::clamp(std::abs(signed_award), 1, 3);
    if (ci.is_money()) {
        if (ci.jacoby_active() && !cube_is_dead(ci)) m = 1;
    } else {
        const int aw = win ? ci.match.away1 : ci.match.away2;
        const int cv = std::max(1, ci.cube_value);
        const int max_m = (aw <= cv) ? 1 : ((aw <= 2 * cv) ? 2 : 3);
        m = std::min(m, max_m);
    }
    out.p[(win ? 1 : 5) + (m - 1)] = 1.0f;
    return out;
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

inline DirectCubeDecision combine_nd_take_direct(
    float nd, float take, const CubeInfo& ci,
    float beaver_capped_eq = std::numeric_limits<float>::infinity(),
    const CubefulOutcomes* out_nd = nullptr,
    const CubefulOutcomes* out_take_branch = nullptr)
{
    DirectCubeDecision cd{};
    cd.equity_nd = nd;
    cd.equity_dp = 1.0f;
    if (out_nd) cd.outcomes_nd = *out_nd;
    const bool legal = can_double(ci);
    if (!legal) {
        cd.equity_dt = nd;
        cd.should_double = false;
        cd.should_take = true;
        cd.optimal_equity = nd;
        if (out_nd) {
            cd.outcomes_dt = *out_nd;
            cd.outcomes_optimal = *out_nd;
        }
        return cd;
    }
    if (ci.is_money()) {
        cd.equity_dt = 2.0f * take;
        if (can_beaver(ci)) {
            const float bev_price = (ci.max_cube_value == 0) ? (4.0f * take) : beaver_capped_eq;
            if (bev_price < cd.equity_dt) {
                cd.equity_dt = bev_price;
                cd.is_beaver = (bev_price <= 1.0f);
            }
        }
    } else {
        const auto& m = ci.match;
        const float mwc = eq2mwc(take, m.away1, m.away2, 2 * ci.cube_value, m.is_crawford);
        cd.equity_dt = mwc2eq(mwc, m.away1, m.away2, ci.cube_value, m.is_crawford);
    }
    const float offer = std::min(1.0f, cd.equity_dt);
    cd.should_double = (offer > nd);
    cd.should_take = (cd.equity_dt <= 1.0f);
    cd.optimal_equity = cd.should_double ? offer : nd;

    if (out_take_branch) {
        if (cd.is_beaver) {
            // Receiver (opponent) beavers to 4x and retains cube ownership (start_owner = 2 = OPPONENT),
            // matching out_take_branch's start_owner shifted +2 tiers.
            cd.outcomes_dt = escalate_beaver_outcomes(*out_take_branch, ci);
        } else {
            cd.outcomes_dt = escalate_take_outcomes(*out_take_branch, ci);
        }
        if (!cd.should_double) {
            if (out_nd) cd.outcomes_optimal = *out_nd;
        } else if (!cd.should_take) {
            cd.outcomes_optimal = pass_outcomes(ci);
        } else {
            cd.outcomes_optimal = cd.outcomes_dt;
        }
    }
    return cd;
}

inline int exact_board_award(const Board& roller_board) {
    const int over = static_cast<int>(check_game_over(roller_board));
    if (over != 0) return over;
    return ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
}

inline std::array<float, 5> flip_cubeless_probs(const std::array<float, 5>& p) {
    return {1.0f - p[0], p[3], p[4], p[1], p[2]};
}

inline std::array<float, 5> terminal_cubeless_probs(int signed_award) {
    const bool win = (signed_award > 0);
    const int m = std::clamp(std::abs(signed_award), 1, 3);
    if (win) {
        return {1.0f, m >= 2 ? 1.0f : 0.0f, m >= 3 ? 1.0f : 0.0f, 0.0f, 0.0f};
    }
    return {0.0f, 0.0f, 0.0f, m >= 2 ? 1.0f : 0.0f, m >= 3 ? 1.0f : 0.0f};
}

inline void clamp_cubeless_probs(std::array<float, 5>& p) {
    p[0] = std::clamp(p[0], 0.0f, 1.0f);
    p[1] = std::clamp(p[1], 0.0f, p[0]);
    p[2] = std::clamp(p[2], 0.0f, p[1]);
    const float loss = 1.0f - p[0];
    p[3] = std::clamp(p[3], 0.0f, loss);
    p[4] = std::clamp(p[4], 0.0f, p[3]);
}

inline float cubeless_equity_from_probs(const std::array<float, 5>& p, const CubeInfo& ci) {
    if (ci.is_money()) {
        return 2.0f * p[0] - 1.0f + p[1] + p[2] - p[3] - p[4];
    }
    const float mwc = cubeless_mwc(p, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
    return mwc2eq(mwc, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
}

inline uint64_t hash_board26_fast(const Board& b) {
    uint64_t w[13];
    std::memcpy(w, b.data(), sizeof(w));
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 13; ++i) {
        h ^= w[i] * 0xBF58476D1CE4E5B9ULL;
        h = (h << 27) | (h >> 37);
        h *= 0x94D049BB133111EBULL;
    }
    return h ? h : 1ULL;
}

#if defined(BGBOT_DCFN_AVX2)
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

struct CompiledContactReadout {
    alignas(32) float w_lin[CONT_PHI_DIM];                  // 64
    alignas(32) float w1_T[CONT_PHI_DIM][CONT_KINKS];       // [64, 24]
    alignas(32) float b1[CONT_KINKS];                       // 24
    alignas(32) float v1[CONT_KINKS];                       // 24
    float b0 = 0.0f;
    alignas(32) float w_out_T[CONT_OUT_FEAT][OUT_PADDED];   // [88, 80] padded (78 active)
    alignas(32) float b_out[OUT_PADDED];                    // 78 active
};

struct CompiledRaceReadout {
    alignas(32) float w_lin[RACE_PHI_DIM];                  // 48
    alignas(32) float w1_T[RACE_PHI_DIM][RACE_KINKS];       // [48, 16]
    alignas(32) float b1[RACE_KINKS];                       // 16
    alignas(32) float v1[RACE_KINKS];                       // 16
    float b0 = 0.0f;
    alignas(32) float w_out_T[RACE_OUT_FEAT][OUT_PADDED];   // [64, 80] padded (78 active)
    alignas(32) float b_out[OUT_PADDED];                    // 78 active
};

struct CompiledDirectContext {
    uint64_t key = 0;
    uint64_t stamp = 0;
    bool has_cont_eq = false;
    bool has_race_eq = false;
    bool has_cont_out = false;
    bool has_race_out = false;
    float h2[256]{};
    CompiledContactReadout contact{};
    CompiledRaceReadout race{};
};

// Per-thread 8,192-slot direct-mapped post-move board latent phi[64] cache
struct PhiCacheSlot {
    uint64_t engine_id = 0;
    uint64_t key = 0;
    Board post_b{};
    alignas(32) float phi[64]{};
};

// Lock-free atomic-seqlock cross-thread transposition table (262,144 entries, up to 16 cube slots)
struct SharedCacheSlot {
    std::atomic<uint64_t> seq{0};
    uint64_t key = 0;
    uint64_t gen = 0;
    Board board{};
    int16_t plies = 0;
    int16_t cci = 0;
    float vals[16]{};
};

} // namespace dcfn_detail

class DirectCubefulEngine {
public:
    static constexpr uint32_t DCFN_MAGIC = 0x4E464344u;

    DirectCubefulEngine() : shared_tt_(SHARED_TT_SIZE) {}
    explicit DirectCubefulEngine(const std::string& dcfn_path)
        : shared_tt_(SHARED_TT_SIZE)
    {
        load("", "", dcfn_path);
    }
    DirectCubefulEngine(const std::string& race_hnfl_path,
                        const std::string& cont_hnfl_path,
                        const std::string& dcfn_path)
        : shared_tt_(SHARED_TT_SIZE)
    {
        load(race_hnfl_path, cont_hnfl_path, dcfn_path);
    }

    bool is_v4() const { return is_v4_; }
    bool is_v5() const { return is_v5_; }
    bool has_cubeless_head() const { return (is_v4_ && v4_.has_cubeless6) || (is_v5_ && v5_.has_cubeless6); }
    const dcfn_v4::UnifiedDcfnV4& unified_v4() const { return v4_; }
    const dcfn_v5::UnifiedDcfnV5& unified_v5() const { return v5_; }

    void load(const std::string& race_hnfl_path,
              const std::string& cont_hnfl_path,
              const std::string& dcfn_path)
    {
        init_escape_tables();

        std::ifstream f(dcfn_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open DCFN file: " + dcfn_path);

        uint32_t peek_hdr[2]{};
        f.read(reinterpret_cast<char*>(peek_hdr), sizeof(peek_hdr));
        if (!f || peek_hdr[0] != DCFN_MAGIC) {
            throw std::runtime_error("Invalid DCFN magic in " + dcfn_path);
        }
        f.seekg(0, std::ios::beg);

        if (peek_hdr[1] == 5) {
            DcfnV5Header h5{};
            f.read(reinterpret_cast<char*>(&h5), sizeof(DcfnV5Header));
            if (!f) throw std::runtime_error("Truncated DCFN v5 header in " + dcfn_path);
            v5_.load_from_stream(f, h5);
            is_v5_ = true;
            is_v4_ = false;
            race_net_.reset();
            cont_net_.reset();
            canonical_1ply_ = true;
            engine_id_ = next_id_.fetch_add(1, std::memory_order_relaxed);
            clear_search_cache();
            return;
        }

        if (peek_hdr[1] == 4) {
            DcfnV4Header h4{};
            f.read(reinterpret_cast<char*>(&h4), sizeof(DcfnV4Header));
            if (!f) throw std::runtime_error("Truncated DCFN v4 header in " + dcfn_path);
            v4_.load_from_stream(f, h4);
            is_v5_ = false;
            is_v4_ = true;
            race_net_.reset();
            cont_net_.reset();
            canonical_1ply_ = true;
            engine_id_ = next_id_.fetch_add(1, std::memory_order_relaxed);
            clear_search_cache();
            return;
        }

        is_v5_ = false;
        is_v4_ = false;
        auto r = std::make_shared<HybridNNUENet>();
        auto c = std::make_shared<HybridNNUENet>();
        r->load(race_hnfl_path);
        c->load(cont_hnfl_path);
        race_net_ = std::move(r);
        cont_net_ = std::move(c);

        f.read(reinterpret_cast<char*>(&hdr_), sizeof(DcfnHeader));
        if (!f || hdr_.magic != DCFN_MAGIC || hdr_.version != 3 || hdr_.out_classes != dcfn_detail::OUT_CLASSES) {
            throw std::runtime_error("Invalid DCFN v3 (78-way outcomes) header in " + dcfn_path);
        }
        if (static_cast<int>(hdr_.cont_stem_pairs) != cont_net_->stem_pairs() ||
            static_cast<int>(hdr_.cont_bottleneck) != cont_net_->bottleneck() ||
            static_cast<int>(hdr_.race_stem_pairs) != race_net_->stem_pairs() ||
            static_cast<int>(hdr_.race_bottleneck) != race_net_->bottleneck())
        {
            throw std::runtime_error("DCFN v2 stem/bottleneck mismatch with .hnfl trunks");
        }

        const int dc = static_cast<int>(hdr_.cont_stem_pairs + hdr_.cont_globals);
        const int dr = static_cast<int>(hdr_.race_stem_pairs + hdr_.race_globals + dcfn_detail::RACE_EXTRA_GEOM);
        const int ct = static_cast<int>(hdr_.cont_tac_dim); // 24
        const int rt = static_cast<int>(hdr_.race_tac_dim); // 32
        const int hh = static_cast<int>(hdr_.hyper_hidden); // 128

        auto read_vec = [&](std::vector<float>& v, size_t n) {
            v.resize(n);
            f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
            if (!f) throw std::runtime_error("Truncated DCFN v2 payload in " + dcfn_path);
        };

        read_vec(ct_w_T_, static_cast<size_t>(dc) * ct);
        read_vec(ct_b_,   static_cast<size_t>(ct));
        read_vec(rt_w_T_, static_cast<size_t>(dr) * rt);
        read_vec(rt_b_,   static_cast<size_t>(rt));

        read_vec(hyp_w1_,     static_cast<size_t>(dcfn_detail::PSI_DIM) * hh);
        read_vec(hyp_b1_,     static_cast<size_t>(hh));
        read_vec(hyp_w2_,     static_cast<size_t>(hh) * hh);
        read_vec(hyp_b2_,     static_cast<size_t>(hh));
        read_vec(hyp_w_cont_, static_cast<size_t>(hh) * dcfn_detail::CONT_HEAD_OUT);
        read_vec(hyp_b_cont_, static_cast<size_t>(dcfn_detail::CONT_HEAD_OUT));
        read_vec(hyp_w_race_, static_cast<size_t>(hh) * dcfn_detail::RACE_HEAD_OUT);
        read_vec(hyp_b_race_, static_cast<size_t>(dcfn_detail::RACE_HEAD_OUT));

        canonical_1ply_ = (hdr_.flags & 1u) != 0;
        engine_id_ = next_id_.fetch_add(1, std::memory_order_relaxed);
        clear_search_cache();
    }

    void set_canonical_1ply(bool enabled) { canonical_1ply_ = enabled; }
    bool canonical_1ply() const { return canonical_1ply_; }

    void set_bifurcation_policy(int policy, float margin = 0.005f) {
        bif_policy_ = std::clamp(policy, 0, 3);
        bif_margin_ = std::max(0.0f, margin);
        clear_search_cache();
    }
    int bifurcation_policy() const { return bif_policy_; }
    float bifurcation_margin() const { return bif_margin_; }

    inline int select_contact_head(const Board& b) const {
        if (is_v4_ || is_v5_ || !cont_net_) return -1;
        if (cont_net_->n_heads() >= 20) return hnfl_detail::classify_contact_regime20(b);
        return 0;
    }

    // 1,024-slot 4-way set-associative lazy AVX2 TLS Context HyperNetwork compiler
    // (~1.5 ns cache hit; compiles 78-way outcome weights lazily ONLY when outcomes are requested,
    // guaranteeing zero search/rollout overhead from expanding 14 -> 78 cube-state buckets!)
    const dcfn_detail::CompiledDirectContext& get_compiled_context(
        const CubeInfo& ci, bool race, bool need_outcomes) const
    {
        static constexpr size_t N_SETS = 256;
        static constexpr size_t WAYS = 4;
        static thread_local std::vector<dcfn_detail::CompiledDirectContext> cache;
        static thread_local uint64_t tls_stamp = 0;
        if (cache.size() != N_SETS * WAYS) cache.resize(N_SETS * WAYS);

        const uint64_t key = dcfn_detail::context_key(engine_id_, ci);
        const size_t base = (static_cast<size_t>(key) & (N_SETS - 1)) * WAYS;
        dcfn_detail::CompiledDirectContext* hit = nullptr;
        size_t lru_way = 0;
        uint64_t min_stamp = std::numeric_limits<uint64_t>::max();
        for (size_t w = 0; w < WAYS; ++w) {
            auto& cand = cache[base + w];
            if (cand.key == key) {
                hit = &cand;
                break;
            }
            if (cand.stamp < min_stamp) {
                min_stamp = cand.stamp;
                lru_way = w;
            }
        }

        const int hh = static_cast<int>(hdr_.hyper_hidden);
        if (!hit) {
            hit = &cache[base + lru_way];
            hit->key = key;
            hit->has_cont_eq = false;
            hit->has_race_eq = false;
            hit->has_cont_out = false;
            hit->has_race_out = false;

            const auto psi = dcfn_detail::universal_payoff_psi20(ci, nullptr);
            float h1[256];
            for (int j = 0; j < hh; ++j) {
                float acc = hyp_b1_[j];
                for (int i = 0; i < dcfn_detail::PSI_DIM; ++i)
                    acc += psi[i] * hyp_w1_[i * hh + j];
                h1[j] = dcfn_detail::silu_f(acc);
            }
            for (int j = 0; j < hh; ++j) {
                float acc = hyp_b2_[j];
                for (int i = 0; i < hh; ++i)
                    acc += h1[i] * hyp_w2_[i * hh + j];
                hit->h2[j] = dcfn_detail::silu_f(acc);
            }
        }
        hit->stamp = ++tls_stamp;

        auto matvec_slice = [&](const float* w_mat, const float* b_vec, int stride, int o_start, int o_len, float* dst) {
            int o = 0;
#if defined(BGBOT_DCFN_AVX2)
            for (; o + 8 <= o_len; o += 8) {
                __m256 acc = _mm256_loadu_ps(b_vec + o_start + o);
                const float* col = w_mat + o_start + o;
                for (int i = 0; i < hh; ++i) {
                    acc = _mm256_fmadd_ps(_mm256_broadcast_ss(hit->h2 + i), _mm256_loadu_ps(col + i * stride), acc);
                }
                _mm256_storeu_ps(dst + o, acc);
            }
#endif
            for (; o < o_len; ++o) {
                float acc = b_vec[o_start + o];
                const int col_idx = o_start + o;
                for (int i = 0; i < hh; ++i) acc += hit->h2[i] * w_mat[i * stride + col_idx];
                dst[o] = acc;
            }
        };

        if (!race) {
            if (!hit->has_cont_eq) {
                float raw_eq[dcfn_detail::CONT_EQ_OUT];
                matvec_slice(hyp_w_cont_.data(), hyp_b_cont_.data(), dcfn_detail::CONT_HEAD_OUT, 0, dcfn_detail::CONT_EQ_OUT, raw_eq);
                auto& cr = hit->contact;
                std::memcpy(cr.w_lin, raw_eq, 64 * sizeof(float));
                cr.b0 = raw_eq[64];
                std::memcpy(&cr.w1_T[0][0], raw_eq + 65, 64 * 24 * sizeof(float));
                std::memcpy(cr.b1, raw_eq + 65 + 64 * 24, 24 * sizeof(float));
                std::memcpy(cr.v1, raw_eq + 65 + 64 * 24 + 24, 24 * sizeof(float));
                hit->has_cont_eq = true;
            }
            if (need_outcomes && !hit->has_cont_out) {
                float raw_out[dcfn_detail::CONT_PROB_OUT];
                matvec_slice(hyp_w_cont_.data(), hyp_b_cont_.data(), dcfn_detail::CONT_HEAD_OUT,
                             dcfn_detail::CONT_EQ_OUT, dcfn_detail::CONT_PROB_OUT, raw_out);
                auto& cr = hit->contact;
                std::memset(cr.w_out_T, 0, sizeof(cr.w_out_T));
                for (int j = 0; j < dcfn_detail::CONT_OUT_FEAT; ++j) {
                    std::memcpy(cr.w_out_T[j], raw_out + j * dcfn_detail::OUT_CLASSES, dcfn_detail::OUT_CLASSES * sizeof(float));
                }
                std::memset(cr.b_out, 0, sizeof(cr.b_out));
                std::memcpy(cr.b_out, raw_out + dcfn_detail::CONT_OUT_FEAT * dcfn_detail::OUT_CLASSES, dcfn_detail::OUT_CLASSES * sizeof(float));
                hit->has_cont_out = true;
            }
        } else {
            if (!hit->has_race_eq) {
                float raw_eq[dcfn_detail::RACE_EQ_OUT];
                matvec_slice(hyp_w_race_.data(), hyp_b_race_.data(), dcfn_detail::RACE_HEAD_OUT, 0, dcfn_detail::RACE_EQ_OUT, raw_eq);
                auto& rr = hit->race;
                std::memcpy(rr.w_lin, raw_eq, 48 * sizeof(float));
                rr.b0 = raw_eq[48];
                std::memcpy(&rr.w1_T[0][0], raw_eq + 49, 48 * 16 * sizeof(float));
                std::memcpy(rr.b1, raw_eq + 49 + 48 * 16, 16 * sizeof(float));
                std::memcpy(rr.v1, raw_eq + 49 + 48 * 16 + 16, 16 * sizeof(float));
                hit->has_race_eq = true;
            }
            if (need_outcomes && !hit->has_race_out) {
                float raw_out[dcfn_detail::RACE_PROB_OUT];
                matvec_slice(hyp_w_race_.data(), hyp_b_race_.data(), dcfn_detail::RACE_HEAD_OUT,
                             dcfn_detail::RACE_EQ_OUT, dcfn_detail::RACE_PROB_OUT, raw_out);
                auto& rr = hit->race;
                std::memset(rr.w_out_T, 0, sizeof(rr.w_out_T));
                for (int j = 0; j < dcfn_detail::RACE_OUT_FEAT; ++j) {
                    std::memcpy(rr.w_out_T[j], raw_out + j * dcfn_detail::OUT_CLASSES, dcfn_detail::OUT_CLASSES * sizeof(float));
                }
                std::memset(rr.b_out, 0, sizeof(rr.b_out));
                std::memcpy(rr.b_out, raw_out + dcfn_detail::RACE_OUT_FEAT * dcfn_detail::OUT_CLASSES, dcfn_detail::OUT_CLASSES * sizeof(float));
                hit->has_race_out = true;
            }
        }

        return *hit;
    }

    // 4th-order rational energy resonance + active contrasts (zero expf, zero softmax, zero extinct-channel tail noise!)
    static inline void pack_contrast12_no_prob(const float* __restrict raw6, float* __restrict phi_out) {
        float m = raw6[0];
        for (int k = 1; k < 6; ++k) {
            if (raw6[k] > m) m = raw6[k];
        }
        float r[6];
        for (int k = 0; k < 6; ++k) {
            const float u = m - raw6[k];
            const float u2 = u * u;
            r[k] = 1.0f / (1.0f + u + 0.5f * u2 + 0.16666667f * (u2 * u) + 0.04166667f * (u2 * u2));
            phi_out[k] = r[k];
        }
        phi_out[6]  = r[2] - r[3];
        phi_out[7]  = r[1] - r[4];
        phi_out[8]  = r[0] - r[5];
        phi_out[9]  = (r[0] + r[1] + r[2]) - (r[3] + r[4] + r[5]);
        const float sw_sl = 0.5f * (raw6[2] - raw6[3]);
        phi_out[10] = sw_sl / (1.0f + std::abs(sw_sl));
        phi_out[11] = (r[0] + r[1] + r[2] + r[3] + r[4] + r[5]) * 0.25f;
    }

    // Build Contact latent vector phi_C[64] (8 YMM registers, zero expf!)
    inline void build_phi_contact64(
        const float* __restrict h0,
        const float* __restrict g_cont,
        int head_idx,
        const ridge_detail::OutcomeLimits& limits,
        int roller_pips,
        int other_pips,
        float* __restrict phi_out) const
    {
        alignas(32) float raw6[8]{};
        alignas(32) float z24[32]{};
        cont_net_->eval_head_latents_no_prob(h0, head_idx, raw6, z24);
        pack_contrast12_no_prob(raw6, phi_out);
        for (int k = 0; k < 24; ++k) {
            phi_out[12 + k] = std::clamp(0.25f * z24[k], -4.0f, 4.0f);
        }
        phi_out[36] = 0.5f * (limits.max_win - 1.0f);
        phi_out[37] = 0.5f * (limits.max_loss - 1.0f);
        phi_out[38] = 0.01f * static_cast<float>(other_pips - roller_pips);
        phi_out[39] = 0.005f * static_cast<float>(other_pips + roller_pips - 200);

        const int sc = static_cast<int>(hdr_.cont_stem_pairs);
        const int gc = static_cast<int>(hdr_.cont_globals);
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        __m256 a0 = _mm256_loadu_ps(ct_b_.data());
        __m256 a1 = _mm256_loadu_ps(ct_b_.data() + 8);
        __m256 a2 = _mm256_loadu_ps(ct_b_.data() + 16);
        const float* w = ct_w_T_.data();
        for (int i = 0; i < sc; ++i) {
            const __m256 x = _mm256_broadcast_ss(h0 + i);
            const float* wi = w + i * 24;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
        }
        const float* wg = w + sc * 24;
        for (int g = 0; g < gc; ++g) {
            const __m256 x = _mm256_broadcast_ss(g_cont + g);
            const float* wi = wg + g * 24;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
        }
        _mm256_storeu_ps(phi_out + 40, _mm256_max_ps(a0, zero));
        _mm256_storeu_ps(phi_out + 48, _mm256_max_ps(a1, zero));
        _mm256_storeu_ps(phi_out + 56, _mm256_max_ps(a2, zero));
#else
        for (int j = 0; j < 24; ++j) phi_out[40 + j] = ct_b_[j];
        for (int i = 0; i < sc; ++i) {
            const float* wi = ct_w_T_.data() + i * 24;
            for (int j = 0; j < 24; ++j) phi_out[40 + j] += h0[i] * wi[j];
        }
        for (int g = 0; g < gc; ++g) {
            const float* wi = ct_w_T_.data() + (sc + g) * 24;
            for (int j = 0; j < 24; ++j) phi_out[40 + j] += g_cont[g] * wi[j];
        }
        for (int j = 0; j < 24; ++j) phi_out[40 + j] = std::max(0.0f, phi_out[40 + j]);
#endif
    }

    // Build Pure-Race latent vector phi_R[48] (6 YMM registers, zero expf, zero BearoffDB!)
    inline void build_phi_race48(
        const Board& post_b,
        const float* __restrict h0_r,
        const float* __restrict g_race,
        const ridge_detail::OutcomeLimits& limits,
        int roller_pips,
        int other_pips,
        float* __restrict phi_out) const
    {
        alignas(32) float raw6[8]{};
        alignas(32) float z_bot[64]{};
        race_net_->eval_head_latents_no_prob(h0_r, 0, raw6, z_bot);
        pack_contrast12_no_prob(raw6, phi_out);

        float extra8[8];
        dcfn_detail::compute_race_extra8(post_b, extra8);

        const int sr = static_cast<int>(hdr_.race_stem_pairs);
        const int gr = static_cast<int>(hdr_.race_globals);
        const int br = std::min(32, static_cast<int>(hdr_.race_bottleneck));
        alignas(32) float z_rtac[32];
#if defined(BGBOT_DCFN_AVX2)
        const __m256 zero = _mm256_setzero_ps();
        __m256 a0 = _mm256_loadu_ps(rt_b_.data());
        __m256 a1 = _mm256_loadu_ps(rt_b_.data() + 8);
        __m256 a2 = _mm256_loadu_ps(rt_b_.data() + 16);
        __m256 a3 = _mm256_loadu_ps(rt_b_.data() + 24);
        const float* w = rt_w_T_.data();
        for (int i = 0; i < sr; ++i) {
            const __m256 x = _mm256_broadcast_ss(h0_r + i);
            const float* wi = w + i * 32;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
            a3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 24), a3);
        }
        const float* wg = w + sr * 32;
        for (int g = 0; g < gr; ++g) {
            const __m256 x = _mm256_broadcast_ss(g_race + g);
            const float* wi = wg + g * 32;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
            a3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 24), a3);
        }
        const float* we = wg + gr * 32;
        for (int e = 0; e < dcfn_detail::RACE_EXTRA_GEOM; ++e) {
            const __m256 x = _mm256_broadcast_ss(extra8 + e);
            const float* wi = we + e * 32;
            a0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi),      a0);
            a1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 8),  a1);
            a2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 16), a2);
            a3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(wi + 24), a3);
        }
        _mm256_store_ps(z_rtac,      _mm256_max_ps(a0, zero));
        _mm256_store_ps(z_rtac + 8,  _mm256_max_ps(a1, zero));
        _mm256_store_ps(z_rtac + 16, _mm256_max_ps(a2, zero));
        _mm256_store_ps(z_rtac + 24, _mm256_max_ps(a3, zero));
#else
        for (int j = 0; j < 32; ++j) z_rtac[j] = rt_b_[j];
        for (int i = 0; i < sr; ++i) {
            const float* wi = rt_w_T_.data() + i * 32;
            for (int j = 0; j < 32; ++j) z_rtac[j] += h0_r[i] * wi[j];
        }
        for (int g = 0; g < gr; ++g) {
            const float* wi = rt_w_T_.data() + (sr + g) * 32;
            for (int j = 0; j < 32; ++j) z_rtac[j] += g_race[g] * wi[j];
        }
        for (int e = 0; e < dcfn_detail::RACE_EXTRA_GEOM; ++e) {
            const float* wi = rt_w_T_.data() + (sr + gr + e) * 32;
            for (int j = 0; j < 32; ++j) z_rtac[j] += extra8[e] * wi[j];
        }
        for (int j = 0; j < 32; ++j) z_rtac[j] = std::max(0.0f, z_rtac[j]);
#endif
        for (int k = 0; k < 32; ++k) {
            const float zb = (k < br) ? std::clamp(0.25f * z_bot[k], -4.0f, 4.0f) : 0.0f;
            phi_out[12 + k] = zb + z_rtac[k];
        }
        phi_out[44] = 0.5f * (limits.max_win - 1.0f);
        phi_out[45] = 0.5f * (limits.max_loss - 1.0f);
        phi_out[46] = 0.01f * static_cast<float>(other_pips - roller_pips);
        phi_out[47] = 0.005f * static_cast<float>(other_pips + roller_pips - 200);
    }

    // Fast AVX2 Scalar-Only Branch Equity Readout (used throughout interior search & rollouts)
    inline float eval_branch_from_phi(
        const float* __restrict phi,
        const ridge_detail::OutcomeLimits& limits,
        bool race,
        const CubeInfo& ci,
        float* __restrict out_relu_kinks = nullptr) const
    {
        const auto bounds = dcfn_detail::structural_bounds(limits, ci);
        const auto& ctx = get_compiled_context(ci, race, false);

        if (!race) {
            const auto& cr = ctx.contact;
#if defined(BGBOT_DCFN_AVX2)
            const __m256 zero = _mm256_setzero_ps();
            __m256 lin = _mm256_setzero_ps();
            for (int j = 0; j < 64; j += 8) {
                lin = _mm256_fmadd_ps(_mm256_load_ps(phi + j), _mm256_load_ps(cr.w_lin + j), lin);
            }
            __m256 k0 = _mm256_load_ps(cr.b1);
            __m256 k1 = _mm256_load_ps(cr.b1 + 8);
            __m256 k2 = _mm256_load_ps(cr.b1 + 16);
            for (int j = 0; j < 64; ++j) {
                const __m256 pj = _mm256_broadcast_ss(phi + j);
                const float* w = cr.w1_T[j];
                k0 = _mm256_fmadd_ps(pj, _mm256_load_ps(w),      k0);
                k1 = _mm256_fmadd_ps(pj, _mm256_load_ps(w + 8),  k1);
                k2 = _mm256_fmadd_ps(pj, _mm256_load_ps(w + 16), k2);
            }
            const __m256 rk0 = _mm256_max_ps(k0, zero);
            const __m256 rk1 = _mm256_max_ps(k1, zero);
            const __m256 rk2 = _mm256_max_ps(k2, zero);
            if (out_relu_kinks) {
                _mm256_storeu_ps(out_relu_kinks,      rk0);
                _mm256_storeu_ps(out_relu_kinks + 8,  rk1);
                _mm256_storeu_ps(out_relu_kinks + 16, rk2);
            }
            if (bounds.high - bounds.low <= 1e-6f) return bounds.low;
            const __m256 r0 = _mm256_mul_ps(rk0, _mm256_load_ps(cr.v1));
            const __m256 r1 = _mm256_mul_ps(rk1, _mm256_load_ps(cr.v1 + 8));
            const __m256 r2 = _mm256_mul_ps(rk2, _mm256_load_ps(cr.v1 + 16));
            const float val = cr.b0 + dcfn_detail::hsum256_ps(_mm256_add_ps(_mm256_add_ps(lin, r0), _mm256_add_ps(r1, r2)));
            return bounds.apply(val);
#else
            float val = cr.b0;
            for (int j = 0; j < 64; ++j) val += phi[j] * cr.w_lin[j];
            for (int k = 0; k < 24; ++k) {
                float pre = cr.b1[k];
                for (int j = 0; j < 64; ++j) pre += phi[j] * cr.w1_T[j][k];
                const float rk = std::max(0.0f, pre);
                if (out_relu_kinks) out_relu_kinks[k] = rk;
                val += rk * cr.v1[k];
            }
            if (bounds.high - bounds.low <= 1e-6f) return bounds.low;
            return bounds.apply(val);
#endif
        } else {
            const auto& rr = ctx.race;
#if defined(BGBOT_DCFN_AVX2)
            const __m256 zero = _mm256_setzero_ps();
            __m256 lin = _mm256_setzero_ps();
            for (int j = 0; j < 48; j += 8) {
                lin = _mm256_fmadd_ps(_mm256_load_ps(phi + j), _mm256_load_ps(rr.w_lin + j), lin);
            }
            __m256 k0 = _mm256_load_ps(rr.b1);
            __m256 k1 = _mm256_load_ps(rr.b1 + 8);
            for (int j = 0; j < 48; ++j) {
                const __m256 pj = _mm256_broadcast_ss(phi + j);
                const float* w = rr.w1_T[j];
                k0 = _mm256_fmadd_ps(pj, _mm256_load_ps(w),     k0);
                k1 = _mm256_fmadd_ps(pj, _mm256_load_ps(w + 8), k1);
            }
            const __m256 rk0 = _mm256_max_ps(k0, zero);
            const __m256 rk1 = _mm256_max_ps(k1, zero);
            if (out_relu_kinks) {
                _mm256_storeu_ps(out_relu_kinks,     rk0);
                _mm256_storeu_ps(out_relu_kinks + 8, rk1);
            }
            if (bounds.high - bounds.low <= 1e-6f) return bounds.low;
            const __m256 r0 = _mm256_mul_ps(rk0, _mm256_load_ps(rr.v1));
            const __m256 r1 = _mm256_mul_ps(rk1, _mm256_load_ps(rr.v1 + 8));
            const float val = rr.b0 + dcfn_detail::hsum256_ps(_mm256_add_ps(lin, _mm256_add_ps(r0, r1)));
            return bounds.apply(val);
#else
            float val = rr.b0;
            for (int j = 0; j < 48; ++j) val += phi[j] * rr.w_lin[j];
            for (int k = 0; k < 16; ++k) {
                float pre = rr.b1[k];
                for (int j = 0; j < 48; ++j) pre += phi[j] * rr.w1_T[j][k];
                const float rk = std::max(0.0f, pre);
                if (out_relu_kinks) out_relu_kinks[k] = rk;
                val += rk * rr.v1[k];
            }
            if (bounds.high - bounds.low <= 1e-6f) return bounds.low;
            return bounds.apply(val);
#endif
        }
    }

    // 78-Way CubefulOutcomes Readout (10 in-register AVX2 YMM accumulators, ~65 ns!)
    inline CubefulOutcomes eval_outcomes_from_phi_and_kinks(
        const float* __restrict phi,
        const float* __restrict relu_kinks,
        const ridge_detail::OutcomeLimits& limits,
        bool race,
        const CubeInfo& ci) const
    {
        const auto& ctx = get_compiled_context(ci, race, true);
        alignas(32) float logits[dcfn_detail::OUT_PADDED]{};

        if (!race) {
            const auto& cr = ctx.contact;
#if defined(BGBOT_DCFN_AVX2)
            __m256 o0 = _mm256_load_ps(cr.b_out +  0);
            __m256 o1 = _mm256_load_ps(cr.b_out +  8);
            __m256 o2 = _mm256_load_ps(cr.b_out + 16);
            __m256 o3 = _mm256_load_ps(cr.b_out + 24);
            __m256 o4 = _mm256_load_ps(cr.b_out + 32);
            __m256 o5 = _mm256_load_ps(cr.b_out + 40);
            __m256 o6 = _mm256_load_ps(cr.b_out + 48);
            __m256 o7 = _mm256_load_ps(cr.b_out + 56);
            __m256 o8 = _mm256_load_ps(cr.b_out + 64);
            __m256 o9 = _mm256_load_ps(cr.b_out + 72);
            for (int j = 0; j < 64; ++j) {
                const __m256 x = _mm256_broadcast_ss(phi + j);
                const float* w = cr.w_out_T[j];
                o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
                o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
                o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
                o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
                o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
                o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
                o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
                o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
                o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
                o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
            }
            for (int k = 0; k < 24; ++k) {
                const __m256 x = _mm256_broadcast_ss(relu_kinks + k);
                const float* w = cr.w_out_T[64 + k];
                o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
                o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
                o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
                o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
                o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
                o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
                o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
                o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
                o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
                o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
            }
            _mm256_store_ps(logits +  0, o0);
            _mm256_store_ps(logits +  8, o1);
            _mm256_store_ps(logits + 16, o2);
            _mm256_store_ps(logits + 24, o3);
            _mm256_store_ps(logits + 32, o4);
            _mm256_store_ps(logits + 40, o5);
            _mm256_store_ps(logits + 48, o6);
            _mm256_store_ps(logits + 56, o7);
            _mm256_store_ps(logits + 64, o8);
            _mm256_store_ps(logits + 72, o9);
#else
            std::memcpy(logits, cr.b_out, dcfn_detail::OUT_CLASSES * sizeof(float));
            for (int j = 0; j < 64; ++j)
                for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) logits[c] += phi[j] * cr.w_out_T[j][c];
            for (int k = 0; k < 24; ++k)
                for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) logits[c] += relu_kinks[k] * cr.w_out_T[64 + k][c];
#endif
        } else {
            const auto& rr = ctx.race;
#if defined(BGBOT_DCFN_AVX2)
            __m256 o0 = _mm256_load_ps(rr.b_out +  0);
            __m256 o1 = _mm256_load_ps(rr.b_out +  8);
            __m256 o2 = _mm256_load_ps(rr.b_out + 16);
            __m256 o3 = _mm256_load_ps(rr.b_out + 24);
            __m256 o4 = _mm256_load_ps(rr.b_out + 32);
            __m256 o5 = _mm256_load_ps(rr.b_out + 40);
            __m256 o6 = _mm256_load_ps(rr.b_out + 48);
            __m256 o7 = _mm256_load_ps(rr.b_out + 56);
            __m256 o8 = _mm256_load_ps(rr.b_out + 64);
            __m256 o9 = _mm256_load_ps(rr.b_out + 72);
            for (int j = 0; j < 48; ++j) {
                const __m256 x = _mm256_broadcast_ss(phi + j);
                const float* w = rr.w_out_T[j];
                o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
                o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
                o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
                o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
                o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
                o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
                o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
                o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
                o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
                o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
            }
            for (int k = 0; k < 16; ++k) {
                const __m256 x = _mm256_broadcast_ss(relu_kinks + k);
                const float* w = rr.w_out_T[48 + k];
                o0 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  0), o0);
                o1 = _mm256_fmadd_ps(x, _mm256_load_ps(w +  8), o1);
                o2 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 16), o2);
                o3 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 24), o3);
                o4 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 32), o4);
                o5 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 40), o5);
                o6 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 48), o6);
                o7 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 56), o7);
                o8 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 64), o8);
                o9 = _mm256_fmadd_ps(x, _mm256_load_ps(w + 72), o9);
            }
            _mm256_store_ps(logits +  0, o0);
            _mm256_store_ps(logits +  8, o1);
            _mm256_store_ps(logits + 16, o2);
            _mm256_store_ps(logits + 24, o3);
            _mm256_store_ps(logits + 32, o4);
            _mm256_store_ps(logits + 40, o5);
            _mm256_store_ps(logits + 48, o6);
            _mm256_store_ps(logits + 56, o7);
            _mm256_store_ps(logits + 64, o8);
            _mm256_store_ps(logits + 72, o9);
#else
            std::memcpy(logits, rr.b_out, dcfn_detail::OUT_CLASSES * sizeof(float));
            for (int j = 0; j < 48; ++j)
                for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) logits[c] += phi[j] * rr.w_out_T[j][c];
            for (int k = 0; k < 16; ++k)
                for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) logits[c] += relu_kinks[k] * rr.w_out_T[48 + k][c];
#endif
        }

        const auto mask = dcfn_detail::outcome_structural_mask78(limits, ci);
        float max_l = -1e30f;
        for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) {
            if (mask[c] && logits[c] > max_l) max_l = logits[c];
        }
        CubefulOutcomes out{};
        out.start_cube = std::max(1, ci.cube_value);
        out.start_owner = dcfn_detail::owner_to_code(ci.owner);
        float sum_e = 0.0f;
        for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) {
            if (mask[c]) {
                const float e = std::exp(std::clamp(logits[c] - max_l, -40.0f, 0.0f));
                out.p[c] = e;
                sum_e += e;
            } else {
                out.p[c] = 0.0f;
            }
        }
        if (sum_e > 0.0f) {
            const float inv = 1.0f / sum_e;
            for (int c = 0; c < dcfn_detail::OUT_CLASSES; ++c) out.p[c] *= inv;
        } else {
            out.p[1] = 0.5f;
            out.p[5] = 0.5f;
        }
        return out;
    }

    inline DirectCubeDecision eval_cube_from_phi(
        const Board& roller_board,
        const float* __restrict phi,
        const ridge_detail::OutcomeLimits& limits,
        bool race,
        const CubeInfo& roller_ci,
        bool with_outcomes = false) const
    {
        const GameResult over = check_game_over(roller_board);
        int award = static_cast<int>(over);
        if (!award) award = ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
        if (award != 0) {
            CubeInfo taken = roller_ci;
            taken.cube_value = 2 * roller_ci.cube_value;
            taken.owner = CubeOwner::OPPONENT;
            const float nd = dcfn_detail::award_equity_norm(award, roller_ci);
            const auto o_nd = dcfn_detail::terminal_award_outcomes(award, roller_ci);
            DirectCubeDecision cd{};
            if (over != GameResult::NOT_OVER) {
                cd = {nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd};
            } else {
                const float tk = dcfn_detail::award_equity_norm(award, taken);
                const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                cd = dcfn_detail::combine_nd_take_direct(nd, tk, roller_ci,
                                                         std::numeric_limits<float>::infinity(),
                                                         &o_nd, &o_tk);
            }
            if (with_outcomes && has_cubeless_head()) {
                cd.has_cubeless = true;
                cd.probs = dcfn_detail::terminal_cubeless_probs(award);
                cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cd.probs, roller_ci);
            }
            return cd;
        }

        alignas(32) float kinks_nd[24]{};
        const float nd = eval_branch_from_phi(phi, limits, race, roller_ci, with_outcomes ? kinks_nd : nullptr);
        CubefulOutcomes o_nd{};
        if (with_outcomes) {
            o_nd = eval_outcomes_from_phi_and_kinks(phi, kinks_nd, limits, race, roller_ci);
        }

        if (!can_double(roller_ci)) {
            return {nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd};
        }

        CubeInfo taken = roller_ci;
        taken.cube_value = 2 * roller_ci.cube_value;
        taken.owner = CubeOwner::OPPONENT;
        alignas(32) float kinks_tk[24]{};
        const float tk = eval_branch_from_phi(phi, limits, race, taken, with_outcomes ? kinks_tk : nullptr);
        CubefulOutcomes o_tk{};
        if (with_outcomes) {
            o_tk = eval_outcomes_from_phi_and_kinks(phi, kinks_tk, limits, race, taken);
        }

        float bev_cap = std::numeric_limits<float>::infinity();
        if (roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci)) {
            CubeInfo bev_ci = roller_ci;
            bev_ci.cube_value = 4 * roller_ci.cube_value;
            bev_ci.owner = CubeOwner::OPPONENT;
            bev_cap = 4.0f * eval_branch_from_phi(phi, limits, race, bev_ci);
        }
        return dcfn_detail::combine_nd_take_direct(
            nd, tk, roller_ci, bev_cap,
            with_outcomes ? &o_nd : nullptr,
            with_outcomes ? &o_tk : nullptr);
    }

    // 1-Ply Pre-Roll Cube Decision (always returns cubeful equities + 14-way CubefulOutcomes)
    DirectCubeDecision evaluate_cube_1ply(
        const Board& roller_board, const CubeInfo& roller_ci, bool with_outcomes = true) const
    {
        const GameResult over = check_game_over(roller_board);
        int award = static_cast<int>(over);
        if (!award) award = ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
        if (award != 0) {
            CubeInfo taken = roller_ci;
            taken.cube_value = 2 * roller_ci.cube_value;
            taken.owner = CubeOwner::OPPONENT;
            const float nd = dcfn_detail::award_equity_norm(award, roller_ci);
            const auto o_nd = dcfn_detail::terminal_award_outcomes(award, roller_ci);
            DirectCubeDecision cd{};
            if (over != GameResult::NOT_OVER) {
                cd = {nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd};
            } else {
                const float tk = dcfn_detail::award_equity_norm(award, taken);
                const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                cd = dcfn_detail::combine_nd_take_direct(nd, tk, roller_ci,
                                                         std::numeric_limits<float>::infinity(),
                                                         &o_nd, &o_tk);
            }
            if (with_outcomes && has_cubeless_head()) {
                cd.has_cubeless = true;
                cd.probs = dcfn_detail::terminal_cubeless_probs(award);
                cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cd.probs, roller_ci);
            }
            return cd;
        }

        if (is_v5_) {
            return eval_cube_1ply_v5(roller_board, roller_ci, with_outcomes);
        }
        if (is_v4_) {
            return eval_cube_1ply_v4(roller_board, roller_ci, with_outcomes);
        }

        const Board post_b = flip(roller_board);
        const bool race = is_race(roller_board);
        const auto limits = ridge_detail::outcome_limits(roller_board, race);
        const auto [rp, op] = pip_counts(roller_board);

        alignas(32) float phi[64];
        if (!probe_phi_cache(post_b, phi)) {
            alignas(32) float stem[1024];
            alignas(32) float inp[160]{};
            alignas(32) float h0[256];
            if (!race) {
                cont_net_->save_stem_base(post_b, stem, inp, false);
                cont_net_->stem_to_h0(stem, h0);
                build_phi_contact64(h0, inp, select_contact_head(post_b), limits, rp, op, phi);
            } else {
                race_net_->save_stem_base(post_b, stem, inp, false);
                race_net_->stem_to_h0(stem, h0);
                build_phi_race48(post_b, h0, inp, limits, rp, op, phi);
            }
            store_phi_cache(post_b, phi);
        }
        return eval_cube_from_phi(roller_board, phi, limits, race, roller_ci, with_outcomes);
    }

    // 1-Ply Checker Play using Incremental Sparse NNUE Stem Deltas + CubefulOutcomes
    std::vector<DirectMoveEval> evaluate_checker_1ply(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        bool with_outcomes = true) const
    {
        if (is_v5_) {
            return eval_checker_1ply_v5(mover_board, die1, die2, mover_ci, with_outcomes);
        }
        if (is_v4_) {
            return eval_checker_1ply_v4(mover_board, die1, die2, mover_ci, with_outcomes);
        }

        std::vector<Board> cands;
        cands.reserve(32);
        possible_boards_unsorted(mover_board, die1, die2, cands);
        std::vector<DirectMoveEval> out;
        if (cands.empty()) return out;

        const int n = static_cast<int>(cands.size());
        out.resize(n);
        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);

        const bool pre_race = is_race(mover_board);
        const int parent_head = (!pre_race && !canonical_1ply_) ? select_contact_head(mover_board) : -1;

        alignas(32) float cont_stem[1024], cont_inp[160]{};
        alignas(32) float race_stem[1024], race_inp[160]{};
        bool has_cont = false, has_race = false;

        for (int i = 0; i < n; ++i) {
            const Board& post_b = cands[i];
            const Board opp_b = flip(post_b);
            const GameResult over = check_game_over(opp_b);
            int award = static_cast<int>(over);
            if (!award) award = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
            if (award != 0) {
                if (over != GameResult::NOT_OVER) {
                    const float opp_opt = dcfn_detail::award_equity_norm(award, opp_ci);
                    const auto opp_o = dcfn_detail::terminal_award_outcomes(award, opp_ci);
                    out[i] = {post_b, -opp_opt, 0.0f, dcfn_detail::flip_outcomes(opp_o)};
                } else {
                    CubeInfo taken = opp_ci;
                    taken.cube_value = 2 * opp_ci.cube_value;
                    taken.owner = CubeOwner::OPPONENT;
                    const auto o_nd = dcfn_detail::terminal_award_outcomes(award, opp_ci);
                    const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                    const auto cd = dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(award, opp_ci),
                        dcfn_detail::award_equity_norm(award, taken),
                        opp_ci, std::numeric_limits<float>::infinity(), &o_nd, &o_tk);
                    out[i] = {post_b, -cd.optimal_equity, 0.0f, dcfn_detail::flip_outcomes(cd.outcomes_optimal)};
                }
                continue;
            }

            const bool race = is_race(post_b);
            const auto limits = ridge_detail::outcome_limits(opp_b, race);
            const auto [rp, op] = pip_counts(opp_b);
            alignas(32) float h0[256];
            alignas(32) float phi[64];

            if (!race) {
                if (!has_cont) {
                    cont_net_->save_stem_base(mover_board, cont_stem, cont_inp, false);
                    has_cont = true;
                }
                int resolved_h = parent_head;
                cont_net_->forward_board_delta(post_b, mover_board, cont_stem, cont_inp,
                                               parent_head, true,
                                               (parent_head < 0) ? &resolved_h : nullptr,
                                               nullptr, h0);
                const auto* ce = cont_net_->lookup_h0_cache(post_b);
                const int h_use = (parent_head >= 0) ? parent_head : resolved_h;
                build_phi_contact64(h0, ce ? ce->g44 : cont_inp, h_use, limits, rp, op, phi);
            } else {
                if (!has_race) {
                    race_net_->save_stem_base(mover_board, race_stem, race_inp, false);
                    has_race = true;
                }
                race_net_->forward_board_delta(post_b, mover_board, race_stem, race_inp,
                                               0, true, nullptr, nullptr, h0);
                const auto* re = race_net_->lookup_h0_cache(post_b);
                build_phi_race48(post_b, h0, re ? re->g44 : race_inp, limits, rp, op, phi);
            }
            const auto opp_cd = eval_cube_from_phi(opp_b, phi, limits, race, opp_ci, with_outcomes);
            out[i] = {
                post_b,
                -opp_cd.optimal_equity,
                0.0f,
                with_outcomes ? dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal) : CubefulOutcomes{}
            };
        }

        std::sort(out.begin(), out.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = out[0].equity;
        for (auto& m : out) m.equity_diff = m.equity - best_eq;
        return out;
    }

    // =========================================================================
    // N-Ply (2P, 3P, 4P) Pure Scalar-Cubeful Expectiminimax + PV CubefulOutcomes
    // =========================================================================
    void clear_search_cache() const {
        cache_gen_.fetch_add(1, std::memory_order_relaxed);
    }

    DirectCubeDecision evaluate_cube_nply(
        const Board& roller_board, const CubeInfo& roller_ci, int n_plies,
        bool with_outcomes = true) const
    {
        if (n_plies <= 1) return evaluate_cube_1ply(roller_board, roller_ci, with_outcomes);
        const int award = dcfn_detail::exact_board_award(roller_board);
        if (award != 0) return evaluate_cube_1ply(roller_board, roller_ci, with_outcomes);

        CubeInfo branches[3];
        int cci = 1;
        branches[0] = roller_ci;
        const bool legal = can_double(roller_ci);
        bool has_cap_bev = false;
        if (legal) {
            CubeInfo tk = roller_ci;
            tk.cube_value = 2 * roller_ci.cube_value;
            tk.owner = CubeOwner::OPPONENT;
            branches[cci++] = tk;
            if (roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci)) {
                CubeInfo bv = roller_ci;
                bv.cube_value = 4 * roller_ci.cube_value;
                bv.owner = CubeOwner::OPPONENT;
                branches[cci++] = bv;
                has_cap_bev = true;
            }
        }

        float vals[3]{};
        eval_nply_recursive(roller_board, branches, cci, n_plies, /*is_root_fixed=*/true, vals, 0);

        const bool is_match = !roller_ci.is_money();
        auto to_branch_eq = [&](float v, const CubeInfo& bc) -> float {
            if (!is_match) return v;
            return mwc2eq(v, bc.match.away1, bc.match.away2, bc.cube_value, bc.match.is_crawford);
        };

        const float nd_eq = to_branch_eq(vals[0], branches[0]);
        CubefulOutcomes o_nd{};
        std::array<float, 5> cl_nd{};
        const bool want_cl = with_outcomes && has_cubeless_head();
        if (with_outcomes) {
            o_nd = propagate_branch_outcomes_21(roller_board, branches[0], 2, want_cl ? &cl_nd : nullptr);
        }
        if (!legal) {
            DirectCubeDecision cd{nd_eq, nd_eq, 1.0f, nd_eq, false, true, false, o_nd, o_nd, o_nd};
            if (want_cl) {
                cd.has_cubeless = true;
                cd.probs = cl_nd;
                cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_nd, roller_ci);
            }
            return cd;
        }
        const float tk_eq = to_branch_eq(vals[1], branches[1]);
        CubefulOutcomes o_tk{};
        if (with_outcomes) {
            o_tk = propagate_branch_outcomes_21(roller_board, branches[1], 2);
        }
        const float bev_eq = has_cap_bev ? (4.0f * to_branch_eq(vals[2], branches[2]))
                                         : std::numeric_limits<float>::infinity();
        auto cd = dcfn_detail::combine_nd_take_direct(
            nd_eq, tk_eq, roller_ci, bev_eq,
            with_outcomes ? &o_nd : nullptr,
            with_outcomes ? &o_tk : nullptr);
        if (want_cl) {
            cd.has_cubeless = true;
            cd.probs = cl_nd;
            cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_nd, roller_ci);
        }
        return cd;
    }

    std::vector<DirectMoveEval> evaluate_checker_nply(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        int n_plies, int filter_max_moves = 5, float filter_threshold = 0.08f,
        bool with_outcomes = true,
        const std::vector<Board>* force_boards = nullptr) const
    {
        auto moves_1p = evaluate_checker_1ply(mover_board, die1, die2, mover_ci, with_outcomes);
        if (n_plies <= 1 || moves_1p.size() <= 1) return moves_1p;

        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        const int n = static_cast<int>(moves_1p.size());
        int n_surv = 0;
        for (int i = 0; i < n; ++i) {
            if (i == 0 || (n_surv < filter_max_moves && -moves_1p[i].equity_diff <= filter_threshold)) {
                ++n_surv;
            }
        }
        n_surv = std::max(std::min(2, n), n_surv);

        auto rescore_move = [&](int idx) {
            const Board opp_b = flip(moves_1p[idx].board);
            const GameResult over = check_game_over(opp_b);
            moves_1p[idx].eval_ply = static_cast<int16_t>(n_plies);
            if (over != GameResult::NOT_OVER) {
                moves_1p[idx].equity = -dcfn_detail::award_equity_norm(static_cast<int>(over), opp_ci);
                if (with_outcomes) {
                    moves_1p[idx].outcomes = dcfn_detail::flip_outcomes(
                        dcfn_detail::terminal_award_outcomes(static_cast<int>(over), opp_ci));
                    if (has_cubeless_head()) {
                        moves_1p[idx].has_cubeless = true;
                        moves_1p[idx].probs = dcfn_detail::flip_cubeless_probs(
                            dcfn_detail::terminal_cubeless_probs(static_cast<int>(over)));
                        moves_1p[idx].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(
                            moves_1p[idx].probs, mover_ci);
                    }
                }
                return;
            }
            const auto cd = evaluate_cube_nply(opp_b, opp_ci, n_plies, false);
            moves_1p[idx].equity = -cd.optimal_equity;
        };

        std::vector<bool> rescored(n, false);
        for (int i = 0; i < n_surv; ++i) {
            rescore_move(i);
            rescored[i] = true;
        }
        if (force_boards && !force_boards->empty()) {
            for (int i = n_surv; i < n; ++i) {
                for (const auto& fb : *force_boards) {
                    if (moves_1p[i].board == fb) {
                        rescore_move(i);
                        rescored[i] = true;
                        break;
                    }
                }
            }
        }

        while (true) {
            int best1 = 0, best2 = (n > 1 ? 1 : 0);
            if (n > 1 && moves_1p[1].equity > moves_1p[0].equity) std::swap(best1, best2);
            for (int i = 2; i < n; ++i) {
                if (moves_1p[i].equity > moves_1p[best1].equity) {
                    best2 = best1;
                    best1 = i;
                } else if (moves_1p[i].equity > moves_1p[best2].equity) {
                    best2 = i;
                }
            }
            int promote = -1;
            if (!rescored[best1]) promote = best1;
            else if (n > 1 && !rescored[best2]) promote = best2;
            if (promote < 0) break;
            rescore_move(promote);
            rescored[promote] = true;
        }

        if (with_outcomes) {
            const bool want_cl = is_v4_ && v4_.has_cubeless6;
            for (int i = 0; i < n; ++i) {
                if (!rescored[i]) continue;
                const Board opp_b = flip(moves_1p[i].board);
                if (check_game_over(opp_b) != GameResult::NOT_OVER) continue;
                std::array<float, 5> opp_cl{};
                const auto o_nd = propagate_branch_outcomes_21(opp_b, opp_ci, 2, want_cl ? &opp_cl : nullptr);
                if (want_cl) {
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(opp_cl);
                    moves_1p[i].has_cubeless = true;
                    moves_1p[i].probs = mv_p;
                    moves_1p[i].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                }
                if (!can_double(opp_ci)) {
                    moves_1p[i].outcomes = dcfn_detail::flip_outcomes(o_nd);
                } else {
                    const auto cd1 = evaluate_cube_1ply(opp_b, opp_ci, false);
                    if (!cd1.should_double) {
                        moves_1p[i].outcomes = dcfn_detail::flip_outcomes(o_nd);
                    } else if (!cd1.should_take) {
                        moves_1p[i].outcomes = dcfn_detail::flip_outcomes(dcfn_detail::pass_outcomes(opp_ci));
                    } else {
                        CubeInfo tk = opp_ci;
                        tk.cube_value = 2 * opp_ci.cube_value;
                        tk.owner = CubeOwner::OPPONENT;
                        const auto o_tk = propagate_branch_outcomes_21(opp_b, tk, 2);
                        const auto esc = cd1.is_beaver
                            ? dcfn_detail::escalate_beaver_outcomes(o_tk, opp_ci)
                            : dcfn_detail::escalate_take_outcomes(o_tk, opp_ci);
                        moves_1p[i].outcomes = dcfn_detail::flip_outcomes(esc);
                    }
                }
            }
        }

        std::sort(moves_1p.begin(), moves_1p.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = moves_1p[0].equity;
        for (auto& m : moves_1p) m.equity_diff = m.equity - best_eq;
        return moves_1p;
    }

    // =========================================================================
    // 1T, 2T, 3T & Full Rollouts (Direct Cubeful + VR + Monte-Carlo Outcomes!)
    // =========================================================================
    DirectCubeDecision evaluate_cube_rollout(
        const Board& roller_board,
        const CubeInfo& roller_ci,
        int level_code, // 1 = 1T, 2 = 2T, 3 = 3T, 0 = full/custom rollout
        int n_trials_override = 0,
        uint32_t seed = 42,
        int n_inner_threads = 1,
        int trunc_depth_override = -1,
        int dec_ply_override = -1,
        int late_ply_override = -1,
        int late_thresh_override = -1,
        int leaf_ply_override = -1) const
    {
        const int award = dcfn_detail::exact_board_award(roller_board);
        if (award != 0) return evaluate_cube_1ply(roller_board, roller_ci, true);

        const int default_trials = (level_code == 0) ? 1296 : ((level_code >= 2) ? 360 : 72);
        const int n_trials = (n_trials_override > 0) ? std::max(36, (n_trials_override / 36) * 36) : default_trials;
        int trunc_depth = (level_code == 0) ? 200 : ((level_code >= 2) ? 7 : 5);
        if (trunc_depth_override >= 0) trunc_depth = (trunc_depth_override == 0) ? 200 : trunc_depth_override;

        int dec_ply = (level_code >= 3) ? 3 : ((level_code == 2) ? 2 : 1);
        if (dec_ply_override > 0) dec_ply = dec_ply_override;

        int late_ply = (level_code >= 3) ? 2 : ((level_code == 0) ? dec_ply : 1);
        if (late_ply_override > 0) late_ply = late_ply_override;

        int late_thresh = (level_code >= 3) ? 2 : ((level_code == 0) ? 20 : 1);
        if (late_thresh_override >= 0) late_thresh = late_thresh_override;

        int leaf_ply = (level_code >= 3) ? 3 : ((level_code == 2) ? 2 : dec_ply);
        if (leaf_ply_override > 0) leaf_ply = leaf_ply_override;

        CubefulOutcomes o_nd{};
        std::array<float, 5> cl_nd{};
        const bool want_cl = has_cubeless_head();
        float se_nd = 0.0f;
        const float nd = rollout_branch_value(
            roller_board, roller_ci, n_trials, trunc_depth, dec_ply, late_ply, late_thresh, leaf_ply, seed,
            &o_nd, n_inner_threads, &se_nd, want_cl ? &cl_nd : nullptr);
        if (!can_double(roller_ci)) {
            DirectCubeDecision cd{nd, nd, 1.0f, nd, false, true, false, o_nd, o_nd, o_nd, se_nd, 0.0f};
            if (want_cl) {
                cd.has_cubeless = true;
                cd.probs = cl_nd;
                cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_nd, roller_ci);
            }
            return cd;
        }
        CubeInfo taken = roller_ci;
        taken.cube_value = 2 * roller_ci.cube_value;
        taken.owner = CubeOwner::OPPONENT;
        CubefulOutcomes o_tk{};
        float se_tk = 0.0f;
        const float tk = rollout_branch_value(
            roller_board, taken, n_trials, trunc_depth, dec_ply, late_ply, late_thresh, leaf_ply, seed, &o_tk, n_inner_threads, &se_tk);
        auto cd = dcfn_detail::combine_nd_take_direct(
            nd, tk, roller_ci, std::numeric_limits<float>::infinity(), &o_nd, &o_tk);
        cd.equity_nd_se = se_nd;
        if (roller_ci.is_money()) {
            cd.equity_dt_se = (cd.is_beaver ? 4.0f : 2.0f) * se_tk;
        } else {
            const auto& m = roller_ci.match;
            const float mwc_hi = eq2mwc(tk + se_tk, m.away1, m.away2, 2 * roller_ci.cube_value, m.is_crawford);
            const float dt_hi = mwc2eq(mwc_hi, m.away1, m.away2, roller_ci.cube_value, m.is_crawford);
            cd.equity_dt_se = std::abs(dt_hi - cd.equity_dt);
        }
        if (want_cl) {
            cd.has_cubeless = true;
            cd.probs = cl_nd;
            cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_nd, roller_ci);
        }
        return cd;
    }

    std::vector<DirectMoveEval> evaluate_checker_rollout(
        const Board& mover_board, int die1, int die2, const CubeInfo& mover_ci,
        int level_code, int n_trials_override = 0, uint32_t seed = 42,
        int filter_max_moves = 5, float filter_threshold = 0.08f,
        int n_inner_threads = 1,
        int trunc_depth_override = -1,
        int dec_ply_override = -1,
        int late_ply_override = -1,
        int late_thresh_override = -1,
        int leaf_ply_override = -1,
        const std::vector<Board>* force_boards = nullptr) const
    {
        const int screen_ply = (level_code >= 2 || level_code == 0) ? 2 : 1;
        auto moves = evaluate_checker_nply(mover_board, die1, die2, mover_ci, screen_ply, 8, 0.16f, true);
        if (moves.size() <= 1) return moves;

        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        const int n = static_cast<int>(moves.size());
        int n_surv = 0;
        for (int i = 0; i < n; ++i) {
            if (i == 0 || (n_surv < filter_max_moves && -moves[i].equity_diff <= filter_threshold)) {
                ++n_surv;
            }
        }
        n_surv = std::max(std::min(2, n), n_surv);

        std::vector<bool> to_roll(n, false);
        for (int i = 0; i < n_surv; ++i) to_roll[i] = true;
        if (force_boards && !force_boards->empty()) {
            for (int i = n_surv; i < n; ++i) {
                for (const auto& fb : *force_boards) {
                    if (moves[i].board == fb) { to_roll[i] = true; break; }
                }
            }
        }

        auto rollout_one = [&](int idx) {
            const Board opp_b = flip(moves[idx].board);
            const GameResult over = check_game_over(opp_b);
            moves[idx].eval_ply = 0; // Rollout
            if (over != GameResult::NOT_OVER) {
                moves[idx].equity = -dcfn_detail::award_equity_norm(static_cast<int>(over), opp_ci);
                moves[idx].outcomes = dcfn_detail::flip_outcomes(
                    dcfn_detail::terminal_award_outcomes(static_cast<int>(over), opp_ci));
                moves[idx].std_error = 0.0f;
                if (has_cubeless_head()) {
                    moves[idx].has_cubeless = true;
                    moves[idx].probs = dcfn_detail::flip_cubeless_probs(
                        dcfn_detail::terminal_cubeless_probs(static_cast<int>(over)));
                    moves[idx].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(
                        moves[idx].probs, mover_ci);
                }
                return;
            }
            const auto cd = evaluate_cube_rollout(
                opp_b, opp_ci, level_code, n_trials_override, seed, n_inner_threads,
                trunc_depth_override, dec_ply_override, late_ply_override, late_thresh_override, leaf_ply_override);
            moves[idx].equity = -cd.optimal_equity;
            moves[idx].outcomes = dcfn_detail::flip_outcomes(cd.outcomes_optimal);
            moves[idx].std_error = (!cd.should_double) ? cd.equity_nd_se : (cd.should_take ? cd.equity_dt_se : 0.0f);
            if (cd.has_cubeless) {
                const auto mv_p = dcfn_detail::flip_cubeless_probs(cd.probs);
                moves[idx].has_cubeless = true;
                moves[idx].probs = mv_p;
                moves[idx].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
            }
        };

        for (int i = 0; i < n; ++i) {
            if (to_roll[i]) rollout_one(i);
        }

        // Promote any stale filter-only move that floated into top 2!
        while (true) {
            int best1 = 0, best2 = (n > 1 ? 1 : 0);
            if (n > 1 && moves[1].equity > moves[0].equity) std::swap(best1, best2);
            for (int i = 2; i < n; ++i) {
                if (moves[i].equity > moves[best1].equity) { best2 = best1; best1 = i; }
                else if (moves[i].equity > moves[best2].equity) { best2 = i; }
            }
            int promote = -1;
            if (!to_roll[best1]) promote = best1;
            else if (n > 1 && !to_roll[best2]) promote = best2;
            if (promote < 0) break;
            rollout_one(promote);
            to_roll[promote] = true;
        }

        std::sort(moves.begin(), moves.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = moves[0].equity;
        for (auto& m : moves) m.equity_diff = m.equity - best_eq;
        return moves;
    }

private:
    static constexpr size_t SHARED_TT_SIZE = (1u << 18);
    static constexpr size_t SHARED_TT_MASK = SHARED_TT_SIZE - 1u;

    inline static std::atomic<uint64_t> next_id_{1};
    mutable std::atomic<uint64_t> cache_gen_{1};

    uint64_t engine_id_ = 0;
    DcfnHeader hdr_{};
    bool canonical_1ply_ = false;
    int bif_policy_ = 1; // Default Policy 1: BifurcateTop (proven Phase-1 optimal!)
    float bif_margin_ = 0.005f;

    bool is_v4_ = false;
    bool is_v5_ = false;
    dcfn_v4::UnifiedDcfnV4 v4_{};
    dcfn_v5::UnifiedDcfnV5 v5_{};
    std::shared_ptr<const HybridNNUENet> race_net_;
    std::shared_ptr<const HybridNNUENet> cont_net_;
    mutable std::vector<dcfn_detail::SharedCacheSlot> shared_tt_;

    std::vector<float> ct_w_T_, ct_b_;
    std::vector<float> rt_w_T_, rt_b_;
    std::vector<float> hyp_w1_, hyp_b1_, hyp_w2_, hyp_b2_;
    std::vector<float> hyp_w_cont_, hyp_b_cont_;
    std::vector<float> hyp_w_race_, hyp_b_race_;

    static inline float branch_eq_to_tree_val(float eq, const CubeInfo& ci) {
        if (ci.is_money()) return eq;
        return eq2mwc(eq, ci.match.away1, ci.match.away2, ci.cube_value, ci.match.is_crawford);
    }

    static inline float award_to_tree_val(int signed_award, const CubeInfo& ci) {
        if (ci.is_money()) {
            if (ci.jacoby_active() && !cube_is_dead(ci))
                return signed_award > 0 ? 1.0f : -1.0f;
            return static_cast<float>(signed_award);
        }
        return get_met_after(ci.match.away1, ci.match.away2,
                             ci.cube_value * std::abs(signed_award),
                             signed_award > 0, ci.match.is_crawford);
    }

    inline uint64_t search_cache_key(const Board& b, const CubeInfo* aci, int cci, int plies, bool is_root_fixed) const {
        uint64_t h = engine_id_ ^ (static_cast<uint64_t>(plies) * 0x9E3779B97F4A7C15ULL) ^ (is_root_fixed ? 0xF00DULL : 0xCAFEULL);
        h ^= (static_cast<uint64_t>(bif_policy_) << 24);
        for (int i = 0; i < 26; ++i) {
            h ^= static_cast<uint64_t>(b[i] + 32);
            h *= 0x100000001B3ULL;
        }
        for (int s = 0; s < cci; ++s) {
            const auto& c = aci[s];
            uint64_t ck = (c.cube_value <= 0) ? 0xDEADULL : dcfn_detail::context_key(0, c);
            h ^= ck + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
        return h ? h : 1ULL;
    }

    inline bool probe_shared_tt(uint64_t key, uint64_t gen, const Board& b, int plies, int cci, float* out_vals) const {
        if (cci > 16) return false;
        const auto& slot = shared_tt_[static_cast<size_t>(key) & SHARED_TT_MASK];
        const uint64_t s1 = slot.seq.load(std::memory_order_acquire);
        if ((s1 & 1ULL) || s1 == 0) return false;
        const uint64_t k = slot.key;
        const uint64_t g = slot.gen;
        const int16_t pl = slot.plies;
        const int16_t cc = slot.cci;
        const Board bd = slot.board;
        float tmp[16];
        for (int i = 0; i < cci; ++i) tmp[i] = slot.vals[i];
        const uint64_t s2 = slot.seq.load(std::memory_order_acquire);
        if (s1 != s2 || g != gen || k != key || pl != plies || cc != cci || bd != b) return false;
        std::memcpy(out_vals, tmp, static_cast<size_t>(cci) * sizeof(float));
        return true;
    }

    inline void store_shared_tt(uint64_t key, uint64_t gen, const Board& b, int plies, int cci, const float* vals) const {
        if (cci > 16) return;
        auto& slot = shared_tt_[static_cast<size_t>(key) & SHARED_TT_MASK];
        uint64_t cur = slot.seq.load(std::memory_order_relaxed);
        if (cur & 1ULL) return; // another thread currently writing this slot; skip without blocking
        if (!slot.seq.compare_exchange_strong(cur, cur + 1ULL, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
        slot.key = key;
        slot.gen = gen;
        slot.board = b;
        slot.plies = static_cast<int16_t>(plies);
        slot.cci = static_cast<int16_t>(cci);
        for (int i = 0; i < cci; ++i) slot.vals[i] = vals[i];
        slot.seq.store(cur + 2ULL, std::memory_order_release);
    }

    static inline uint64_t hash_post_board(const Board& b) {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int i = 0; i < 26; ++i) {
            h ^= static_cast<uint64_t>(b[i] + 32);
            h *= 0x100000001B3ULL;
        }
        return h ? h : 1ULL;
    }

    static inline std::vector<dcfn_detail::PhiCacheSlot>& tls_phi_table() {
        static constexpr size_t PHI_CACHE_SIZE = 8192;
        static thread_local std::vector<dcfn_detail::PhiCacheSlot> tbl;
        if (tbl.size() != PHI_CACHE_SIZE) tbl.resize(PHI_CACHE_SIZE);
        return tbl;
    }

    inline bool probe_phi_cache(const Board& post_b, float* __restrict phi_out) const {
        const uint64_t k = hash_post_board(post_b);
        auto& tbl = tls_phi_table();
        const auto& slot = tbl[static_cast<size_t>(k) & (tbl.size() - 1)];
        if (slot.engine_id == engine_id_ && slot.key == k && slot.post_b == post_b) {
            std::memcpy(phi_out, slot.phi, 64 * sizeof(float));
            return true;
        }
        return false;
    }

    inline void store_phi_cache(const Board& post_b, const float* __restrict phi_in) const {
        const uint64_t k = hash_post_board(post_b);
        auto& tbl = tls_phi_table();
        auto& slot = tbl[static_cast<size_t>(k) & (tbl.size() - 1)];
        slot.engine_id = engine_id_;
        slot.key = k;
        slot.post_b = post_b;
        std::memcpy(slot.phi, phi_in, 64 * sizeof(float));
    }

    inline void extract_post_phi(
        const Board& pre_b,
        const Board& post_b,
        const Board& opp_b,
        bool race,
        int parent_head,
        const ridge_detail::OutcomeLimits& limits,
        int rp, int op,
        float* __restrict cont_stem, float* __restrict cont_inp, bool& has_cont,
        float* __restrict race_stem, float* __restrict race_inp, bool& has_race,
        float* __restrict phi_out) const
    {
        const bool can_cache_phi = (parent_head < 0) || race;
        if (can_cache_phi && probe_phi_cache(post_b, phi_out)) {
            return;
        }
        alignas(32) float h0[256];
        if (!race) {
            if (!has_cont) {
                cont_net_->save_stem_base(pre_b, cont_stem, cont_inp, false);
                has_cont = true;
            }
            int resolved_h = parent_head;
            cont_net_->forward_board_delta(post_b, pre_b, cont_stem, cont_inp,
                                           parent_head, true,
                                           (parent_head < 0) ? &resolved_h : nullptr,
                                           nullptr, h0);
            const auto* ce = cont_net_->lookup_h0_cache(post_b);
            const int h_use = (parent_head >= 0) ? parent_head : resolved_h;
            build_phi_contact64(h0, ce ? ce->g44 : cont_inp, h_use, limits, rp, op, phi_out);
        } else {
            if (!has_race) {
                race_net_->save_stem_base(pre_b, race_stem, race_inp, false);
                has_race = true;
            }
            race_net_->forward_board_delta(post_b, pre_b, race_stem, race_inp,
                                           0, true, nullptr, nullptr, h0);
            const auto* re = race_net_->lookup_h0_cache(post_b);
            build_phi_race48(post_b, h0, re ? re->g44 : race_inp, limits, rp, op, phi_out);
        }
        if (can_cache_phi) {
            store_phi_cache(post_b, phi_out);
        }
    }

    // Fast principal-variation 21-roll CubefulOutcomes (+ optional 5-way cubeless) propagation for N-ply decisions
    CubefulOutcomes propagate_branch_outcomes_21(
        const Board& board, const CubeInfo& branch_ci, int plies_rem,
        std::array<float, 5>* out_cl_probs = nullptr) const
    {
        const int award = dcfn_detail::exact_board_award(board);
        if (award != 0 || plies_rem <= 1) {
            const auto cd1 = evaluate_cube_1ply(board, branch_ci, true);
            if (out_cl_probs && cd1.has_cubeless) *out_cl_probs = cd1.probs;
            return cd1.outcomes_nd;
        }

        if (is_v4_ || is_v5_) {
            const CubeInfo opp_ci = flip_cube_perspective(branch_ci);
            CubefulOutcomes acc{};
            acc.start_cube = std::max(1, branch_ci.cube_value);
            acc.start_owner = dcfn_detail::owner_to_code(branch_ci.owner);
            std::array<float, 5> acc_cl{};
            float rb_eq[21]{};
            Board rb_post[21]{};
            uint8_t rb_has[21]{};
            if (is_v5_) {
                eval_v5_21rolls(board, branch_ci, nullptr, rb_eq, rb_post, rb_has);
            } else {
                eval_v4_21rolls(board, branch_ci, nullptr, rb_eq, rb_post, rb_has);
            }
            for (int r = 0; r < 21; ++r) {
                const float w = static_cast<float>(dcfn_detail::ROLLS_21[r].weight) * (1.0f / 36.0f);
                const Board next_opp_b = rb_has[r] ? flip(rb_post[r]) : flip(board);
                const auto opp_cd = (plies_rem - 1 <= 1)
                    ? evaluate_cube_1ply(next_opp_b, opp_ci, true)
                    : evaluate_cube_nply(next_opp_b, opp_ci, plies_rem - 1, true);
                const auto mover_o = dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal);
                for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) acc.p[k] += w * mover_o.p[k];
                if (out_cl_probs && opp_cd.has_cubeless) {
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(opp_cd.probs);
                    for (int k = 0; k < 5; ++k) acc_cl[k] += w * mv_p[k];
                }
            }
            if (out_cl_probs) {
                dcfn_detail::clamp_cubeless_probs(acc_cl);
                *out_cl_probs = acc_cl;
            }
            return acc;
        }

        const CubeInfo opp_ci = flip_cube_perspective(branch_ci);
        CubefulOutcomes acc{};
        acc.start_cube = std::max(1, branch_ci.cube_value);
        acc.start_owner = dcfn_detail::owner_to_code(branch_ci.owner);
        std::vector<Board> cands;
        cands.reserve(32);

        alignas(32) float cont_stem[1024], cont_inp[160]{};
        alignas(32) float race_stem[1024], race_inp[160]{};
        bool has_cont = false, has_race = false;
        const bool pre_race = is_race(board);
        const int parent_head = (!pre_race && !canonical_1ply_) ? select_contact_head(board) : -1;

        for (int r = 0; r < 21; ++r) {
            const auto& roll = dcfn_detail::ROLLS_21[r];
            const float w = static_cast<float>(roll.weight) * (1.0f / 36.0f);
            cands.clear();
            possible_boards_unsorted(board, roll.d1, roll.d2, cands);

            CubefulOutcomes mover_o{};
            if (cands.empty()) {
                const Board opp_b = flip(board);
                const auto opp_cd = (plies_rem - 1 <= 1)
                    ? evaluate_cube_1ply(opp_b, opp_ci, true)
                    : evaluate_cube_nply(opp_b, opp_ci, plies_rem - 1, true);
                mover_o = dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal);
            } else {
                int best_c = 0;
                float best_eq = -1e30f;
                alignas(32) float best_phi[64]{};
                ridge_detail::OutcomeLimits best_lim{};
                bool best_rc = false;
                bool best_is_term = false;

                for (int c = 0, nc = static_cast<int>(cands.size()); c < nc; ++c) {
                    const Board& post_b = cands[c];
                    const Board opp_b = flip(post_b);
                    const GameResult over = check_game_over(opp_b);
                    int aw = static_cast<int>(over);
                    if (!aw) aw = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
                    if (aw != 0) {
                        const auto cd_t = evaluate_cube_1ply(opp_b, opp_ci, false);
                        const float v = -cd_t.optimal_equity;
                        if (v > best_eq) {
                            best_eq = v;
                            best_c = c;
                            best_is_term = true;
                        }
                        continue;
                    }
                    const bool rc = is_race(post_b);
                    const auto lim = ridge_detail::outcome_limits(opp_b, rc);
                    const auto [rp, op] = pip_counts(opp_b);
                    alignas(32) float phi[64];
                    extract_post_phi(board, post_b, opp_b, rc, parent_head, lim, rp, op,
                                     cont_stem, cont_inp, has_cont, race_stem, race_inp, has_race, phi);
                    const auto cd_c = eval_cube_from_phi(opp_b, phi, lim, rc, opp_ci, false);
                    const float v = -cd_c.optimal_equity;
                    if (v > best_eq) {
                        best_eq = v;
                        best_c = c;
                        best_is_term = false;
                        best_lim = lim;
                        best_rc = rc;
                        std::memcpy(best_phi, phi, 64 * sizeof(float));
                    }
                }

                const Board best_opp_b = flip(cands[best_c]);
                if (plies_rem - 1 <= 1) {
                    const auto opp_cd = best_is_term
                        ? evaluate_cube_1ply(best_opp_b, opp_ci, true)
                        : eval_cube_from_phi(best_opp_b, best_phi, best_lim, best_rc, opp_ci, true);
                    mover_o = dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal);
                } else {
                    const auto opp_cd = evaluate_cube_nply(best_opp_b, opp_ci, plies_rem - 1, true);
                    mover_o = dcfn_detail::flip_outcomes(opp_cd.outcomes_optimal);
                }
            }
            for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) acc.p[k] += w * mover_o.p[k];
        }
        return acc;
    }

    // Pure scalar-cubeful expectiminimax recursion (zero probabilities, lock-free shared TT!)
    void eval_nply_recursive(
        const Board& board,
        const CubeInfo* aci_in,
        int cci,
        int plies,
        bool is_root_fixed,
        float* out_vals,
        int depth_idx) const
    {
        const uint64_t cur_gen = cache_gen_.load(std::memory_order_relaxed);
        const bool can_memo = (cci <= 16);
        uint64_t key = 0;
        if (can_memo) {
            key = search_cache_key(board, aci_in, cci, plies, is_root_fixed);
            if (probe_shared_tt(key, cur_gen, board, plies, cci, out_vals)) {
                return;
            }
        }

        CubeInfo exp_aci[24];
        int exp_cci = 0;
        if (is_root_fixed) {
            // Root branches are fixed (ND / DT / optional capped beaver): omit dead -1 padding slots
            // so child levels stay compact (cci=2 -> 2 -> 4 -> 8) and hit shared_tt_ cleanly!
            exp_cci = cci;
            for (int i = 0; i < cci; ++i) {
                if (aci_in[i].cube_value > 0) {
                    exp_aci[i] = flip_cube_perspective(aci_in[i]);
                } else {
                    exp_aci[i].cube_value = -1;
                }
            }
        } else {
            exp_cci = 2 * cci;
            for (int i = 0; i < cci; ++i) {
                if (aci_in[i].cube_value > 0) {
                    exp_aci[2 * i] = flip_cube_perspective(aci_in[i]);
                } else {
                    exp_aci[2 * i].cube_value = -1;
                }
                if (aci_in[i].cube_value > 0 && can_double(aci_in[i])) {
                    CubeInfo dt = aci_in[i];
                    dt.cube_value = 2 * aci_in[i].cube_value;
                    dt.owner = CubeOwner::OPPONENT;
                    exp_aci[2 * i + 1] = flip_cube_perspective(dt);
                    if (dt.is_money() && dt.max_cube_value > 0 && can_beaver(aci_in[i])) {
                        CubeInfo bv = aci_in[i];
                        bv.cube_value = 4 * aci_in[i].cube_value;
                        bv.owner = CubeOwner::OPPONENT;
                        exp_aci[exp_cci++] = flip_cube_perspective(bv);
                    }
                } else {
                    exp_aci[2 * i + 1].cube_value = -1;
                }
            }
        }

        const bool is_money = aci_in[0].is_money();
        float sum_cf[24]{};

        struct DepthStem {
            alignas(32) float cont_stem[1024], cont_inp[160];
            alignas(32) float race_stem[1024], race_inp[160];
            bool has_cont = false, has_race = false;
        };
        static thread_local std::array<DepthStem, 16> tls_stems;
        DepthStem local_stem{};
        DepthStem& ds = (depth_idx < 16) ? tls_stems[depth_idx] : local_stem;
        ds.has_cont = false;
        ds.has_race = false;

        const bool pre_race = is_race(board);
        const int parent_head = (!pre_race && !canonical_1ply_) ? select_contact_head(board) : -1;
        static PubEval pubeval_filter;
        // Never PubEval-prune root nodes (preserves full 2-ply & root 3P/4P NN accuracy!);
        // apply fast keep=4 prefiltering only on deep interior contact nodes (!is_root_fixed) of >=3-ply trees!
        const bool deep_interior = (!is_root_fixed) && !pre_race;
        const int pf_thresh = deep_interior ? 5 : 999;
        const int pf_keep = 4;

        CubeInfo prim_mover_ci = aci_in[0];
        for (int i = 0; i < cci; ++i) {
            if (aci_in[i].cube_value > 0) { prim_mover_ci = aci_in[i]; break; }
        }

        // Precompute DCFN v4 parent Layer-0 pre-activations once across all 21 rolls when at leaf ply!
        struct V4SlotUidPair { int16_t sl; int32_t uid; };
        struct V4DepthScratch {
            alignas(64) float par224[dcfn_v4::IN_DIM]{};
            alignas(64) float par_glob101[dcfn_v5::GLOB_DIM]{};
            int par_bar_off4[4]{};
            alignas(64) float p0_board[dcfn_v4::MAX_HID]{};
            alignas(64) float p0_slot[24][dcfn_v4::MAX_HID]{};
            const dcfn_v5::CompiledCtxV5* v5_cctx_ptr[24]{};
            alignas(64) float act0_batch[64 * dcfn_v4::MAX_HID]{};
            std::vector<Board> uniq_post;
            std::vector<ridge_detail::OutcomeLimits> uniq_limits;
            std::vector<int> uniq_award;
            std::vector<uint8_t> uniq_over;
            std::vector<float> uniq_x_board;
            std::vector<float> uniq_p0_board;
            std::vector<float> uniq_phase16;
            std::vector<int32_t> roll_uids;
            std::vector<float> dyn_act0;
            std::vector<float> dyn_phase16;
            std::vector<const dcfn_v5::CompiledCtxV5*> dyn_ctx_ptrs;
            std::vector<float> dyn_raw_v;
            std::vector<V4SlotUidPair> dyn_pairs;
            std::vector<float> slot_uid_eq;
            std::vector<uint8_t> slot_uid_done;
        };
        static thread_local std::vector<V4DepthScratch> tls_v4_depth;
        if (tls_v4_depth.size() < 16) tls_v4_depth.resize(16);
        std::unique_ptr<V4DepthScratch> heap_v4_scratch;
        if (depth_idx >= 16) heap_v4_scratch = std::make_unique<V4DepthScratch>();
        V4DepthScratch& v4s = (depth_idx < 16) ? tls_v4_depth[depth_idx] : *heap_v4_scratch;

        float (&v4_par224)[dcfn_v4::IN_DIM] = v4s.par224;
        float (&v4_p0_board)[dcfn_v4::MAX_HID] = v4s.p0_board;
        auto& v4_p0_slot = v4s.p0_slot;
        bool v4_slot_ready[24]{};
        const bool use_v4_leaf = is_v4_ || is_v5_;
        const int v4_in_dim = v4_.in_dim;
        const int v4_bdim = v4_.board_dim;
        int v4_base_front = 0;
        const float* v4_base_aux80 = nullptr;
        if (use_v4_leaf && (plies - 1 <= 1)) {
            const Board par_opp_b = flip(board);
            if (is_v5_) {
                dcfn_v5::encode_glob101_impl(par_opp_b, board, nullptr, nullptr, 0, v4s.par_glob101, nullptr, &v4_base_front);
                if (!pre_race) v4_base_aux80 = v4s.par_glob101 + 7;
                v5_.compute_board_stem_preact(board, v4s.par_glob101, v4_p0_board, v4s.par_bar_off4);
                for (int s = 0; s < exp_cci; ++s) {
                    if (exp_aci[s].cube_value <= 0) continue;
                    v4s.v5_cctx_ptr[s] = &get_compiled_ctx_v5(exp_aci[s], can_double(exp_aci[s]), false);
                    v4_slot_ready[s] = true;
                }
            } else {
                if (v4_in_dim == dcfn_v4::IN_DIM_320) {
                    dcfn_v4::encode_board297_impl(par_opp_b, board, nullptr, nullptr, 0, v4_par224, &v4_base_front);
                    if (!pre_race) {
                        v4_base_aux80 = v4_par224 + 203;
                    }
                } else {
                    dcfn_v4::encode_board201(par_opp_b, v4_par224);
                }
                v4_.accum_layer0_preact(v4_par224, 0, v4_bdim, v4_p0_board, true);
                for (int s = 0; s < exp_cci; ++s) {
                    if (exp_aci[s].cube_value <= 0) continue;
                    float ctx23[dcfn_v4::IN_CTX_DIM];
                    dcfn_v4::encode_ctx23(exp_aci[s], can_double(exp_aci[s]), dcfn_detail::universal_payoff_psi20, ctx23);
                    alignas(64) float tmp_in[dcfn_v4::IN_DIM]{};
                    std::memcpy(tmp_in + v4_bdim, ctx23, sizeof(ctx23));
                    std::memcpy(v4_p0_slot[s], v4_p0_board, static_cast<size_t>(v4_.H0_pad) * sizeof(float));
                    v4_.accum_layer0_preact(tmp_in, v4_bdim, v4_in_dim, v4_p0_slot[s], false);
                    v4_slot_ready[s] = true;
                }
            }
        }

        std::vector<Board> cands;
        std::vector<Board> filtered;
        cands.reserve(32);

        if (use_v4_leaf && (plies - 1 <= 1)) {
            // Cross-roll post-move board deduplication + single fused 21-roll BLIS leaf batch!
            static constexpr size_t DEDUP_SZ = 1024;
            uint64_t ht_key[DEDUP_SZ]{};
            int32_t ht_uid[DEDUP_SZ];

            v4s.uniq_post.clear();
            v4s.uniq_limits.clear();
            v4s.uniq_award.clear();
            v4s.uniq_over.clear();
            v4s.roll_uids.clear();

            int roll_off[22]{};
            bool roll_no_moves[21]{};

            for (int r = 0; r < 21; ++r) {
                roll_off[r] = static_cast<int>(v4s.roll_uids.size());
                const auto& roll = dcfn_detail::ROLLS_21[r];
                cands.clear();
                possible_boards_unsorted(board, roll.d1, roll.d2, cands);
                const int n_cand = static_cast<int>(cands.size());
                if (n_cand == 0) {
                    roll_no_moves[r] = true;
                    continue;
                }
                const std::vector<Board>* eval_set = &cands;
                if (n_cand > pf_thresh) {
                    std::pair<double, int> sc[64];
                    const int nc = std::min(n_cand, 64);
                    for (int c = 0; c < nc; ++c) {
                        const GameResult gr = check_game_over(cands[c]);
                        const double eq = (gr != GameResult::NOT_OVER) ? 1e30 : pubeval_filter.evaluate(cands[c], pre_race);
                        sc[c] = {-eq, c};
                    }
                    const int keep = std::min(pf_keep, nc);
                    std::partial_sort(sc, sc + keep, sc + nc);
                    filtered.clear();
                    for (int k = 0; k < keep; ++k) filtered.push_back(cands[sc[k].second]);
                    eval_set = &filtered;
                }

                for (const Board& post_b : *eval_set) {
                    const uint64_t hk = dcfn_detail::hash_board26_fast(post_b);
                    size_t idx = static_cast<size_t>(hk) & (DEDUP_SZ - 1u);
                    int32_t uid = -1;
                    while (ht_key[idx] != 0ULL) {
                        if (ht_key[idx] == hk && v4s.uniq_post[static_cast<size_t>(ht_uid[idx])] == post_b) {
                            uid = ht_uid[idx];
                            break;
                        }
                        idx = (idx + 1u) & (DEDUP_SZ - 1u);
                    }
                    if (uid < 0) {
                        uid = static_cast<int32_t>(v4s.uniq_post.size());
                        if (uid < 768) {
                            ht_key[idx] = hk;
                            ht_uid[idx] = uid;
                        }
                        v4s.uniq_post.push_back(post_b);
                        const Board opp_b = flip(post_b);
                        const GameResult over = check_game_over(opp_b);
                        const bool is_over = (over != GameResult::NOT_OVER);
                        int aw = static_cast<int>(over);
                        if (!aw) aw = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
                        v4s.uniq_award.push_back(aw);
                        v4s.uniq_over.push_back(is_over ? 1 : 0);

                        if (aw == 0) {
                            const bool rc = is_race(post_b);
                            v4s.uniq_limits.push_back(ridge_detail::outcome_limits(opp_b, rc));
                            if (is_v5_) {
                                const size_t need_p0 = static_cast<size_t>(uid + 1) * static_cast<size_t>(v5_.S2);
                                if (v4s.uniq_p0_board.size() < need_p0) {
                                    v4s.uniq_p0_board.resize(std::max(need_p0, static_cast<size_t>(256 * v5_.S2)));
                                }
                                const size_t need_ph = static_cast<size_t>(uid + 1) * static_cast<size_t>(dcfn_v5::PHASE_DIM);
                                if (v4s.uniq_phase16.size() < need_ph) {
                                    v4s.uniq_phase16.resize(std::max(need_ph, static_cast<size_t>(256 * dcfn_v5::PHASE_DIM)));
                                }
                                alignas(64) float child_g101[dcfn_v5::GLOB_DIM];
                                dcfn_v5::encode_glob101_impl(opp_b, post_b,
                                                             v4_base_aux80 ? &board : nullptr,
                                                             v4_base_aux80, v4_base_front, child_g101);
                                float* p0_u = v4s.uniq_p0_board.data() + static_cast<size_t>(uid) * static_cast<size_t>(v5_.S2);
                                std::memcpy(p0_u, v4_p0_board, static_cast<size_t>(v5_.S2) * sizeof(float));
                                v5_.compute_board_stem_delta(board, v4s.par_bar_off4, v4s.par_glob101, post_b, child_g101, p0_u);
                                std::memcpy(v4s.uniq_phase16.data() + static_cast<size_t>(uid) * dcfn_v5::PHASE_DIM,
                                            child_g101, dcfn_v5::PHASE_DIM * sizeof(float));
                            } else {
                                const size_t need_xb = static_cast<size_t>(uid + 1) * static_cast<size_t>(v4_bdim);
                                if (v4s.uniq_x_board.size() < need_xb) {
                                    v4s.uniq_x_board.resize(std::max(need_xb, static_cast<size_t>(256 * v4_bdim)));
                                }
                                float* xb = v4s.uniq_x_board.data() + static_cast<size_t>(uid) * static_cast<size_t>(v4_bdim);
                                if (v4_in_dim == dcfn_v4::IN_DIM_320) {
                                    dcfn_v4::encode_board297_impl(opp_b, post_b,
                                                                  v4_base_aux80 ? &board : nullptr,
                                                                  v4_base_aux80, v4_base_front, xb);
                                } else {
                                    dcfn_v4::encode_board201(opp_b, xb);
                                }
                            }
                        } else {
                            v4s.uniq_limits.push_back({});
                        }
                    }
                    v4s.roll_uids.push_back(uid);
                }
            }
            roll_off[21] = static_cast<int>(v4s.roll_uids.size());

            auto find_exp_slot = [&](const CubeInfo& o_ci) -> int {
                for (int s = 0; s < exp_cci; ++s) {
                    if (exp_aci[s].cube_value == o_ci.cube_value &&
                        exp_aci[s].owner == o_ci.owner &&
                        exp_aci[s].jacoby_active() == o_ci.jacoby_active())
                    {
                        return s;
                    }
                }
                return 23;
            };

            CubeInfo slot_ci[24]{};
            for (int s = 0; s < exp_cci; ++s) slot_ci[s] = exp_aci[s];

            int canon_sl[24];
            for (int s = 0; s < exp_cci; ++s) {
                canon_sl[s] = (exp_aci[s].cube_value > 0) ? find_exp_slot(exp_aci[s]) : -1;
            }

            const CubeInfo prim_o_ci = flip_cube_perspective(prim_mover_ci);
            const int prim_sl = find_exp_slot(prim_o_ci);
            if (prim_sl == 23 && !v4_slot_ready[23]) {
                slot_ci[23] = prim_o_ci;
                if (is_v5_) {
                    v4s.v5_cctx_ptr[23] = &get_compiled_ctx_v5(prim_o_ci, can_double(prim_o_ci), false);
                } else {
                    float ctx23[dcfn_v4::IN_CTX_DIM];
                    dcfn_v4::encode_ctx23(prim_o_ci, can_double(prim_o_ci), dcfn_detail::universal_payoff_psi20, ctx23);
                    alignas(64) float tmp_in[dcfn_v4::IN_DIM]{};
                    std::memcpy(tmp_in + v4_bdim, ctx23, sizeof(ctx23));
                    std::memcpy(v4_p0_slot[23], v4_p0_board, static_cast<size_t>(v4_.H0_pad) * sizeof(float));
                    v4_.accum_layer0_preact(tmp_in, v4_bdim, v4_in_dim, v4_p0_slot[23], false);
                }
                v4_slot_ready[23] = true;
            }

            const int n_uniq = static_cast<int>(v4s.uniq_post.size());
            if (n_uniq > 0) {
                const size_t grid_sz = 24u * static_cast<size_t>(n_uniq);
                if (v4s.slot_uid_eq.size() < grid_sz) v4s.slot_uid_eq.resize(grid_sz);
                v4s.slot_uid_done.assign(grid_sz, 0);

                auto exact_mover_eq = [&](int uid, const CubeInfo& o_ci) -> float {
                    const int aw = v4s.uniq_award[static_cast<size_t>(uid)];
                    if (v4s.uniq_over[static_cast<size_t>(uid)]) {
                        return -dcfn_detail::award_equity_norm(aw, o_ci);
                    }
                    CubeInfo tk = o_ci;
                    tk.cube_value = 2 * o_ci.cube_value;
                    tk.owner = CubeOwner::OPPONENT;
                    return -dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(aw, o_ci),
                        dcfn_detail::award_equity_norm(aw, tk),
                        o_ci).optimal_equity;
                };

                const bool allow_bif_node = (
                    bif_policy_ == 2 ||
                    bif_policy_ == 3 ||
                    (bif_policy_ == 1 && is_root_fixed)
                ) && (exp_cci > 1);

                bool need_full_sl[24]{};
                need_full_sl[prim_sl] = true;
                if (allow_bif_node) {
                    for (int s = 0; s < exp_cci; ++s) {
                        if (canon_sl[s] >= 0) need_full_sl[canon_sl[s]] = true;
                    }
                }

                // Batch 1: Evaluate all unique non-terminal candidates for ranking slots in ONE fused call!
                const int H0 = is_v5_ ? v5_.S : v4_.H0_pad;
                v4s.dyn_pairs.clear();
                for (int sl = 0; sl < 24; ++sl) {
                    if (!need_full_sl[sl]) continue;
                    const CubeInfo& o_ci = slot_ci[sl];
                    for (int uid = 0; uid < n_uniq; ++uid) {
                        const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
                        if (v4s.uniq_award[static_cast<size_t>(uid)] != 0) {
                            v4s.slot_uid_eq[gidx] = exact_mover_eq(uid, o_ci);
                            v4s.slot_uid_done[gidx] = 1;
                        } else {
                            v4s.dyn_pairs.push_back({static_cast<int16_t>(sl), uid});
                        }
                    }
                }

                auto run_fused_pairs = [&]() {
                    const int nb = static_cast<int>(v4s.dyn_pairs.size());
                    if (nb <= 0) return;
                    if (v4s.dyn_act0.size() < static_cast<size_t>(nb) * static_cast<size_t>(H0)) {
                        v4s.dyn_act0.resize(static_cast<size_t>(std::max(64, nb)) * static_cast<size_t>(H0));
                    }
                    if (static_cast<int>(v4s.dyn_raw_v.size()) < nb) {
                        v4s.dyn_raw_v.resize(std::max(64, nb));
                    }
                    if (is_v5_) {
                        if (v4s.dyn_phase16.size() < static_cast<size_t>(nb) * dcfn_v5::PHASE_DIM) {
                            v4s.dyn_phase16.resize(static_cast<size_t>(std::max(64, nb)) * dcfn_v5::PHASE_DIM);
                        }
                        if (static_cast<int>(v4s.dyn_ctx_ptrs.size()) < nb) {
                            v4s.dyn_ctx_ptrs.resize(static_cast<size_t>(std::max(64, nb)));
                        }
                        alignas(64) float z_tmp[dcfn_v5::MAX_STEM_2S];
                        for (int j = 0; j < nb; ++j) {
                            const int sl = v4s.dyn_pairs[static_cast<size_t>(j)].sl;
                            const int uid = v4s.dyn_pairs[static_cast<size_t>(j)].uid;
                            std::memcpy(z_tmp,
                                        v4s.uniq_p0_board.data() + static_cast<size_t>(uid) * static_cast<size_t>(v5_.S2),
                                        static_cast<size_t>(v5_.S2) * sizeof(float));
                            dcfn_v5::UnifiedDcfnV5::vec_add_inplace(z_tmp, v4s.v5_cctx_ptr[sl]->stem_ctx_b, v5_.S2);
                            dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(
                                z_tmp, v5_.S, v4s.dyn_act0.data() + static_cast<size_t>(j) * static_cast<size_t>(v5_.S));
                            std::memcpy(v4s.dyn_phase16.data() + static_cast<size_t>(j) * dcfn_v5::PHASE_DIM,
                                        v4s.uniq_phase16.data() + static_cast<size_t>(uid) * dcfn_v5::PHASE_DIM,
                                        dcfn_v5::PHASE_DIM * sizeof(float));
                            v4s.dyn_ctx_ptrs[static_cast<size_t>(j)] = v4s.v5_cctx_ptr[sl];
                        }
                        v5_.forward_from_h0(v4s.dyn_act0.data(), v4s.dyn_phase16.data(),
                                            nullptr, v4s.dyn_ctx_ptrs.data(), nb, v4s.dyn_raw_v.data(), nullptr);
                    } else {
                        for (int j = 0; j < nb; ++j) {
                            const int sl = v4s.dyn_pairs[static_cast<size_t>(j)].sl;
                            const int uid = v4s.dyn_pairs[static_cast<size_t>(j)].uid;
                            const float* xb = v4s.uniq_x_board.data() + static_cast<size_t>(uid) * static_cast<size_t>(v4_bdim);
                            v4_.layer0_from_delta(v4_p0_slot[sl], v4_par224, xb, v4_bdim,
                                                  v4s.dyn_act0.data() + static_cast<size_t>(j) * static_cast<size_t>(H0));
                        }
                        v4_.forward_from_layer(1, v4s.dyn_act0.data(), H0, nb, v4s.dyn_raw_v.data(), nullptr);
                    }
                    for (int j = 0; j < nb; ++j) {
                        const int sl = v4s.dyn_pairs[static_cast<size_t>(j)].sl;
                        const int uid = v4s.dyn_pairs[static_cast<size_t>(j)].uid;
                        const auto bnds = dcfn_detail::structural_bounds(v4s.uniq_limits[static_cast<size_t>(uid)], slot_ci[sl]);
                        const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(v4s.dyn_raw_v[static_cast<size_t>(j)]);
                        const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
                        v4s.slot_uid_eq[gidx] = -opp_v;
                        v4s.slot_uid_done[gidx] = 1;
                    }
                };
                run_fused_pairs();

                // Select winning uid per (roll, slot) and collect any secondary (sl, chosen_uid) pairs for Batch 2
                int32_t roll_pick_uid[21][24];
                v4s.dyn_pairs.clear();
                for (int r = 0; r < 21; ++r) {
                    if (roll_no_moves[r]) continue;
                    const int c0 = roll_off[r];
                    const int c1 = roll_off[r + 1];
                    const int n_eval = c1 - c0;

                    int prim_best_c = 0;
                    if (n_eval > 1) {
                        float best_v = -1e30f;
                        const size_t base_p = static_cast<size_t>(prim_sl) * static_cast<size_t>(n_uniq);
                        for (int c = 0; c < n_eval; ++c) {
                            const int32_t uid = v4s.roll_uids[static_cast<size_t>(c0 + c)];
                            const float v = v4s.slot_uid_eq[base_p + static_cast<size_t>(uid)];
                            if (v > best_v) { best_v = v; prim_best_c = c; }
                        }
                    }
                    const int32_t prim_uid = v4s.roll_uids[static_cast<size_t>(c0 + prim_best_c)];

                    const bool allow_bif = (n_eval > 1) && allow_bif_node;
                    for (int s = 0; s < exp_cci; ++s) {
                        const int sl = canon_sl[s];
                        if (sl < 0) { roll_pick_uid[r][s] = -1; continue; }
                        int32_t chosen_uid = prim_uid;
                        if (allow_bif && sl != prim_sl) {
                            const size_t base_s = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq);
                            int sec_best_c = 0;
                            float best_v = -1e30f;
                            float val_at_prim = -1e30f;
                            for (int c = 0; c < n_eval; ++c) {
                                const int32_t uid = v4s.roll_uids[static_cast<size_t>(c0 + c)];
                                const float v = v4s.slot_uid_eq[base_s + static_cast<size_t>(uid)];
                                if (c == prim_best_c) val_at_prim = v;
                                if (v > best_v) { best_v = v; sec_best_c = c; }
                            }
                            if (bif_policy_ == 3 && sec_best_c != prim_best_c && (best_v - val_at_prim) < bif_margin_) {
                                sec_best_c = prim_best_c;
                            }
                            chosen_uid = v4s.roll_uids[static_cast<size_t>(c0 + sec_best_c)];
                        }
                        roll_pick_uid[r][s] = chosen_uid;

                        const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(chosen_uid);
                        if (v4s.slot_uid_done[gidx] == 0) {
                            if (v4s.uniq_award[static_cast<size_t>(chosen_uid)] != 0) {
                                v4s.slot_uid_eq[gidx] = exact_mover_eq(chosen_uid, slot_ci[sl]);
                                v4s.slot_uid_done[gidx] = 1;
                            } else {
                                v4s.slot_uid_done[gidx] = 2; // scheduled in Batch 2
                                v4s.dyn_pairs.push_back({static_cast<int16_t>(sl), chosen_uid});
                            }
                        }
                    }
                }

                // Batch 2: Evaluate all secondary-slot winning moves in ONE fused call!
                run_fused_pairs();

                // Accumulate 21-roll expectation across all exp_cci slots
                for (int r = 0; r < 21; ++r) {
                    const float w = static_cast<float>(dcfn_detail::ROLLS_21[r].weight);
                    if (roll_no_moves[r]) {
                        float roll_cf[24]{};
                        eval_leaf_slots(board, flip(board), exp_aci, exp_cci, parent_head, ds, roll_cf);
                        for (int s = 0; s < exp_cci; ++s) {
                            if (exp_aci[s].cube_value <= 0) continue;
                            sum_cf[s] += w * (is_money ? -roll_cf[s] : (1.0f - roll_cf[s]));
                        }
                        continue;
                    }
                    for (int s = 0; s < exp_cci; ++s) {
                        const int sl = canon_sl[s];
                        if (sl < 0) continue;
                        const int32_t uid = roll_pick_uid[r][s];
                        float roll_val = 0.0f;
                        if (v4s.uniq_over[static_cast<size_t>(uid)]) {
                            roll_val = award_to_tree_val(v4s.uniq_award[static_cast<size_t>(uid)], exp_aci[s]);
                        } else {
                            const size_t gidx = static_cast<size_t>(sl) * static_cast<size_t>(n_uniq) + static_cast<size_t>(uid);
                            const float opp_opt = -v4s.slot_uid_eq[gidx];
                            roll_val = branch_eq_to_tree_val(opp_opt, exp_aci[s]);
                        }
                        sum_cf[s] += w * (is_money ? -roll_val : (1.0f - roll_val));
                    }
                }
            } else {
                // All 21 rolls had no legal moves
                float roll_cf[24]{};
                eval_leaf_slots(board, flip(board), exp_aci, exp_cci, parent_head, ds, roll_cf);
                for (int s = 0; s < exp_cci; ++s) {
                    if (exp_aci[s].cube_value <= 0) continue;
                    sum_cf[s] = 36.0f * (is_money ? -roll_cf[s] : (1.0f - roll_cf[s]));
                }
            }
        } else {

        struct CandLatent {
            Board opp_b;
            ridge_detail::OutcomeLimits limits;
            bool race = false;
            int exact_award = 0;
            bool over = false;
            alignas(32) float phi[64];
            alignas(32) float x_board[dcfn_v4::IN_BOARD_DIM_320];
        };
        std::vector<CandLatent> latents;
        latents.reserve(32);

        for (int r = 0; r < 21; ++r) {
            const auto& roll = dcfn_detail::ROLLS_21[r];
            const float w = static_cast<float>(roll.weight);
            cands.clear();
            possible_boards_unsorted(board, roll.d1, roll.d2, cands);
            const int n_cand = static_cast<int>(cands.size());

            float roll_cf[24]{};

            if (n_cand == 0) {
                const Board opp_b = flip(board);
                if (plies - 1 <= 1) {
                    eval_leaf_slots(board, opp_b, exp_aci, exp_cci, parent_head, ds, roll_cf);
                } else {
                    eval_nply_recursive(opp_b, exp_aci, exp_cci, plies - 1, false, roll_cf, depth_idx + 1);
                }
                for (int s = 0; s < exp_cci; ++s) {
                    if (exp_aci[s].cube_value <= 0) continue;
                    sum_cf[s] += w * (is_money ? -roll_cf[s] : (1.0f - roll_cf[s]));
                }
                continue;
            }

            const std::vector<Board>* eval_set = &cands;
            if (n_cand > pf_thresh) {
                std::pair<double, int> sc[64];
                const int nc = std::min(n_cand, 64);
                for (int c = 0; c < nc; ++c) {
                    const GameResult gr = check_game_over(cands[c]);
                    const double eq = (gr != GameResult::NOT_OVER) ? 1e30 : pubeval_filter.evaluate(cands[c], pre_race);
                    sc[c] = {-eq, c};
                }
                const int keep = std::min(pf_keep, nc);
                std::partial_sort(sc, sc + keep, sc + nc);
                filtered.clear();
                for (int k = 0; k < keep; ++k) filtered.push_back(cands[sc[k].second]);
                eval_set = &filtered;
            }

            const int n_eval = static_cast<int>(eval_set->size());
            latents.resize(n_eval);

            if (n_eval == 1 && (plies - 1 > 1)) {
                auto& L = latents[0];
                L.opp_b = flip((*eval_set)[0]);
                const GameResult over = check_game_over(L.opp_b);
                L.over = (over != GameResult::NOT_OVER);
                L.exact_award = static_cast<int>(over);
            } else {
                for (int c = 0; c < n_eval; ++c) {
                    const Board& post_b = (*eval_set)[c];
                    auto& L = latents[c];
                    L.opp_b = flip(post_b);
                    const GameResult over = check_game_over(L.opp_b);
                    L.over = (over != GameResult::NOT_OVER);
                    L.exact_award = static_cast<int>(over);
                    if (!L.exact_award) {
                        L.exact_award = ridge_detail::certain_next_award(L.opp_b, player_borne_off(L.opp_b));
                    }
                    if (L.exact_award != 0) continue;

                    L.race = is_race(post_b);
                    L.limits = ridge_detail::outcome_limits(L.opp_b, L.race);
                    if (use_v4_leaf) {
                        if (plies - 1 <= 1) {
                            if (v4_in_dim == dcfn_v4::IN_DIM_320) {
                                dcfn_v4::encode_board297_impl(L.opp_b, post_b,
                                                              v4_base_aux80 ? &board : nullptr,
                                                              v4_base_aux80, v4_base_front, L.x_board);
                            } else {
                                dcfn_v4::encode_board201(L.opp_b, L.x_board);
                            }
                        }
                    } else {
                        const auto [rp, op] = pip_counts(L.opp_b);
                        extract_post_phi(board, post_b, L.opp_b, L.race, parent_head, L.limits, rp, op,
                                         ds.cont_stem, ds.cont_inp, ds.has_cont,
                                         ds.race_stem, ds.race_inp, ds.has_race, L.phi);
                    }
                }
            }

            // Fast batch evaluation cache for DCFN v4 slots across n_eval candidates of this roll!
            float v4_slot_cand_eq[24][64];
            bool v4_slot_cand_done[24]{};
            auto ensure_v4_slot_batch = [&](int slot_idx, const CubeInfo& o_ci) {
                if (v4_slot_cand_done[slot_idx]) return;
                const int H0 = v4_.H0_pad;
                float* act0_batch = v4s.act0_batch;
                int map_idx[64];
                int nb = 0;
                const float* p0_use = nullptr;
                alignas(64) float p0_adhoc[dcfn_v4::MAX_HID];
                if (slot_idx >= 0 && slot_idx < 24 && v4_slot_ready[slot_idx]) {
                    p0_use = v4_p0_slot[slot_idx];
                } else {
                    float ctx23[dcfn_v4::IN_CTX_DIM];
                    dcfn_v4::encode_ctx23(o_ci, can_double(o_ci), dcfn_detail::universal_payoff_psi20, ctx23);
                    alignas(64) float tmp_in[dcfn_v4::IN_DIM]{};
                    std::memcpy(tmp_in + v4_bdim, ctx23, sizeof(ctx23));
                    std::memcpy(p0_adhoc, v4_p0_board, static_cast<size_t>(H0) * sizeof(float));
                    v4_.accum_layer0_preact(tmp_in, v4_bdim, v4_in_dim, p0_adhoc, false);
                    p0_use = p0_adhoc;
                }
                for (int c = 0; c < n_eval; ++c) {
                    if (latents[c].exact_award != 0) continue;
                    v4_.layer0_from_delta(p0_use, v4_par224, latents[c].x_board, v4_bdim,
                                          act0_batch + static_cast<size_t>(nb) * H0);
                    map_idx[nb++] = c;
                }
                if (nb > 0) {
                    float raw_v[64];
                    v4_.forward_from_layer(1, act0_batch, H0, nb, raw_v, nullptr);
                    for (int j = 0; j < nb; ++j) {
                        const int c = map_idx[j];
                        const auto bnds = dcfn_detail::structural_bounds(latents[c].limits, o_ci);
                        const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v[j]);
                        v4_slot_cand_eq[slot_idx][c] = -opp_v;
                    }
                }
                v4_slot_cand_done[slot_idx] = true;
            };

            auto find_exp_slot = [&](const CubeInfo& o_ci) -> int {
                for (int s = 0; s < exp_cci; ++s) {
                    if (exp_aci[s].cube_value == o_ci.cube_value &&
                        exp_aci[s].owner == o_ci.owner &&
                        exp_aci[s].jacoby_active() == o_ci.jacoby_active())
                    {
                        return s;
                    }
                }
                return 23;
            };

            auto score_cand_for_mover_ci = [&](int c, const CubeInfo& m_ci) -> float {
                const auto& L = latents[c];
                const CubeInfo o_ci = flip_cube_perspective(m_ci);
                if (L.exact_award != 0) {
                    if (L.over) return -dcfn_detail::award_equity_norm(L.exact_award, o_ci);
                    CubeInfo tk = o_ci;
                    tk.cube_value = 2 * o_ci.cube_value;
                    tk.owner = CubeOwner::OPPONENT;
                    return -dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(L.exact_award, o_ci),
                        dcfn_detail::award_equity_norm(L.exact_award, tk),
                        o_ci).optimal_equity;
                }
                if (use_v4_leaf) {
                    if (plies - 1 <= 1) {
                        const int sl = find_exp_slot(o_ci);
                        ensure_v4_slot_batch(sl, o_ci);
                        return v4_slot_cand_eq[sl][c];
                    }
                    if (is_v5_) {
                        return -eval_v5_single_val(L.opp_b, o_ci, can_double(o_ci), nullptr);
                    }
                    return -eval_v4_single_val(L.opp_b, o_ci, can_double(o_ci), nullptr);
                }
                return -eval_cube_from_phi(L.opp_b, L.phi, L.limits, L.race, o_ci, false).optimal_equity;
            };

            int prim_best = 0;
            if (n_eval > 1) {
                float best_v = -1e30f;
                for (int c = 0; c < n_eval; ++c) {
                    const float v = score_cand_for_mover_ci(c, prim_mover_ci);
                    if (v > best_v) { best_v = v; prim_best = c; }
                }
            }

            const bool allow_bif = (n_eval > 1) && (
                bif_policy_ == 2 ||
                bif_policy_ == 3 ||
                (bif_policy_ == 1 && is_root_fixed)
            );

            int slot_pick[24];
            bool any_diverged = false;
            for (int s = 0; s < exp_cci; ++s) slot_pick[s] = prim_best;

            if (allow_bif && exp_cci > 1) {
                for (int s = 0; s < exp_cci; ++s) {
                    if (exp_aci[s].cube_value <= 0) { slot_pick[s] = -1; continue; }
                    const CubeInfo m_ci = flip_cube_perspective(exp_aci[s]);
                    if (m_ci.cube_value == prim_mover_ci.cube_value &&
                        m_ci.owner == prim_mover_ci.owner &&
                        m_ci.jacoby_active() == prim_mover_ci.jacoby_active())
                    {
                        slot_pick[s] = prim_best;
                        continue;
                    }
                    int sec_best = 0;
                    float best_v = -1e30f;
                    float val_at_prim = -1e30f;
                    for (int c = 0; c < n_eval; ++c) {
                        const float v = score_cand_for_mover_ci(c, m_ci);
                        if (c == prim_best) val_at_prim = v;
                        if (v > best_v) { best_v = v; sec_best = c; }
                    }
                    if (bif_policy_ == 3 && sec_best != prim_best && (best_v - val_at_prim) < bif_margin_) {
                        sec_best = prim_best;
                    }
                    slot_pick[s] = sec_best;
                    if (sec_best != prim_best) any_diverged = true;
                }
            }

            auto eval_chosen_for_subset = [&](int pick_idx, const CubeInfo* sub_aci, int sub_cci, float* sub_out) {
                const auto& L = latents[pick_idx];
                if (L.over) {
                    for (int k = 0; k < sub_cci; ++k) {
                        if (sub_aci[k].cube_value <= 0) { sub_out[k] = 0.f; continue; }
                        sub_out[k] = award_to_tree_val(L.exact_award, sub_aci[k]);
                    }
                    return;
                }
                if (plies - 1 <= 1) {
                    if (use_v4_leaf) {
                        for (int k = 0; k < sub_cci; ++k) {
                            if (sub_aci[k].cube_value <= 0) { sub_out[k] = 0.f; continue; }
                            if (L.exact_award != 0) {
                                CubeInfo tk = sub_aci[k];
                                tk.cube_value = 2 * sub_aci[k].cube_value;
                                tk.owner = CubeOwner::OPPONENT;
                                const auto cd = dcfn_detail::combine_nd_take_direct(
                                    dcfn_detail::award_equity_norm(L.exact_award, sub_aci[k]),
                                    dcfn_detail::award_equity_norm(L.exact_award, tk),
                                    sub_aci[k]);
                                sub_out[k] = branch_eq_to_tree_val(cd.optimal_equity, sub_aci[k]);
                                continue;
                            }
                            const int sl = find_exp_slot(sub_aci[k]);
                            float opp_opt = 0.0f;
                            if (sl < 23 && v4_slot_cand_done[sl]) {
                                opp_opt = -v4_slot_cand_eq[sl][pick_idx];
                            } else if (sl < 23 && v4_slot_ready[sl]) {
                                alignas(64) float act0[dcfn_v4::MAX_HID];
                                v4_.layer0_from_delta(v4_p0_slot[sl], v4_par224, L.x_board, v4_bdim, act0);
                                float raw_v = 0.0f;
                                v4_.forward_from_layer(1, act0, v4_.H0_pad, 1, &raw_v, nullptr);
                                const auto bnds = dcfn_detail::structural_bounds(L.limits, sub_aci[k]);
                                opp_opt = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v);
                            } else {
                                opp_opt = eval_v4_single_val(L.opp_b, sub_aci[k], can_double(sub_aci[k]), nullptr);
                            }
                            sub_out[k] = branch_eq_to_tree_val(opp_opt, sub_aci[k]);
                        }
                        return;
                    }
                    for (int k = 0; k < sub_cci; ++k) {
                        if (sub_aci[k].cube_value <= 0) { sub_out[k] = 0.f; continue; }
                        const auto cd = eval_cube_from_phi(L.opp_b, L.phi, L.limits, L.race, sub_aci[k], false);
                        sub_out[k] = branch_eq_to_tree_val(cd.optimal_equity, sub_aci[k]);
                    }
                } else {
                    eval_nply_recursive(L.opp_b, sub_aci, sub_cci, plies - 1, false, sub_out, depth_idx + 1);
                }
            };

            if (!any_diverged) {
                eval_chosen_for_subset(prim_best, exp_aci, exp_cci, roll_cf);
            } else {
                bool done[24]{};
                for (int s = 0; s < exp_cci; ++s) {
                    if (done[s] || slot_pick[s] < 0) continue;
                    const int pk = slot_pick[s];
                    CubeInfo sub_aci[24];
                    int sub_idx[24];
                    int sub_n = 0;
                    for (int t = s; t < exp_cci; ++t) {
                        if (!done[t] && slot_pick[t] == pk) {
                            sub_aci[sub_n] = exp_aci[t];
                            sub_idx[sub_n++] = t;
                            done[t] = true;
                        }
                    }
                    float sub_res[24]{};
                    eval_chosen_for_subset(pk, sub_aci, sub_n, sub_res);
                    for (int k = 0; k < sub_n; ++k) roll_cf[sub_idx[k]] = sub_res[k];
                }
            }

            for (int s = 0; s < exp_cci; ++s) {
                if (exp_aci[s].cube_value <= 0) continue;
                sum_cf[s] += w * (is_money ? -roll_cf[s] : (1.0f - roll_cf[s]));
            }
        }
        } // end non-v4-leaf path

        for (int s = 0; s < exp_cci; ++s) {
            sum_cf[s] *= (1.0f / 36.0f);
            if (exp_aci[s].cube_value > 0) exp_aci[s] = flip_cube_perspective(exp_aci[s]);
        }

        if (is_root_fixed) {
            for (int i = 0; i < cci; ++i) {
                out_vals[i] = sum_cf[i];
            }
        } else {
            int next_bev = 2 * cci;
            for (int i = 0; i < cci; ++i) {
                const int nd_i = 2 * i;
                const int dt_i = 2 * i + 1;
                const float nd = sum_cf[nd_i];
                const CubeInfo& c_here = exp_aci[nd_i];
                const bool has_bev = (exp_aci[dt_i].cube_value > 0 && c_here.is_money() && c_here.max_cube_value > 0 && can_beaver(c_here));
                const int bev_i = has_bev ? next_bev++ : -1;
                if (exp_aci[dt_i].cube_value <= 0) {
                    out_vals[i] = nd;
                    continue;
                }
                float dt = sum_cf[dt_i];
                float dp = 1.0f;
                if (c_here.is_money()) {
                    const float scale = (c_here.max_cube_value == 0 && can_beaver(c_here) && dt < 0.0f) ? 4.0f : 2.0f;
                    dt *= scale;
                    if (bev_i >= 0 && 4.0f * sum_cf[bev_i] < dt) dt = 4.0f * sum_cf[bev_i];
                    dp = 1.0f;
                } else {
                    dp = dp_mwc(c_here.match.away1, c_here.match.away2, c_here.cube_value, c_here.match.is_crawford);
                }
                if (dt >= nd && dp >= nd) {
                    out_vals[i] = (dt > dp) ? dp : dt;
                } else {
                    out_vals[i] = nd;
                }
            }
        }

        if (can_memo) {
            store_shared_tt(key, cur_gen, board, plies, cci, out_vals);
        }
    }

    template <typename StemBuf>
    void eval_leaf_slots(
        const Board& post_b,
        const Board& opp_b,
        const CubeInfo* exp_aci,
        int exp_cci,
        int parent_head,
        StemBuf& ds,
        float* out_cf) const
    {
        const int award = dcfn_detail::exact_board_award(opp_b);
        if (award != 0) {
            const bool over = (check_game_over(opp_b) != GameResult::NOT_OVER);
            for (int k = 0; k < exp_cci; ++k) {
                if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
                if (over) {
                    out_cf[k] = award_to_tree_val(award, exp_aci[k]);
                } else {
                    CubeInfo tk = exp_aci[k];
                    tk.cube_value = 2 * exp_aci[k].cube_value;
                    tk.owner = CubeOwner::OPPONENT;
                    const auto cd = dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(award, exp_aci[k]),
                        dcfn_detail::award_equity_norm(award, tk),
                        exp_aci[k]);
                    out_cf[k] = branch_eq_to_tree_val(cd.optimal_equity, exp_aci[k]);
                }
            }
            return;
        }
        if (is_v5_) {
            for (int k = 0; k < exp_cci; ++k) {
                if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
                const float opp_opt = eval_v5_single_val(opp_b, exp_aci[k], can_double(exp_aci[k]), nullptr);
                out_cf[k] = branch_eq_to_tree_val(opp_opt, exp_aci[k]);
            }
            return;
        }
        if (is_v4_) {
            for (int k = 0; k < exp_cci; ++k) {
                if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
                const float opp_opt = eval_v4_single_val(opp_b, exp_aci[k], can_double(exp_aci[k]), nullptr);
                out_cf[k] = branch_eq_to_tree_val(opp_opt, exp_aci[k]);
            }
            return;
        }
        const bool race = is_race(post_b);
        const auto limits = ridge_detail::outcome_limits(opp_b, race);
        const auto [rp, op] = pip_counts(opp_b);
        alignas(32) float h0[256];
        alignas(32) float phi[64];
        if (!race) {
            if (!ds.has_cont) {
                cont_net_->save_stem_base(post_b, ds.cont_stem, ds.cont_inp, false);
                ds.has_cont = true;
            }
            cont_net_->stem_to_h0(ds.cont_stem, h0);
            const int h_use = (parent_head >= 0) ? parent_head : select_contact_head(post_b);
            build_phi_contact64(h0, ds.cont_inp, h_use, limits, rp, op, phi);
        } else {
            if (!ds.has_race) {
                race_net_->save_stem_base(post_b, ds.race_stem, ds.race_inp, false);
                ds.has_race = true;
            }
            race_net_->stem_to_h0(ds.race_stem, h0);
            build_phi_race48(post_b, h0, ds.race_inp, limits, rp, op, phi);
        }
        for (int k = 0; k < exp_cci; ++k) {
            if (exp_aci[k].cube_value <= 0) { out_cf[k] = 0.f; continue; }
            const auto cd = eval_cube_from_phi(opp_b, phi, limits, race, exp_aci[k], false);
            out_cf[k] = branch_eq_to_tree_val(cd.optimal_equity, exp_aci[k]);
        }
    }

    // Pure probability-free truncated rollout with full-horizon 21-roll VR,
    // per-thread VR node memoization (eliminating 17x redundant step-1/2 work!),
    // and Monte-Carlo + leaf-bootstrapped 14-way CubefulOutcomes!
    float rollout_branch_value(
        const Board& start_board,
        const CubeInfo& branch_ci,
        int n_trials,
        int trunc_depth,
        int dec_ply,
        int late_ply,
        int late_thresh,
        int leaf_ply,
        uint32_t seed,
        CubefulOutcomes* out_mc_outcomes = nullptr,
        int n_inner_threads = 1,
        float* out_se = nullptr,
        std::array<float, 5>* out_mc_cl_probs = nullptr) const
    {
        static std::atomic<uint64_t> next_vr_call_id{1};
        const uint64_t vr_call_id = next_vr_call_id.fetch_add(1, std::memory_order_relaxed);
        const bool is_money = branch_ci.is_money();
        const int basis_cv = branch_ci.cube_value;
        const bool track_cl = (out_mc_cl_probs != nullptr) && has_cubeless_head();

        auto sp_value_from_mover_eq = [&](float mover_eq_per_cur_cube, const CubeInfo& mover_ci, bool mover_is_sp) -> double {
            if (is_money) {
                const double scale = static_cast<double>(mover_ci.cube_value) / static_cast<double>(basis_cv);
                const double v = static_cast<double>(mover_eq_per_cur_cube) * scale;
                return mover_is_sp ? v : -v;
            } else {
                const float mover_mwc = eq2mwc(mover_eq_per_cur_cube, mover_ci.match.away1, mover_ci.match.away2,
                                               mover_ci.cube_value, mover_ci.match.is_crawford);
                return mover_is_sp ? static_cast<double>(mover_mwc) : static_cast<double>(1.0f - mover_mwc);
            }
        };

        Board first_moves[21];
        bool first_has_move[21]{};
        for (int r = 0; r < 21; ++r) {
            const auto& rl = dcfn_detail::ROLLS_21[r];
            auto mvs = evaluate_checker_nply(start_board, rl.d1, rl.d2, branch_ci, dec_ply, 5, 0.08f, false);
            if (!mvs.empty()) {
                first_moves[r] = mvs[0].board;
                first_has_move[r] = true;
            }
        }

        int ordered_to_r21[36];
        int k36 = 0;
        for (int r = 0; r < 21; ++r) {
            ordered_to_r21[k36++] = r;
            if (dcfn_detail::ROLLS_21[r].weight == 2) ordered_to_r21[k36++] = r;
        }

        struct VrMemoSlot {
            uint64_t call_id = 0;
            uint64_t key = 0;
            Board board{};
            bool has_cd = false;
            bool has_vr = false;
            DirectCubeDecision cd{};
            double mean_true_sp = 0.0;
            float roll_best_eq[21]{};
            Board roll_best_board[21]{};
            uint8_t roll_has_move[21]{};
        };

        auto hash_vr_node = [&](const Board& b, const CubeInfo& c) -> uint64_t {
            uint64_t h = dcfn_detail::context_key(engine_id_, c);
            for (int i = 0; i < 26; ++i) {
                h ^= static_cast<uint64_t>(b[i] + 32);
                h *= 0x100000001B3ULL;
            }
            return h ? h : 1ULL;
        };

        auto run_trial_range = [&](int tr0, int tr1, double& loc_sp, double& loc_sp_sq, double* loc_out78, double* loc_cl5) {
            static constexpr size_t VR_MEMO_SIZE = 2048;
            static thread_local std::vector<VrMemoSlot> tls_vr_memo;
            if (tls_vr_memo.size() != VR_MEMO_SIZE) tls_vr_memo.resize(VR_MEMO_SIZE);

            std::vector<Board> step_cands;
            step_cands.reserve(32);

            for (int tr = tr0; tr < tr1; ++tr) {
                std::mt19937 rng(seed + static_cast<uint32_t>(tr) * 2654435761u);
                Board cur_b = start_board;
                CubeInfo cur_ci = branch_ci;
                bool sp_turn = true;
                double luck_sp = 0.0;
                double raw_sp = 0.0;
                bool settled = false;
                CubefulOutcomes trial_sp_out{};
                std::array<float, 5> trial_sp_cl{};

                for (int step = 0; step < trunc_depth; ++step) {
                    if (step > 0 && can_double(cur_ci)) {
                        const uint64_t nk = hash_vr_node(cur_b, cur_ci);
                        auto& slot = tls_vr_memo[static_cast<size_t>(nk) & (VR_MEMO_SIZE - 1)];
                        DirectCubeDecision cd{};
                        if (slot.call_id == vr_call_id && slot.key == nk && slot.board == cur_b && slot.has_cd) {
                            cd = slot.cd;
                        } else {
                            cd = evaluate_cube_1ply(cur_b, cur_ci, false);
                            if (dec_ply > 1) {
                                const float offer_1p = std::min(1.0f, cd.equity_dt);
                                if (std::abs(offer_1p - cd.equity_nd) < 0.16f ||
                                    (cd.should_double && std::abs(cd.equity_dt - 1.0f) < 0.18f))
                                {
                                    cd = evaluate_cube_nply(cur_b, cur_ci, dec_ply, false);
                                }
                            }
                            if (slot.call_id != vr_call_id || slot.key != nk || slot.board != cur_b) {
                                slot.call_id = vr_call_id;
                                slot.key = nk;
                                slot.board = cur_b;
                                slot.has_vr = false;
                            }
                            slot.cd = cd;
                            slot.has_cd = true;
                        }
                        if (cd.should_double) {
                            if (!cd.should_take) {
                                raw_sp = sp_value_from_mover_eq(1.0f, cur_ci, sp_turn);
                                const int dk = dcfn_detail::tier_from_cubes(basis_cv, cur_ci.cube_value);
                                if (dk == 0) {
                                    trial_sp_out.p[sp_turn ? 0 : 4] = 1.0f;
                                } else {
                                    trial_sp_out.p[8 + (dk - 1) * 14 + (sp_turn ? 0 : 7)] = 1.0f;
                                }
                                if (track_cl) {
                                    const auto stop_cd = evaluate_cube_1ply(cur_b, cur_ci, true);
                                    trial_sp_cl = sp_turn ? stop_cd.probs : dcfn_detail::flip_cubeless_probs(stop_cd.probs);
                                }
                                settled = true;
                                break;
                            }
                            if (cd.is_beaver) {
                                cur_ci.cube_value *= 4;
                                cur_ci.owner = CubeOwner::OPPONENT;
                            } else {
                                cur_ci.cube_value *= 2;
                                cur_ci.owner = CubeOwner::OPPONENT;
                            }
                        }
                    }

                    int r_actual = 0;
                    if (step == 0) {
                        r_actual = ordered_to_r21[tr % 36];
                    } else {
                        const int d1 = static_cast<int>(rng() % 6) + 1;
                        const int d2 = static_cast<int>(rng() % 6) + 1;
                        const int hi = std::max(d1, d2), lo = std::min(d1, d2);
                        for (int r = 0; r < 21; ++r) {
                            if (dcfn_detail::ROLLS_21[r].d1 == hi && dcfn_detail::ROLLS_21[r].d2 == lo) { r_actual = r; break; }
                        }
                    }

                    Board chosen_post{};
                    bool has_move = false;
                    if (step == 0) {
                        has_move = first_has_move[r_actual];
                        chosen_post = first_moves[r_actual];
                    } else {
                        // Full-horizon 21-roll cubeful variance reduction with VR node memoization!
                        const uint64_t vnk = hash_vr_node(cur_b, cur_ci);
                        auto& vslot = tls_vr_memo[static_cast<size_t>(vnk) & (VR_MEMO_SIZE - 1)];
                        if (!(vslot.call_id == vr_call_id && vslot.key == vnk && vslot.board == cur_b && vslot.has_vr)) {
                            if (vslot.call_id != vr_call_id || vslot.key != vnk || vslot.board != cur_b) {
                                vslot.call_id = vr_call_id;
                                vslot.key = vnk;
                                vslot.board = cur_b;
                                vslot.has_cd = false;
                            }
                            if (is_v4_ || is_v5_) {
                                if (is_v5_) {
                                    eval_v5_21rolls(cur_b, cur_ci, nullptr, vslot.roll_best_eq, vslot.roll_best_board, vslot.roll_has_move);
                                } else {
                                    eval_v4_21rolls(cur_b, cur_ci, nullptr, vslot.roll_best_eq, vslot.roll_best_board, vslot.roll_has_move);
                                }
                                double mean_true = 0.0;
                                for (int r = 0; r < 21; ++r) {
                                    mean_true += (static_cast<double>(dcfn_detail::ROLLS_21[r].weight) / 36.0) *
                                                 sp_value_from_mover_eq(vslot.roll_best_eq[r], cur_ci, true);
                                }
                                vslot.mean_true_sp = mean_true;
                                vslot.has_vr = true;
                            } else {
                            const CubeInfo opp_vr_ci = flip_cube_perspective(cur_ci);
                            const bool vr_pre_race = is_race(cur_b);
                            const int vr_phead = (!vr_pre_race && !canonical_1ply_) ? select_contact_head(cur_b) : -1;
                            alignas(32) float vr_cstem[1024], vr_cinp[160]{};
                            alignas(32) float vr_rstem[1024], vr_rinp[160]{};
                            bool vr_hc = false, vr_hr = false;

                            double mean_true = 0.0;
                            for (int r = 0; r < 21; ++r) {
                                const auto& rl = dcfn_detail::ROLLS_21[r];
                                step_cands.clear();
                                possible_boards_unsorted(cur_b, rl.d1, rl.d2, step_cands);
                                if (step_cands.empty()) {
                                    const Board opp_pass = flip(cur_b);
                                    vslot.roll_best_eq[r] = -evaluate_cube_1ply(opp_pass, opp_vr_ci, false).optimal_equity;
                                    vslot.roll_has_move[r] = 0;
                                    mean_true += (static_cast<double>(rl.weight) / 36.0) *
                                                 sp_value_from_mover_eq(vslot.roll_best_eq[r], cur_ci, true);
                                    continue;
                                }
                                float best_eq = -1e30f;
                                int best_i = 0;
                                for (int c = 0, nc = static_cast<int>(step_cands.size()); c < nc; ++c) {
                                    const Board& pb = step_cands[c];
                                    const Board ob = flip(pb);
                                    const GameResult gov = check_game_over(ob);
                                    int aw = static_cast<int>(gov);
                                    if (!aw) aw = ridge_detail::certain_next_award(ob, player_borne_off(ob));
                                    float eq_c = 0.f;
                                    if (aw != 0) {
                                        if (gov != GameResult::NOT_OVER) {
                                            eq_c = -dcfn_detail::award_equity_norm(aw, opp_vr_ci);
                                        } else {
                                            CubeInfo tk = opp_vr_ci;
                                            tk.cube_value = 2 * opp_vr_ci.cube_value;
                                            tk.owner = CubeOwner::OPPONENT;
                                            eq_c = -dcfn_detail::combine_nd_take_direct(
                                                dcfn_detail::award_equity_norm(aw, opp_vr_ci),
                                                dcfn_detail::award_equity_norm(aw, tk), opp_vr_ci).optimal_equity;
                                        }
                                    } else {
                                        const bool rc = is_race(pb);
                                        const auto lim = ridge_detail::outcome_limits(ob, rc);
                                        const auto [rp, op] = pip_counts(ob);
                                        alignas(32) float phi[64];
                                        extract_post_phi(cur_b, pb, ob, rc, vr_phead, lim, rp, op,
                                                         vr_cstem, vr_cinp, vr_hc, vr_rstem, vr_rinp, vr_hr, phi);
                                        eq_c = -eval_cube_from_phi(ob, phi, lim, rc, opp_vr_ci, false).optimal_equity;
                                    }
                                    if (eq_c > best_eq || (eq_c == best_eq && pb < step_cands[best_i])) {
                                        best_eq = eq_c;
                                        best_i = c;
                                    }
                                }
                                vslot.roll_best_eq[r] = best_eq;
                                vslot.roll_best_board[r] = step_cands[best_i];
                                vslot.roll_has_move[r] = 1;
                                mean_true += (static_cast<double>(rl.weight) / 36.0) *
                                             sp_value_from_mover_eq(best_eq, cur_ci, true);
                            }
                            vslot.mean_true_sp = mean_true;
                            vslot.has_vr = true;
                            }
                        }

                        const double mean_sp = sp_turn ? vslot.mean_true_sp
                                                       : (is_money ? -vslot.mean_true_sp : (1.0 - vslot.mean_true_sp));
                        const double actual_sp = sp_value_from_mover_eq(vslot.roll_best_eq[r_actual], cur_ci, sp_turn);
                        luck_sp += (actual_sp - mean_sp);

                        const int cur_ply = (step < late_thresh) ? dec_ply : late_ply;
                        if (cur_ply <= 1) {
                            has_move = (vslot.roll_has_move[r_actual] != 0);
                            chosen_post = vslot.roll_best_board[r_actual];
                        } else {
                            const auto& rl = dcfn_detail::ROLLS_21[r_actual];
                            auto mn = evaluate_checker_nply(cur_b, rl.d1, rl.d2, cur_ci, cur_ply, 5, 0.08f, false);
                            has_move = !mn.empty();
                            if (has_move) chosen_post = mn[0].board;
                        }
                    }

                    Board next_roller_b = has_move ? flip(chosen_post) : flip(cur_b);
                    const GameResult over = check_game_over(next_roller_b);
                    if (over != GameResult::NOT_OVER) {
                        const CubeInfo next_ci = flip_cube_perspective(cur_ci);
                        const int aw = static_cast<int>(over);
                        const float next_eq = dcfn_detail::award_equity_norm(aw, next_ci);
                        raw_sp = sp_value_from_mover_eq(next_eq, next_ci, !sp_turn);
                        auto next_o = dcfn_detail::terminal_award_outcomes(aw, next_ci);
                        auto sp_o = (!sp_turn) ? next_o : dcfn_detail::flip_outcomes(next_o);
                        const int dk = dcfn_detail::tier_from_cubes(basis_cv, cur_ci.cube_value);
                        trial_sp_out = dcfn_detail::shift_outcomes_by_tiers(sp_o, dk, branch_ci);
                        if (track_cl) {
                            const auto next_cl = dcfn_detail::terminal_cubeless_probs(aw);
                            trial_sp_cl = (!sp_turn) ? next_cl : dcfn_detail::flip_cubeless_probs(next_cl);
                        }
                        settled = true;
                        break;
                    }

                    cur_b = next_roller_b;
                    cur_ci = flip_cube_perspective(cur_ci);
                    sp_turn = !sp_turn;
                }

                if (!settled) {
                    const auto cd_leaf = evaluate_cube_nply(cur_b, cur_ci, leaf_ply, false);
                    raw_sp = sp_value_from_mover_eq(cd_leaf.optimal_equity, cur_ci, sp_turn);
                    if (out_mc_outcomes || track_cl) {
                        const auto leaf_cd1 = evaluate_cube_1ply(cur_b, cur_ci, true);
                        if (out_mc_outcomes) {
                            auto sp_o = sp_turn ? leaf_cd1.outcomes_optimal : dcfn_detail::flip_outcomes(leaf_cd1.outcomes_optimal);
                            const int dk = dcfn_detail::tier_from_cubes(basis_cv, cur_ci.cube_value);
                            trial_sp_out = dcfn_detail::shift_outcomes_by_tiers(sp_o, dk, branch_ci);
                        }
                        if (track_cl) {
                            trial_sp_cl = sp_turn ? leaf_cd1.probs : dcfn_detail::flip_cubeless_probs(leaf_cd1.probs);
                        }
                    }
                }
                const double vr_val = raw_sp - luck_sp;
                loc_sp += vr_val;
                loc_sp_sq += vr_val * vr_val;
                if (out_mc_outcomes) {
                    for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) loc_out78[k] += static_cast<double>(trial_sp_out.p[k]);
                }
                if (track_cl) {
                    for (int k = 0; k < 5; ++k) loc_cl5[k] += static_cast<double>(trial_sp_cl[k]);
                }
            }
        };

        double acc_sp = 0.0;
        double acc_sp_sq = 0.0;
        double acc_out78[dcfn_detail::OUT_CLASSES]{};
        double acc_cl5[5]{};
        const int nt = std::max(1, std::min(n_inner_threads, n_trials / 12));
        if (nt <= 1) {
            run_trial_range(0, n_trials, acc_sp, acc_sp_sq, acc_out78, acc_cl5);
        } else {
            std::vector<double> t_sp(nt, 0.0), t_sp_sq(nt, 0.0);
            std::vector<std::array<double, dcfn_detail::OUT_CLASSES>> t_out(nt);
            std::vector<std::array<double, 5>> t_cl(nt);
            for (auto& a : t_out) a.fill(0.0);
            for (auto& a : t_cl) a.fill(0.0);
            std::vector<std::thread> pool;
            pool.reserve(nt);
            for (int t = 0; t < nt; ++t) {
                const int tr0 = (n_trials * t) / nt;
                const int tr1 = (n_trials * (t + 1)) / nt;
                pool.emplace_back([&, t, tr0, tr1]() {
                    run_trial_range(tr0, tr1, t_sp[t], t_sp_sq[t], t_out[t].data(), t_cl[t].data());
                });
            }
            for (auto& th : pool) th.join();
            for (int t = 0; t < nt; ++t) {
                acc_sp += t_sp[t];
                acc_sp_sq += t_sp_sq[t];
                for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) acc_out78[k] += t_out[t][k];
                for (int k = 0; k < 5; ++k) acc_cl5[k] += t_cl[t][k];
            }
        }

        if (out_mc_outcomes) {
            out_mc_outcomes->start_cube = std::max(1, branch_ci.cube_value);
            out_mc_outcomes->start_owner = dcfn_detail::owner_to_code(branch_ci.owner);
            const double inv_n = 1.0 / static_cast<double>(n_trials);
            for (int k = 0; k < dcfn_detail::OUT_CLASSES; ++k) out_mc_outcomes->p[k] = static_cast<float>(acc_out78[k] * inv_n);
        }
        if (track_cl && out_mc_cl_probs) {
            const double inv_n = 1.0 / static_cast<double>(n_trials);
            for (int k = 0; k < 5; ++k) (*out_mc_cl_probs)[k] = static_cast<float>(acc_cl5[k] * inv_n);
            dcfn_detail::clamp_cubeless_probs(*out_mc_cl_probs);
        }

        const double mean_sp_d = acc_sp / static_cast<double>(n_trials);
        double se_sp_d = 0.0;
        if (n_trials > 1) {
            const double var_d = std::max(0.0, (acc_sp_sq - static_cast<double>(n_trials) * mean_sp_d * mean_sp_d) / static_cast<double>(n_trials - 1));
            se_sp_d = std::sqrt(var_d / static_cast<double>(n_trials));
        }
        const float mean_sp_val = static_cast<float>(mean_sp_d);
        if (is_money) {
            if (out_se) *out_se = static_cast<float>(se_sp_d);
            return mean_sp_val;
        }
        const float eq_m = mwc2eq(std::clamp(mean_sp_val, 0.0f, 1.0f),
                                  branch_ci.match.away1, branch_ci.match.away2,
                                  branch_ci.cube_value, branch_ci.match.is_crawford);
        if (out_se) {
            const float eq_hi = mwc2eq(std::clamp(static_cast<float>(mean_sp_d + se_sp_d), 0.0f, 1.0f),
                                       branch_ci.match.away1, branch_ci.match.away2,
                                       branch_ci.cube_value, branch_ci.match.is_crawford);
            *out_se = std::abs(eq_hi - eq_m);
        }
        return eq_m;
    }

public:
    const HybridNNUENet& contact_net() const { return *cont_net_; }
    const HybridNNUENet& race_net() const { return *race_net_; }

    // =========================================================================
    // DCFN v4: Unified Two-Phase Evaluation + Parallel 21-Roll Bellman Collector
    // =========================================================================
    float eval_v4_single_val(const Board& roller_board,
                             const CubeInfo& roller_ci,
                             bool ica,
                             CubefulOutcomes* out_outcomes = nullptr) const
    {
        const GameResult over = check_game_over(roller_board);
        int award = static_cast<int>(over);
        if (!award) award = ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
        if (award != 0) {
            if (over != GameResult::NOT_OVER || !ica || !can_double(roller_ci)) {
                if (out_outcomes) *out_outcomes = dcfn_detail::terminal_award_outcomes(award, roller_ci);
                return dcfn_detail::award_equity_norm(award, roller_ci);
            }
            CubeInfo tk = roller_ci;
            tk.cube_value = 2 * roller_ci.cube_value;
            tk.owner = CubeOwner::OPPONENT;
            const auto o_nd = dcfn_detail::terminal_award_outcomes(award, roller_ci);
            const auto o_tk = dcfn_detail::terminal_award_outcomes(award, tk);
            const auto cd = dcfn_detail::combine_nd_take_direct(
                dcfn_detail::award_equity_norm(award, roller_ci),
                dcfn_detail::award_equity_norm(award, tk),
                roller_ci, std::numeric_limits<float>::infinity(),
                out_outcomes ? &o_nd : nullptr,
                out_outcomes ? &o_tk : nullptr);
            if (out_outcomes) *out_outcomes = cd.outcomes_optimal;
            return cd.optimal_equity;
        }

        const bool race = is_race(roller_board);
        const auto limits = ridge_detail::outcome_limits(roller_board, race);
        const auto bounds = dcfn_detail::structural_bounds(limits, roller_ci);

        alignas(64) float x_full[dcfn_v4::IN_DIM]{};
        dcfn_v4::encode_full_v4(roller_board, roller_ci, ica, v4_.in_dim, dcfn_detail::universal_payoff_psi20, x_full);
        alignas(64) float h_last[dcfn_v4::MAX_HID];
        float raw_v = 0.0f;
        v4_.forward_from_layer(0, x_full, v4_.in_dim, 1, &raw_v, out_outcomes ? h_last : nullptr);
        if (out_outcomes) {
            *out_outcomes = v4_.readout_outcomes78<
                decltype(dcfn_detail::outcome_structural_mask78)&,
                decltype(dcfn_detail::owner_to_code)&,
                CubefulOutcomes>(
                h_last, limits, roller_ci,
                dcfn_detail::outcome_structural_mask78,
                dcfn_detail::owner_to_code);
        }
        return (bounds.high - bounds.low <= 1e-6f) ? bounds.low : bounds.apply(raw_v);
    }

    DirectCubeDecision eval_cube_1ply_v4(const Board& roller_board,
                                         const CubeInfo& roller_ci,
                                         bool with_outcomes) const
    {
        const bool race = is_race(roller_board);
        const auto limits = ridge_detail::outcome_limits(roller_board, race);
        const int in_dim = v4_.in_dim;
        const int bdim = v4_.board_dim;

        alignas(64) float x_board[dcfn_v4::IN_DIM]{};
        dcfn_v4::encode_board_v4(roller_board, in_dim, x_board);
        alignas(64) float p0_board[dcfn_v4::MAX_HID];
        v4_.accum_layer0_preact(x_board, 0, bdim, p0_board, true);

        const int H0 = v4_.H0_pad;
        const bool legal = can_double(roller_ci);
        const bool has_cap_bev = legal && roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci);
        const int n_br = !legal ? 1 : (has_cap_bev ? 3 : 2);

        CubeInfo br_ci[3];
        br_ci[0] = roller_ci;
        if (legal) {
            br_ci[1] = roller_ci;
            br_ci[1].cube_value = 2 * roller_ci.cube_value;
            br_ci[1].owner = CubeOwner::OPPONENT;
            if (has_cap_bev) {
                br_ci[2] = roller_ci;
                br_ci[2].cube_value = 4 * roller_ci.cube_value;
                br_ci[2].owner = CubeOwner::OPPONENT;
            }
        }

        alignas(64) float act0[3 * dcfn_v4::MAX_HID];
        for (int b = 0; b < n_br; ++b) {
            alignas(64) float p0[dcfn_v4::MAX_HID];
            std::memcpy(p0, p0_board, static_cast<size_t>(H0) * sizeof(float));
            alignas(64) float tmp_in[dcfn_v4::IN_DIM]{};
            dcfn_v4::encode_ctx23(br_ci[b], /*ica=*/false, dcfn_detail::universal_payoff_psi20, tmp_in + bdim);
            v4_.accum_layer0_preact(tmp_in, bdim, in_dim, p0, false);
            float* dst = act0 + static_cast<size_t>(b) * H0;
            for (int j = 0; j < H0; ++j) dst[j] = std::max(0.0f, p0[j]);
        }

        float raw_v[3]{};
        alignas(64) float h_last[3 * dcfn_v4::MAX_HID];
        v4_.forward_from_layer(1, act0, H0, n_br, raw_v, with_outcomes ? h_last : nullptr);

        float eq_br[3]{};
        for (int b = 0; b < n_br; ++b) {
            const auto bnds = dcfn_detail::structural_bounds(limits, br_ci[b]);
            eq_br[b] = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v[b]);
        }

        CubefulOutcomes o_nd{}, o_tk{};
        std::array<float, 5> cl_probs{};
        const bool want_cl = with_outcomes && v4_.has_cubeless6;
        if (with_outcomes) {
            o_nd = v4_.readout_outcomes78<
                decltype(dcfn_detail::outcome_structural_mask78)&,
                decltype(dcfn_detail::owner_to_code)&,
                CubefulOutcomes>(
                h_last, limits, br_ci[0],
                dcfn_detail::outcome_structural_mask78,
                dcfn_detail::owner_to_code,
                want_cl ? &cl_probs : nullptr,
                nullptr);
            if (legal) {
                o_tk = v4_.readout_outcomes78<
                    decltype(dcfn_detail::outcome_structural_mask78)&,
                    decltype(dcfn_detail::owner_to_code)&,
                    CubefulOutcomes>(
                    h_last + v4_.H_last, limits, br_ci[1],
                    dcfn_detail::outcome_structural_mask78,
                    dcfn_detail::owner_to_code);
            }
        }

        DirectCubeDecision cd{};
        if (!legal) {
            cd = {eq_br[0], eq_br[0], 1.0f, eq_br[0], false, true, false, o_nd, o_nd, o_nd};
        } else {
            const float bev_cap = has_cap_bev ? (4.0f * eq_br[2]) : std::numeric_limits<float>::infinity();
            cd = dcfn_detail::combine_nd_take_direct(
                eq_br[0], eq_br[1], roller_ci, bev_cap,
                with_outcomes ? &o_nd : nullptr,
                with_outcomes ? &o_tk : nullptr);
        }
        if (want_cl) {
            cd.has_cubeless = true;
            cd.probs = cl_probs;
            cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_probs, roller_ci);
        }
        return cd;
    }

    std::vector<DirectMoveEval> eval_checker_1ply_v4(const Board& mover_board,
                                                     int die1, int die2,
                                                     const CubeInfo& mover_ci,
                                                     bool with_outcomes) const
    {
        static thread_local std::vector<Board> tls_cands;
        static thread_local std::vector<float> tls_act0;
        static thread_local std::vector<int> tls_nn_idx;
        static thread_local std::vector<ridge_detail::OutcomeLimits> tls_nn_lim;
        static thread_local std::vector<float> tls_raw_vals;
        static thread_local std::vector<float> tls_h_last;

        tls_cands.clear();
        possible_boards_unsorted(mover_board, die1, die2, tls_cands);
        std::vector<DirectMoveEval> out;
        if (tls_cands.empty()) return out;

        const int n = static_cast<int>(tls_cands.size());
        out.resize(n);
        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        const bool opp_ica = can_double(opp_ci);

        const Board par_opp_b = flip(mover_board);
        const int in_dim = v4_.in_dim;
        const int bdim = v4_.board_dim;
        const bool pre_race = is_race(mover_board);
        int base_front = 0;
        const float* base_aux80 = nullptr;
        alignas(64) float par_vec[dcfn_v4::IN_DIM]{};
        if (in_dim == dcfn_v4::IN_DIM_320) {
            dcfn_v4::encode_board297_impl(par_opp_b, mover_board, nullptr, nullptr, 0, par_vec, &base_front);
            if (!pre_race) {
                base_aux80 = par_vec + 203;
            }
            dcfn_v4::encode_ctx23(opp_ci, opp_ica, dcfn_detail::universal_payoff_psi20, par_vec + bdim);
        } else {
            dcfn_v4::encode_full224(par_opp_b, opp_ci, opp_ica, dcfn_detail::universal_payoff_psi20, par_vec);
        }
        alignas(64) float p0[dcfn_v4::MAX_HID];
        v4_.accum_layer0_preact(par_vec, 0, in_dim, p0, true);

        const int H0 = v4_.H0_pad;
        if (tls_act0.size() < static_cast<size_t>(n) * H0) {
            tls_act0.resize(static_cast<size_t>(std::max(64, n)) * H0);
        }
        tls_nn_idx.clear();
        tls_nn_lim.clear();

        for (int i = 0; i < n; ++i) {
            const Board& post_b = tls_cands[i];
            const Board opp_b = flip(post_b);
            const GameResult over = check_game_over(opp_b);
            int award = static_cast<int>(over);
            if (!award) award = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
            if (award != 0) {
                if (over != GameResult::NOT_OVER || !opp_ica) {
                    const float opp_opt = dcfn_detail::award_equity_norm(award, opp_ci);
                    const auto opp_o = with_outcomes ? dcfn_detail::terminal_award_outcomes(award, opp_ci) : CubefulOutcomes{};
                    out[i] = {post_b, -opp_opt, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(opp_o) : CubefulOutcomes{}};
                } else {
                    CubeInfo taken = opp_ci;
                    taken.cube_value = 2 * opp_ci.cube_value;
                    taken.owner = CubeOwner::OPPONENT;
                    const auto o_nd = dcfn_detail::terminal_award_outcomes(award, opp_ci);
                    const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                    const auto cd = dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(award, opp_ci),
                        dcfn_detail::award_equity_norm(award, taken),
                        opp_ci, std::numeric_limits<float>::infinity(),
                        with_outcomes ? &o_nd : nullptr,
                        with_outcomes ? &o_tk : nullptr);
                    out[i] = {post_b, -cd.optimal_equity, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(cd.outcomes_optimal) : CubefulOutcomes{}};
                }
                if (with_outcomes && v4_.has_cubeless6) {
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(dcfn_detail::terminal_cubeless_probs(award));
                    out[i].has_cubeless = true;
                    out[i].probs = mv_p;
                    out[i].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                }
                continue;
            }

            const bool race = is_race(post_b);
            const auto limits = ridge_detail::outcome_limits(opp_b, race);
            alignas(64) float x_child[dcfn_v4::IN_BOARD_DIM_320];
            if (in_dim == dcfn_v4::IN_DIM_320) {
                dcfn_v4::encode_board297_impl(opp_b, post_b,
                                              base_aux80 ? &mover_board : nullptr,
                                              base_aux80, base_front, x_child);
            } else {
                dcfn_v4::encode_board201(opp_b, x_child);
            }
            const int slot = static_cast<int>(tls_nn_idx.size());
            v4_.layer0_from_delta(p0, par_vec, x_child, bdim,
                                  tls_act0.data() + static_cast<size_t>(slot) * H0);
            tls_nn_idx.push_back(i);
            tls_nn_lim.push_back(limits);
        }

        const int nb = static_cast<int>(tls_nn_idx.size());
        if (nb > 0) {
            if (static_cast<int>(tls_raw_vals.size()) < nb) tls_raw_vals.resize(std::max(64, nb));
            if (with_outcomes && tls_h_last.size() < static_cast<size_t>(nb) * v4_.H_last) {
                tls_h_last.resize(static_cast<size_t>(std::max(64, nb)) * v4_.H_last);
            }
            v4_.forward_from_layer(1, tls_act0.data(), H0, nb, tls_raw_vals.data(),
                                   with_outcomes ? tls_h_last.data() : nullptr);
            const bool want_cl = with_outcomes && v4_.has_cubeless6;
            for (int j = 0; j < nb; ++j) {
                const int i = tls_nn_idx[j];
                const auto bnds = dcfn_detail::structural_bounds(tls_nn_lim[j], opp_ci);
                const float opp_opt = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(tls_raw_vals[j]);
                CubefulOutcomes mover_o{};
                std::array<float, 5> opp_cl{};
                if (with_outcomes) {
                    const auto opp_o = v4_.readout_outcomes78<
                        decltype(dcfn_detail::outcome_structural_mask78)&,
                        decltype(dcfn_detail::owner_to_code)&,
                        CubefulOutcomes>(
                        tls_h_last.data() + static_cast<size_t>(j) * v4_.H_last,
                        tls_nn_lim[j], opp_ci,
                        dcfn_detail::outcome_structural_mask78,
                        dcfn_detail::owner_to_code,
                        want_cl ? &opp_cl : nullptr,
                        nullptr);
                    mover_o = dcfn_detail::flip_outcomes(opp_o);
                }
                out[i] = {tls_cands[i], -opp_opt, 0.0f, mover_o};
                if (want_cl) {
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(opp_cl);
                    out[i].has_cubeless = true;
                    out[i].probs = mv_p;
                    out[i].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                }
            }
        }

        std::sort(out.begin(), out.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = out[0].equity;
        for (auto& m : out) m.equity_diff = m.equity - best_eq;
        return out;
    }

    // Exact 21-roll 1-ply Bellman backup for (roller_b, roller_ci, ica=0) sharing ONE parent p0 across all 21 rolls!
    // Optional train_bdb is used ONLY during offline/self-play training for exact dead-cube <=6-pt bearoff target closure.
    float eval_v4_21rolls(const Board& roller_b,
                          const CubeInfo& roller_ci,
                          const BearoffDB* train_bdb,
                          float* out_roll_eq21 = nullptr,
                          Board* out_roll_post21 = nullptr,
                          uint8_t* out_roll_has21 = nullptr) const
    {
        const GameResult over0 = check_game_over(roller_b);
        if (over0 != GameResult::NOT_OVER) {
            const float v = dcfn_detail::award_equity_norm(static_cast<int>(over0), roller_ci);
            if (out_roll_eq21) for (int r = 0; r < 21; ++r) out_roll_eq21[r] = v;
            if (out_roll_has21) std::memset(out_roll_has21, 0, 21);
            return v;
        }
        if (train_bdb && train_bdb->is_loaded() && cube_is_dead(roller_ci) && train_bdb->is_bearoff(roller_b) && !out_roll_post21) {
            const auto p = train_bdb->lookup_probs(roller_b, /*post_move=*/false);
            float v = 0.0f;
            if (roller_ci.is_money()) {
                v = 2.0f * p[0] - 1.0f + p[1] + p[2] - p[3] - p[4];
            } else {
                const float mwc = cubeless_mwc(p, roller_ci.match.away1, roller_ci.match.away2,
                                               roller_ci.cube_value, roller_ci.match.is_crawford);
                v = mwc2eq(mwc, roller_ci.match.away1, roller_ci.match.away2,
                           roller_ci.cube_value, roller_ci.match.is_crawford);
            }
            if (out_roll_eq21) for (int r = 0; r < 21; ++r) out_roll_eq21[r] = v;
            return v;
        }

        const CubeInfo opp_ci = flip_cube_perspective(roller_ci);
        const bool opp_ica = can_double(opp_ci);
        const bool opp_dead_bdb = (train_bdb && train_bdb->is_loaded() && cube_is_dead(opp_ci));

        const Board par_opp_b = flip(roller_b);
        const int in_dim = v4_.in_dim;
        const int bdim = v4_.board_dim;
        const bool pre_race = is_race(roller_b);
        int base_front = 0;
        const float* base_aux80 = nullptr;
        alignas(64) float par_vec[dcfn_v4::IN_DIM]{};
        if (in_dim == dcfn_v4::IN_DIM_320) {
            dcfn_v4::encode_board297_impl(par_opp_b, roller_b, nullptr, nullptr, 0, par_vec, &base_front);
            if (!pre_race) {
                base_aux80 = par_vec + 203;
            }
            dcfn_v4::encode_ctx23(opp_ci, opp_ica, dcfn_detail::universal_payoff_psi20, par_vec + bdim);
        } else {
            dcfn_v4::encode_full224(par_opp_b, opp_ci, opp_ica, dcfn_detail::universal_payoff_psi20, par_vec);
        }
        alignas(64) float p0[dcfn_v4::MAX_HID];
        v4_.accum_layer0_preact(par_vec, 0, in_dim, p0, true);

        const int H0 = v4_.H0_pad;
        struct UniqPend {
            Board post_b;
            ridge_detail::OutcomeLimits limits;
        };
        struct RollUidRef {
            int8_t roll_idx;
            int16_t uid;
        };

        static thread_local std::vector<float> tls_act0;
        static thread_local std::vector<UniqPend> tls_uniq;
        static thread_local std::vector<RollUidRef> tls_refs;
        static thread_local std::vector<Board> tls_cands;
        tls_uniq.clear();
        tls_refs.clear();
        if (tls_act0.size() < 512u * static_cast<size_t>(H0)) {
            tls_act0.resize(512u * static_cast<size_t>(H0));
        }

        static constexpr size_t DEDUP_SZ = 1024;
        uint64_t ht_key[DEDUP_SZ]{};
        int16_t ht_uid[DEDUP_SZ];

        float best_eq[21];
        Board best_post[21]{};
        uint8_t has_mv[21]{};
        for (int r = 0; r < 21; ++r) best_eq[r] = -1e30f;

        bool need_pass_eval = false;
        int pass_slot = -1;
        ridge_detail::OutcomeLimits pass_limits{};

        for (int r = 0; r < 21; ++r) {
            const auto& rl = dcfn_detail::ROLLS_21[r];
            tls_cands.clear();
            possible_boards_unsorted(roller_b, rl.d1, rl.d2, tls_cands);
            if (tls_cands.empty()) {
                has_mv[r] = 0;
                need_pass_eval = true;
                continue;
            }
            has_mv[r] = 1;
            for (const Board& pb : tls_cands) {
                const uint64_t hk = dcfn_detail::hash_board26_fast(pb);
                size_t idx = static_cast<size_t>(hk) & (DEDUP_SZ - 1u);
                int16_t hit_uid = -1;
                while (ht_key[idx] != 0ULL) {
                    if (ht_key[idx] == hk && tls_uniq[static_cast<size_t>(ht_uid[idx])].post_b == pb) {
                        hit_uid = ht_uid[idx];
                        break;
                    }
                    idx = (idx + 1u) & (DEDUP_SZ - 1u);
                }
                if (hit_uid >= 0) {
                    tls_refs.push_back({static_cast<int8_t>(r), hit_uid});
                    continue;
                }

                const Board ob = flip(pb);
                const GameResult gov = check_game_over(ob);
                int aw = static_cast<int>(gov);
                if (!aw) aw = ridge_detail::certain_next_award(ob, player_borne_off(ob));
                if (aw != 0) {
                    float eq_c = 0.0f;
                    if (gov != GameResult::NOT_OVER || !opp_ica) {
                        eq_c = -dcfn_detail::award_equity_norm(aw, opp_ci);
                    } else {
                        CubeInfo tk = opp_ci;
                        tk.cube_value = 2 * opp_ci.cube_value;
                        tk.owner = CubeOwner::OPPONENT;
                        eq_c = -dcfn_detail::combine_nd_take_direct(
                            dcfn_detail::award_equity_norm(aw, opp_ci),
                            dcfn_detail::award_equity_norm(aw, tk),
                            opp_ci).optimal_equity;
                    }
                    if (eq_c > best_eq[r] || (eq_c == best_eq[r] && pb < best_post[r])) {
                        best_eq[r] = eq_c;
                        best_post[r] = pb;
                    }
                    continue;
                }
                if (opp_dead_bdb && train_bdb->is_bearoff(ob)) {
                    const auto p = train_bdb->lookup_probs(ob, /*post_move=*/false);
                    float opp_v = 0.0f;
                    if (opp_ci.is_money()) {
                        opp_v = 2.0f * p[0] - 1.0f + p[1] + p[2] - p[3] - p[4];
                    } else {
                        const float mwc = cubeless_mwc(p, opp_ci.match.away1, opp_ci.match.away2,
                                                       opp_ci.cube_value, opp_ci.match.is_crawford);
                        opp_v = mwc2eq(mwc, opp_ci.match.away1, opp_ci.match.away2,
                                       opp_ci.cube_value, opp_ci.match.is_crawford);
                    }
                    const float eq_c = -opp_v;
                    if (eq_c > best_eq[r] || (eq_c == best_eq[r] && pb < best_post[r])) {
                        best_eq[r] = eq_c;
                        best_post[r] = pb;
                    }
                    continue;
                }

                const size_t slot = tls_uniq.size();
                if ((slot + 2u) * static_cast<size_t>(H0) > tls_act0.size()) {
                    tls_act0.resize((slot + 256u) * static_cast<size_t>(H0));
                }
                const bool rc = is_race(pb);
                const auto lim = ridge_detail::outcome_limits(ob, rc);
                alignas(64) float x_child[dcfn_v4::IN_BOARD_DIM_320];
                if (in_dim == dcfn_v4::IN_DIM_320) {
                    dcfn_v4::encode_board297_impl(ob, pb,
                                                  base_aux80 ? &roller_b : nullptr,
                                                  base_aux80, base_front, x_child);
                } else {
                    dcfn_v4::encode_board201(ob, x_child);
                }
                v4_.layer0_from_delta(p0, par_vec, x_child, bdim,
                                      tls_act0.data() + slot * static_cast<size_t>(H0));
                const int16_t uid = static_cast<int16_t>(slot);
                if (slot < 768u) {
                    ht_key[idx] = hk;
                    ht_uid[idx] = uid;
                }
                tls_uniq.push_back({pb, lim});
                tls_refs.push_back({static_cast<int8_t>(r), uid});
            }
        }

        if (need_pass_eval) {
            pass_slot = static_cast<int>(tls_uniq.size());
            if (static_cast<size_t>(pass_slot + 1) * static_cast<size_t>(H0) > tls_act0.size()) {
                tls_act0.resize(static_cast<size_t>(pass_slot + 16) * static_cast<size_t>(H0));
            }
            float* dst = tls_act0.data() + static_cast<size_t>(pass_slot) * static_cast<size_t>(H0);
            for (int j = 0; j < H0; ++j) dst[j] = std::max(0.0f, p0[j]);
            pass_limits = ridge_detail::outcome_limits(par_opp_b, is_race(par_opp_b));
        }

        const int n_uniq = static_cast<int>(tls_uniq.size());
        const int total_nn = n_uniq + (need_pass_eval ? 1 : 0);
        if (total_nn > 0) {
            static thread_local std::vector<float> tls_raw;
            static thread_local std::vector<float> tls_eq;
            if (static_cast<int>(tls_raw.size()) < total_nn) tls_raw.resize(total_nn);
            if (static_cast<int>(tls_eq.size()) < n_uniq) tls_eq.resize(std::max(64, n_uniq));
            v4_.forward_from_layer(1, tls_act0.data(), H0, total_nn, tls_raw.data(), nullptr);

            for (int j = 0; j < n_uniq; ++j) {
                const auto bnds = dcfn_detail::structural_bounds(tls_uniq[static_cast<size_t>(j)].limits, opp_ci);
                const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(tls_raw[static_cast<size_t>(j)]);
                tls_eq[static_cast<size_t>(j)] = -opp_v;
            }
            for (const auto& rf : tls_refs) {
                const int r = rf.roll_idx;
                const auto uid = static_cast<size_t>(rf.uid);
                const float eq_c = tls_eq[uid];
                const Board& pb = tls_uniq[uid].post_b;
                if (eq_c > best_eq[r] || (eq_c == best_eq[r] && pb < best_post[r])) {
                    best_eq[r] = eq_c;
                    best_post[r] = pb;
                }
            }
            if (need_pass_eval) {
                const auto bnds = dcfn_detail::structural_bounds(pass_limits, opp_ci);
                const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(tls_raw[pass_slot]);
                const float pass_eq = -opp_v;
                for (int r = 0; r < 21; ++r) {
                    if (!has_mv[r]) best_eq[r] = pass_eq;
                }
            }
        }

        double mean_eq = 0.0;
        for (int r = 0; r < 21; ++r) {
            mean_eq += (static_cast<double>(dcfn_detail::ROLLS_21[r].weight) / 36.0) * static_cast<double>(best_eq[r]);
            if (out_roll_eq21) out_roll_eq21[r] = best_eq[r];
            if (out_roll_post21) out_roll_post21[r] = best_post[r];
            if (out_roll_has21) out_roll_has21[r] = has_mv[r];
        }
        return static_cast<float>(mean_eq);
    }

    // =========================================================================
    // DCFN v5 (808-State Asymmetric ResReGLU Funnel + 16-Expert Readout) Methods
    // =========================================================================
    const dcfn_v5::CompiledCtxV5& get_compiled_ctx_v5(const CubeInfo& ci, bool ica, bool need_out78) const {
        static constexpr size_t N_SETS = 16;
        static constexpr size_t WAYS = 4;
        struct V5CtxSlot {
            uint64_t stamp = 0;
            dcfn_v5::CompiledCtxV5 cctx{};
        };
        static thread_local std::vector<V5CtxSlot> tls_cache;
        static thread_local uint64_t tls_stamp = 0;
        if (tls_cache.size() != N_SETS * WAYS) tls_cache.resize(N_SETS * WAYS);

        uint64_t key = dcfn_detail::context_key(engine_id_, ci) ^ (ica ? 0x9E3779B97F4A7C15ULL : 0x517CC1B727220A95ULL);
        if (key == 0ULL) key = 1ULL;
        const size_t base = (static_cast<size_t>(key) & (N_SETS - 1u)) * WAYS;

        auto same_ci = [](const CubeInfo& a, const CubeInfo& b) -> bool {
            return a.cube_value == b.cube_value &&
                   a.owner == b.owner &&
                   a.match.away1 == b.match.away1 &&
                   a.match.away2 == b.match.away2 &&
                   a.match.is_crawford == b.match.is_crawford &&
                   a.jacoby == b.jacoby &&
                   a.beaver == b.beaver &&
                   a.max_cube_value == b.max_cube_value;
        };

        V5CtxSlot* hit = nullptr;
        size_t lru_w = 0;
        uint64_t min_st = std::numeric_limits<uint64_t>::max();
        for (size_t w = 0; w < WAYS; ++w) {
            auto& sl = tls_cache[base + w];
            if (sl.cctx.cache_key == key && sl.cctx.cached_ica == ica && same_ci(sl.cctx.cached_ci, ci)) {
                hit = &sl;
                break;
            }
            if (sl.stamp < min_st) {
                min_st = sl.stamp;
                lru_w = w;
            }
        }
        if (!hit) {
            hit = &tls_cache[base + lru_w];
            float ctx23[dcfn_v5::CTX_DIM];
            dcfn_v4::encode_ctx23(ci, ica, dcfn_detail::universal_payoff_psi20, ctx23);
            v5_.compile_ctx(ctx23, hit->cctx, need_out78);
            hit->cctx.cache_key = key;
            hit->cctx.cached_ci = ci;
            hit->cctx.cached_ica = ica;
        } else if (need_out78 && !hit->cctx.has_out78) {
            v5_.ensure_ctx_out78(hit->cctx);
        }
        hit->stamp = ++tls_stamp;
        return hit->cctx;
    }

    float eval_v5_single_val(const Board& roller_board,
                             const CubeInfo& roller_ci,
                             bool ica,
                             CubefulOutcomes* out_outcomes) const
    {
        const GameResult over = check_game_over(roller_board);
        int award = static_cast<int>(over);
        if (!award) award = ridge_detail::certain_next_award(roller_board, player_borne_off(roller_board));
        if (award != 0) {
            if (over != GameResult::NOT_OVER || !ica || !can_double(roller_ci)) {
                if (out_outcomes) *out_outcomes = dcfn_detail::terminal_award_outcomes(award, roller_ci);
                return dcfn_detail::award_equity_norm(award, roller_ci);
            }
            CubeInfo tk = roller_ci;
            tk.cube_value = 2 * roller_ci.cube_value;
            tk.owner = CubeOwner::OPPONENT;
            const auto o_nd = out_outcomes ? dcfn_detail::terminal_award_outcomes(award, roller_ci) : CubefulOutcomes{};
            const auto o_tk = out_outcomes ? dcfn_detail::terminal_award_outcomes(award, tk) : CubefulOutcomes{};
            const auto cd = dcfn_detail::combine_nd_take_direct(
                dcfn_detail::award_equity_norm(award, roller_ci),
                dcfn_detail::award_equity_norm(award, tk),
                roller_ci, std::numeric_limits<float>::infinity(),
                out_outcomes ? &o_nd : nullptr,
                out_outcomes ? &o_tk : nullptr);
            if (out_outcomes) *out_outcomes = cd.outcomes_optimal;
            return cd.optimal_equity;
        }

        const Board post_b = flip(roller_board);
        alignas(64) float glob101[dcfn_v5::GLOB_DIM];
        ridge_detail::OutcomeLimits limits{};
        dcfn_v5::encode_glob101_impl(roller_board, post_b, nullptr, nullptr, 0, glob101, &limits);
        const auto bounds = dcfn_detail::structural_bounds(limits, roller_ci);

        alignas(64) float p0_board[dcfn_v5::MAX_STEM_2S];
        v5_.compute_board_stem_preact(post_b, glob101, p0_board);

        const auto& cctx = get_compiled_ctx_v5(roller_ci, ica, out_outcomes != nullptr);

        dcfn_v5::UnifiedDcfnV5::vec_add_inplace(p0_board, cctx.stem_ctx_b, v5_.S2);
        alignas(64) float h0[dcfn_v5::MAX_STEM_S];
        dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(p0_board, v5_.S, h0);

        float raw_v = 0.0f;
        alignas(64) float feat[dcfn_v5::MAX_FEAT_DIM];
        v5_.forward_from_h0(h0, glob101, &cctx, nullptr, 1, &raw_v, out_outcomes ? feat : nullptr);
        if (out_outcomes) {
            *out_outcomes = v5_.readout_outcomes78<
                decltype(dcfn_detail::outcome_structural_mask78)&,
                decltype(dcfn_detail::owner_to_code)&,
                CubefulOutcomes>(
                feat, cctx, limits, roller_ci,
                dcfn_detail::outcome_structural_mask78,
                dcfn_detail::owner_to_code);
        }
        return (bounds.high - bounds.low <= 1e-6f) ? bounds.low : bounds.apply(raw_v);
    }

    DirectCubeDecision eval_cube_1ply_v5(const Board& roller_board,
                                         const CubeInfo& roller_ci,
                                         bool with_outcomes) const
    {
        const Board post_b = flip(roller_board);
        alignas(64) float glob101[dcfn_v5::GLOB_DIM];
        ridge_detail::OutcomeLimits limits{};
        dcfn_v5::encode_glob101_impl(roller_board, post_b, nullptr, nullptr, 0, glob101, &limits);

        alignas(64) float p0_board[dcfn_v5::MAX_STEM_2S];
        v5_.compute_board_stem_preact(post_b, glob101, p0_board);

        const bool legal = can_double(roller_ci);
        const bool has_cap_bev = legal && roller_ci.is_money() && roller_ci.max_cube_value > 0 && can_beaver(roller_ci);
        const int n_br = !legal ? 1 : (has_cap_bev ? 3 : 2);

        CubeInfo br_ci[3];
        br_ci[0] = roller_ci;
        if (legal) {
            br_ci[1] = roller_ci;
            br_ci[1].cube_value = 2 * roller_ci.cube_value;
            br_ci[1].owner = CubeOwner::OPPONENT;
            if (has_cap_bev) {
                br_ci[2] = roller_ci;
                br_ci[2].cube_value = 4 * roller_ci.cube_value;
                br_ci[2].owner = CubeOwner::OPPONENT;
            }
        }

        const dcfn_v5::CompiledCtxV5* cctx_ptrs[3];
        alignas(64) float h0_br[3 * dcfn_v5::MAX_STEM_S];
        alignas(64) float ph_br[3 * dcfn_v5::PHASE_DIM];

        for (int b = 0; b < n_br; ++b) {
            cctx_ptrs[b] = &get_compiled_ctx_v5(br_ci[b], /*ica=*/false, with_outcomes && b < 2);
            alignas(64) float z0[dcfn_v5::MAX_STEM_2S];
            std::memcpy(z0, p0_board, static_cast<size_t>(v5_.S2) * sizeof(float));
            dcfn_v5::UnifiedDcfnV5::vec_add_inplace(z0, cctx_ptrs[b]->stem_ctx_b, v5_.S2);
            dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(z0, v5_.S, h0_br + static_cast<size_t>(b) * v5_.S);
            std::memcpy(ph_br + static_cast<size_t>(b) * dcfn_v5::PHASE_DIM, glob101, dcfn_v5::PHASE_DIM * sizeof(float));
        }

        float raw_v[3]{};
        alignas(64) float feat_br[3 * dcfn_v5::MAX_FEAT_DIM];
        v5_.forward_from_h0(h0_br, ph_br, nullptr, cctx_ptrs, n_br, raw_v, with_outcomes ? feat_br : nullptr);

        float eq_br[3]{};
        for (int b = 0; b < n_br; ++b) {
            const auto bnds = dcfn_detail::structural_bounds(limits, br_ci[b]);
            eq_br[b] = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(raw_v[b]);
        }

        CubefulOutcomes o_nd{}, o_tk{};
        std::array<float, 5> cl_probs{};
        const bool want_cl = with_outcomes && v5_.has_cubeless6;
        if (with_outcomes) {
            o_nd = v5_.readout_outcomes78<
                decltype(dcfn_detail::outcome_structural_mask78)&,
                decltype(dcfn_detail::owner_to_code)&,
                CubefulOutcomes>(
                feat_br, *cctx_ptrs[0], limits, br_ci[0],
                dcfn_detail::outcome_structural_mask78,
                dcfn_detail::owner_to_code,
                want_cl ? &cl_probs : nullptr,
                nullptr);
            if (legal) {
                o_tk = v5_.readout_outcomes78<
                    decltype(dcfn_detail::outcome_structural_mask78)&,
                    decltype(dcfn_detail::owner_to_code)&,
                    CubefulOutcomes>(
                    feat_br + v5_.feat_dim, *cctx_ptrs[1], limits, br_ci[1],
                    dcfn_detail::outcome_structural_mask78,
                    dcfn_detail::owner_to_code);
            }
        }

        DirectCubeDecision cd{};
        if (!legal) {
            cd = {eq_br[0], eq_br[0], 1.0f, eq_br[0], false, true, false, o_nd, o_nd, o_nd};
        } else {
            const float bev_cap = has_cap_bev ? (4.0f * eq_br[2]) : std::numeric_limits<float>::infinity();
            cd = dcfn_detail::combine_nd_take_direct(
                eq_br[0], eq_br[1], roller_ci, bev_cap,
                with_outcomes ? &o_nd : nullptr,
                with_outcomes ? &o_tk : nullptr);
        }
        if (want_cl) {
            cd.has_cubeless = true;
            cd.probs = cl_probs;
            cd.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(cl_probs, roller_ci);
        }
        return cd;
    }

    std::vector<DirectMoveEval> eval_checker_1ply_v5(const Board& mover_board,
                                                     int die1, int die2,
                                                     const CubeInfo& mover_ci,
                                                     bool with_outcomes) const
    {
        static thread_local std::vector<Board> tls_cands;
        static thread_local std::vector<float> tls_h0;
        static thread_local std::vector<float> tls_ph16;
        static thread_local std::vector<int> tls_nn_idx;
        static thread_local std::vector<ridge_detail::OutcomeLimits> tls_nn_lim;
        static thread_local std::vector<float> tls_raw_vals;
        static thread_local std::vector<float> tls_feat;

        tls_cands.clear();
        possible_boards_unsorted(mover_board, die1, die2, tls_cands);
        std::vector<DirectMoveEval> out;
        if (tls_cands.empty()) return out;

        const int n = static_cast<int>(tls_cands.size());
        out.resize(n);
        const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
        const bool opp_ica = can_double(opp_ci);

        tls_nn_idx.clear();
        tls_nn_lim.clear();

        // First scan exact terminal / guaranteed-bearoff candidates before computing any parent BG80 or stem!
        for (int i = 0; i < n; ++i) {
            const Board& post_b = tls_cands[i];
            const Board opp_b = flip(post_b);
            const GameResult over = check_game_over(opp_b);
            int award = static_cast<int>(over);
            if (!award) award = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
            if (award != 0) {
                if (over != GameResult::NOT_OVER || !opp_ica) {
                    const float opp_opt = dcfn_detail::award_equity_norm(award, opp_ci);
                    const auto opp_o = with_outcomes ? dcfn_detail::terminal_award_outcomes(award, opp_ci) : CubefulOutcomes{};
                    out[i] = {post_b, -opp_opt, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(opp_o) : CubefulOutcomes{}};
                } else {
                    CubeInfo taken = opp_ci;
                    taken.cube_value = 2 * opp_ci.cube_value;
                    taken.owner = CubeOwner::OPPONENT;
                    const auto o_nd = dcfn_detail::terminal_award_outcomes(award, opp_ci);
                    const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                    const auto cd = dcfn_detail::combine_nd_take_direct(
                        dcfn_detail::award_equity_norm(award, opp_ci),
                        dcfn_detail::award_equity_norm(award, taken),
                        opp_ci, std::numeric_limits<float>::infinity(),
                        with_outcomes ? &o_nd : nullptr,
                        with_outcomes ? &o_tk : nullptr);
                    out[i] = {post_b, -cd.optimal_equity, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(cd.outcomes_optimal) : CubefulOutcomes{}};
                }
                if (with_outcomes && v5_.has_cubeless6) {
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(dcfn_detail::terminal_cubeless_probs(award));
                    out[i].has_cubeless = true;
                    out[i].probs = mv_p;
                    out[i].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                }
                continue;
            }
            tls_nn_idx.push_back(i);
        }

        const int nb = static_cast<int>(tls_nn_idx.size());
        if (nb > 0) {
            const auto& cctx = get_compiled_ctx_v5(opp_ci, opp_ica, with_outcomes);
            if (tls_h0.size() < static_cast<size_t>(nb) * v5_.S) {
                tls_h0.resize(static_cast<size_t>(std::max(64, nb)) * v5_.S);
                tls_ph16.resize(static_cast<size_t>(std::max(64, nb)) * dcfn_v5::PHASE_DIM);
            }
            tls_nn_lim.resize(static_cast<size_t>(nb));

            if (nb <= 2) {
                // Fast-path for 1-2 candidate moves: encode child directly without parent BG80 or parent stem overhead!
                for (int slot = 0; slot < nb; ++slot) {
                    const Board& post_b = tls_cands[static_cast<size_t>(tls_nn_idx[static_cast<size_t>(slot)])];
                    const Board opp_b = flip(post_b);
                    alignas(64) float child_g101[dcfn_v5::GLOB_DIM];
                    dcfn_v5::encode_glob101_impl(opp_b, post_b, nullptr, nullptr, 0, child_g101, &tls_nn_lim[static_cast<size_t>(slot)]);
                    alignas(64) float z_child[dcfn_v5::MAX_STEM_2S];
                    v5_.compute_board_stem_preact(post_b, child_g101, z_child);
                    dcfn_v5::UnifiedDcfnV5::vec_add_inplace(z_child, cctx.stem_ctx_b, v5_.S2);
                    dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(z_child, v5_.S, tls_h0.data() + static_cast<size_t>(slot) * v5_.S);
                    std::memcpy(tls_ph16.data() + static_cast<size_t>(slot) * dcfn_v5::PHASE_DIM,
                                child_g101, dcfn_v5::PHASE_DIM * sizeof(float));
                }
            } else {
                const Board par_opp_b = flip(mover_board);
                const bool pre_race = is_race(mover_board);
                int base_front = 0;
                alignas(64) float par_g101[dcfn_v5::GLOB_DIM];
                dcfn_v5::encode_glob101_impl(par_opp_b, mover_board, nullptr, nullptr, 0, par_g101, nullptr, &base_front);
                const float* base_aux80 = pre_race ? nullptr : (par_g101 + 7);

                int par_bo4[4]{};
                alignas(64) float p0_slot[dcfn_v5::MAX_STEM_2S];
                v5_.compute_board_stem_preact(mover_board, par_g101, p0_slot, par_bo4);
                dcfn_v5::UnifiedDcfnV5::vec_add_inplace(p0_slot, cctx.stem_ctx_b, v5_.S2);

                static thread_local std::vector<float> tls_z_work;
                static thread_local std::vector<float> tls_dv101;
                if (tls_z_work.size() < static_cast<size_t>(nb) * v5_.S2) {
                    tls_z_work.resize(static_cast<size_t>(std::max(64, nb)) * v5_.S2);
                    tls_dv101.resize(static_cast<size_t>(std::max(64, nb)) * dcfn_v5::GLOB_DIM);
                }

                for (int slot = 0; slot < nb; ++slot) {
                    const Board& post_b = tls_cands[static_cast<size_t>(tls_nn_idx[static_cast<size_t>(slot)])];
                    const Board opp_b = flip(post_b);
                    alignas(64) float child_g101[dcfn_v5::GLOB_DIM];
                    dcfn_v5::encode_glob101_impl(opp_b, post_b,
                                                 base_aux80 ? &mover_board : nullptr,
                                                 base_aux80, base_front, child_g101, &tls_nn_lim[static_cast<size_t>(slot)]);
                    float* z_child = tls_z_work.data() + static_cast<size_t>(slot) * v5_.S2;
                    std::memcpy(z_child, p0_slot, static_cast<size_t>(v5_.S2) * sizeof(float));
                    v5_.apply_board_emb_delta_only(mover_board, par_bo4, post_b, z_child);
                    float* dv_row = tls_dv101.data() + static_cast<size_t>(slot) * dcfn_v5::GLOB_DIM;
                    for (int k = 0; k < dcfn_v5::GLOB_DIM; ++k) dv_row[k] = child_g101[k] - par_g101[k];
                    std::memcpy(tls_ph16.data() + static_cast<size_t>(slot) * dcfn_v5::PHASE_DIM,
                                child_g101, dcfn_v5::PHASE_DIM * sizeof(float));
                }
                v5_.accum_glob_deltas_tiled(tls_dv101.data(), nb, tls_z_work.data(), tls_h0.data());
            }
            if (static_cast<int>(tls_raw_vals.size()) < nb) tls_raw_vals.resize(std::max(64, nb));
            if (with_outcomes && tls_feat.size() < static_cast<size_t>(nb) * v5_.feat_dim) {
                tls_feat.resize(static_cast<size_t>(std::max(64, nb)) * v5_.feat_dim);
            }
            v5_.forward_from_h0(tls_h0.data(), tls_ph16.data(), &cctx, nullptr, nb, tls_raw_vals.data(),
                                with_outcomes ? tls_feat.data() : nullptr);
            const bool want_cl = with_outcomes && v5_.has_cubeless6;
            for (int j = 0; j < nb; ++j) {
                const int i = tls_nn_idx[j];
                const auto bnds = dcfn_detail::structural_bounds(tls_nn_lim[j], opp_ci);
                const float opp_opt = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(tls_raw_vals[j]);
                CubefulOutcomes mover_o{};
                std::array<float, 5> opp_cl{};
                if (with_outcomes) {
                    const auto opp_o = v5_.readout_outcomes78<
                        decltype(dcfn_detail::outcome_structural_mask78)&,
                        decltype(dcfn_detail::owner_to_code)&,
                        CubefulOutcomes>(
                        tls_feat.data() + static_cast<size_t>(j) * v5_.feat_dim,
                        cctx, tls_nn_lim[j], opp_ci,
                        dcfn_detail::outcome_structural_mask78,
                        dcfn_detail::owner_to_code,
                        want_cl ? &opp_cl : nullptr,
                        nullptr);
                    mover_o = dcfn_detail::flip_outcomes(opp_o);
                }
                out[i] = {tls_cands[i], -opp_opt, 0.0f, mover_o};
                if (want_cl) {
                    const auto mv_p = dcfn_detail::flip_cubeless_probs(opp_cl);
                    out[i].has_cubeless = true;
                    out[i].probs = mv_p;
                    out[i].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                }
            }
        }

        std::sort(out.begin(), out.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
            if (a.equity != b.equity) return a.equity > b.equity;
            return a.board < b.board;
        });
        const float best_eq = out[0].equity;
        for (auto& m : out) m.equity_diff = m.equity - best_eq;
        return out;
    }

    // Cross-turn BLIS chunk fusion for batch_checker_play (n_plies == 1, DCFN v5):
    // Fuses 8..16 consecutive turns (~64..128 candidate moves) into ONE v5_.forward_from_h0 call,
    // cutting L3 trunk weight streaming by ~10x while remaining 100% bit-identical to single-turn evaluation!
    template <typename ReqStruct>
    void eval_checker_1ply_chunk_v5(const ReqStruct* reqs,
                                    size_t n_turns,
                                    bool with_outcomes,
                                    std::vector<DirectMoveEval>* outs) const
    {
        struct PendCand {
            size_t turn_idx;
            int cand_idx;
            ridge_detail::OutcomeLimits lim;
            CubeInfo mover_ci;
            CubeInfo opp_ci;
        };
        static thread_local std::vector<Board> tls_cands;
        static thread_local std::vector<int> tls_nn_idx;
        static thread_local std::vector<float> tls_z_turn;
        static thread_local std::vector<float> tls_dv_turn;
        static thread_local std::vector<float> tls_h0;
        static thread_local std::vector<float> tls_ph16;
        static thread_local std::vector<const dcfn_v5::CompiledCtxV5*> tls_ctx_ptrs;
        static thread_local std::vector<PendCand> tls_pend;
        static thread_local std::vector<float> tls_raw;
        static thread_local std::vector<float> tls_feat;

        tls_pend.clear();
        tls_ctx_ptrs.clear();

        for (size_t t = 0; t < n_turns; ++t) {
            const Board& mover_board = reqs[t].b;
            const CubeInfo& mover_ci = reqs[t].ci;
            auto& out = outs[t];
            out.clear();

            tls_cands.clear();
            possible_boards_unsorted(mover_board, reqs[t].d1, reqs[t].d2, tls_cands);
            if (tls_cands.empty()) continue;

            const int n = static_cast<int>(tls_cands.size());
            out.resize(static_cast<size_t>(n));
            const CubeInfo opp_ci = flip_cube_perspective(mover_ci);
            const bool opp_ica = can_double(opp_ci);

            tls_nn_idx.clear();
            for (int i = 0; i < n; ++i) {
                const Board& post_b = tls_cands[static_cast<size_t>(i)];
                const Board opp_b = flip(post_b);
                const GameResult over = check_game_over(opp_b);
                int award = static_cast<int>(over);
                if (!award) award = ridge_detail::certain_next_award(opp_b, player_borne_off(opp_b));
                if (award != 0) {
                    if (over != GameResult::NOT_OVER || !opp_ica) {
                        const float opp_opt = dcfn_detail::award_equity_norm(award, opp_ci);
                        const auto opp_o = with_outcomes ? dcfn_detail::terminal_award_outcomes(award, opp_ci) : CubefulOutcomes{};
                        out[static_cast<size_t>(i)] = {post_b, -opp_opt, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(opp_o) : CubefulOutcomes{}};
                    } else {
                        CubeInfo taken = opp_ci;
                        taken.cube_value = 2 * opp_ci.cube_value;
                        taken.owner = CubeOwner::OPPONENT;
                        const auto o_nd = dcfn_detail::terminal_award_outcomes(award, opp_ci);
                        const auto o_tk = dcfn_detail::terminal_award_outcomes(award, taken);
                        const auto cd = dcfn_detail::combine_nd_take_direct(
                            dcfn_detail::award_equity_norm(award, opp_ci),
                            dcfn_detail::award_equity_norm(award, taken),
                            opp_ci, std::numeric_limits<float>::infinity(),
                            with_outcomes ? &o_nd : nullptr,
                            with_outcomes ? &o_tk : nullptr);
                        out[static_cast<size_t>(i)] = {post_b, -cd.optimal_equity, 0.0f, with_outcomes ? dcfn_detail::flip_outcomes(cd.outcomes_optimal) : CubefulOutcomes{}};
                    }
                    if (with_outcomes && v5_.has_cubeless6) {
                        const auto mv_p = dcfn_detail::flip_cubeless_probs(dcfn_detail::terminal_cubeless_probs(award));
                        out[static_cast<size_t>(i)].has_cubeless = true;
                        out[static_cast<size_t>(i)].probs = mv_p;
                        out[static_cast<size_t>(i)].cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, mover_ci);
                    }
                    continue;
                }
                out[static_cast<size_t>(i)].board = post_b;
                tls_nn_idx.push_back(i);
            }

            const int nb = static_cast<int>(tls_nn_idx.size());
            if (nb == 0) continue;

            const auto& cctx = get_compiled_ctx_v5(opp_ci, opp_ica, with_outcomes);
            const size_t base_slot = tls_pend.size();
            if (tls_h0.size() < (base_slot + static_cast<size_t>(nb)) * static_cast<size_t>(v5_.S)) {
                const size_t cap = std::max<size_t>(256u, base_slot + static_cast<size_t>(nb) + 128u);
                tls_h0.resize(cap * static_cast<size_t>(v5_.S));
                tls_ph16.resize(cap * dcfn_v5::PHASE_DIM);
            }

            if (nb <= 2) {
                for (int s = 0; s < nb; ++s) {
                    const int ci_idx = tls_nn_idx[static_cast<size_t>(s)];
                    const Board& post_b = tls_cands[static_cast<size_t>(ci_idx)];
                    const Board opp_b = flip(post_b);
                    alignas(64) float child_g101[dcfn_v5::GLOB_DIM];
                    ridge_detail::OutcomeLimits lim{};
                    dcfn_v5::encode_glob101_impl(opp_b, post_b, nullptr, nullptr, 0, child_g101, &lim);
                    alignas(64) float z_child[dcfn_v5::MAX_STEM_2S];
                    v5_.compute_board_stem_preact(post_b, child_g101, z_child);
                    dcfn_v5::UnifiedDcfnV5::vec_add_inplace(z_child, cctx.stem_ctx_b, v5_.S2);
                    const size_t gslot = base_slot + static_cast<size_t>(s);
                    dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(z_child, v5_.S, tls_h0.data() + gslot * static_cast<size_t>(v5_.S));
                    std::memcpy(tls_ph16.data() + gslot * dcfn_v5::PHASE_DIM, child_g101, dcfn_v5::PHASE_DIM * sizeof(float));
                    tls_ctx_ptrs.push_back(&cctx);
                    tls_pend.push_back({t, ci_idx, lim, mover_ci, opp_ci});
                }
            } else {
                const Board par_opp_b = flip(mover_board);
                const bool pre_race = is_race(mover_board);
                int base_front = 0;
                alignas(64) float par_g101[dcfn_v5::GLOB_DIM];
                dcfn_v5::encode_glob101_impl(par_opp_b, mover_board, nullptr, nullptr, 0, par_g101, nullptr, &base_front);
                const float* base_aux80 = pre_race ? nullptr : (par_g101 + 7);

                int par_bo4[4]{};
                alignas(64) float p0_slot[dcfn_v5::MAX_STEM_2S];
                v5_.compute_board_stem_preact(mover_board, par_g101, p0_slot, par_bo4);
                dcfn_v5::UnifiedDcfnV5::vec_add_inplace(p0_slot, cctx.stem_ctx_b, v5_.S2);

                if (tls_z_turn.size() < static_cast<size_t>(nb) * static_cast<size_t>(v5_.S2)) {
                    tls_z_turn.resize(static_cast<size_t>(std::max(64, nb)) * static_cast<size_t>(v5_.S2));
                    tls_dv_turn.resize(static_cast<size_t>(std::max(64, nb)) * dcfn_v5::GLOB_DIM);
                }
                for (int s = 0; s < nb; ++s) {
                    const int ci_idx = tls_nn_idx[static_cast<size_t>(s)];
                    const Board& post_b = tls_cands[static_cast<size_t>(ci_idx)];
                    const Board opp_b = flip(post_b);
                    alignas(64) float child_g101[dcfn_v5::GLOB_DIM];
                    ridge_detail::OutcomeLimits lim{};
                    dcfn_v5::encode_glob101_impl(opp_b, post_b,
                                                 base_aux80 ? &mover_board : nullptr,
                                                 base_aux80, base_front, child_g101, &lim);
                    float* z_child = tls_z_turn.data() + static_cast<size_t>(s) * static_cast<size_t>(v5_.S2);
                    std::memcpy(z_child, p0_slot, static_cast<size_t>(v5_.S2) * sizeof(float));
                    v5_.apply_board_emb_delta_only(mover_board, par_bo4, post_b, z_child);
                    float* dv_row = tls_dv_turn.data() + static_cast<size_t>(s) * dcfn_v5::GLOB_DIM;
                    for (int k = 0; k < dcfn_v5::GLOB_DIM; ++k) dv_row[k] = child_g101[k] - par_g101[k];
                    const size_t gslot = base_slot + static_cast<size_t>(s);
                    std::memcpy(tls_ph16.data() + gslot * dcfn_v5::PHASE_DIM, child_g101, dcfn_v5::PHASE_DIM * sizeof(float));
                    tls_ctx_ptrs.push_back(&cctx);
                    tls_pend.push_back({t, ci_idx, lim, mover_ci, opp_ci});
                }
                v5_.accum_glob_deltas_tiled(tls_dv_turn.data(), nb, tls_z_turn.data(),
                                            tls_h0.data() + base_slot * static_cast<size_t>(v5_.S));
            }
        }

        const int tot_nn = static_cast<int>(tls_pend.size());
        if (tot_nn > 0) {
            if (static_cast<int>(tls_raw.size()) < tot_nn) tls_raw.resize(static_cast<size_t>(tot_nn + 64));
            if (with_outcomes && tls_feat.size() < static_cast<size_t>(tot_nn) * static_cast<size_t>(v5_.feat_dim)) {
                tls_feat.resize(static_cast<size_t>(tot_nn + 64) * static_cast<size_t>(v5_.feat_dim));
            }
            const bool same_ctx = [&]() {
                const auto* first = tls_ctx_ptrs[0];
                for (int j = 1; j < tot_nn; ++j) if (tls_ctx_ptrs[static_cast<size_t>(j)] != first) return false;
                return true;
            }();
            v5_.forward_from_h0(tls_h0.data(), tls_ph16.data(),
                                same_ctx ? tls_ctx_ptrs[0] : nullptr,
                                same_ctx ? nullptr : tls_ctx_ptrs.data(),
                                tot_nn, tls_raw.data(),
                                with_outcomes ? tls_feat.data() : nullptr);

            const bool want_cl = with_outcomes && v5_.has_cubeless6;
            for (int j = 0; j < tot_nn; ++j) {
                const auto& pd = tls_pend[static_cast<size_t>(j)];
                auto& mv = outs[pd.turn_idx][static_cast<size_t>(pd.cand_idx)];
                const auto bnds = dcfn_detail::structural_bounds(pd.lim, pd.opp_ci);
                const float opp_opt = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(tls_raw[static_cast<size_t>(j)]);
                mv.equity = -opp_opt;
                mv.equity_diff = 0.0f;
                if (with_outcomes) {
                    std::array<float, 5> opp_cl{};
                    const auto opp_o = v5_.readout_outcomes78<
                        decltype(dcfn_detail::outcome_structural_mask78)&,
                        decltype(dcfn_detail::owner_to_code)&,
                        CubefulOutcomes>(
                        tls_feat.data() + static_cast<size_t>(j) * static_cast<size_t>(v5_.feat_dim),
                        *tls_ctx_ptrs[static_cast<size_t>(j)], pd.lim, pd.opp_ci,
                        dcfn_detail::outcome_structural_mask78,
                        dcfn_detail::owner_to_code,
                        want_cl ? &opp_cl : nullptr,
                        nullptr);
                    mv.outcomes = dcfn_detail::flip_outcomes(opp_o);
                    if (want_cl) {
                        const auto mv_p = dcfn_detail::flip_cubeless_probs(opp_cl);
                        mv.has_cubeless = true;
                        mv.probs = mv_p;
                        mv.cubeless_equity = dcfn_detail::cubeless_equity_from_probs(mv_p, pd.mover_ci);
                    }
                }
            }
        }

        for (size_t t = 0; t < n_turns; ++t) {
            auto& out = outs[t];
            if (out.empty()) continue;
            std::sort(out.begin(), out.end(), [](const DirectMoveEval& a, const DirectMoveEval& b) {
                if (a.equity != b.equity) return a.equity > b.equity;
                return a.board < b.board;
            });
            const float best_eq = out[0].equity;
            for (auto& m : out) m.equity_diff = m.equity - best_eq;
        }
    }

    float eval_v5_21rolls(const Board& roller_b,
                          const CubeInfo& roller_ci,
                          const BearoffDB* train_bdb,
                          float* out_roll_eq21 = nullptr,
                          Board* out_roll_post21 = nullptr,
                          uint8_t* out_roll_has21 = nullptr) const
    {
        const GameResult over0 = check_game_over(roller_b);
        if (over0 != GameResult::NOT_OVER) {
            const float v = dcfn_detail::award_equity_norm(static_cast<int>(over0), roller_ci);
            if (out_roll_eq21) for (int r = 0; r < 21; ++r) out_roll_eq21[r] = v;
            if (out_roll_has21) std::memset(out_roll_has21, 0, 21);
            return v;
        }
        if (train_bdb && train_bdb->is_loaded() && cube_is_dead(roller_ci) && train_bdb->is_bearoff(roller_b) && !out_roll_post21) {
            const auto p = train_bdb->lookup_probs(roller_b, /*post_move=*/false);
            float v = 0.0f;
            if (roller_ci.is_money()) {
                v = 2.0f * p[0] - 1.0f + p[1] + p[2] - p[3] - p[4];
            } else {
                const float mwc = cubeless_mwc(p, roller_ci.match.away1, roller_ci.match.away2,
                                               roller_ci.cube_value, roller_ci.match.is_crawford);
                v = mwc2eq(mwc, roller_ci.match.away1, roller_ci.match.away2,
                           roller_ci.cube_value, roller_ci.match.is_crawford);
            }
            if (out_roll_eq21) for (int r = 0; r < 21; ++r) out_roll_eq21[r] = v;
            return v;
        }

        const CubeInfo opp_ci = flip_cube_perspective(roller_ci);
        const bool opp_ica = can_double(opp_ci);
        const bool opp_dead_bdb = (train_bdb && train_bdb->is_loaded() && cube_is_dead(opp_ci));

        const Board par_opp_b = flip(roller_b);
        const bool pre_race = is_race(roller_b);
        int base_front = 0;
        alignas(64) float par_g101[dcfn_v5::GLOB_DIM];
        dcfn_v5::encode_glob101_impl(par_opp_b, roller_b, nullptr, nullptr, 0, par_g101, nullptr, &base_front);
        const float* base_aux80 = pre_race ? nullptr : (par_g101 + 7);

        int par_bo4[4]{};
        alignas(64) float p0_slot[dcfn_v5::MAX_STEM_2S];
        v5_.compute_board_stem_preact(roller_b, par_g101, p0_slot, par_bo4);

        const auto& cctx = get_compiled_ctx_v5(opp_ci, opp_ica, false);
        dcfn_v5::UnifiedDcfnV5::vec_add_inplace(p0_slot, cctx.stem_ctx_b, v5_.S2);

        struct UniqPend {
            Board post_b;
            ridge_detail::OutcomeLimits limits;
        };
        struct RollUidRef {
            int8_t roll_idx;
            int16_t uid;
        };

        static thread_local std::vector<float> tls_h0;
        static thread_local std::vector<float> tls_ph16;
        static thread_local std::vector<UniqPend> tls_uniq;
        static thread_local std::vector<RollUidRef> tls_refs;
        static thread_local std::vector<Board> tls_cands;
        tls_uniq.clear();
        tls_refs.clear();
        if (tls_h0.size() < 512u * static_cast<size_t>(v5_.S)) {
            tls_h0.resize(512u * static_cast<size_t>(v5_.S));
            tls_ph16.resize(512u * dcfn_v5::PHASE_DIM);
        }

        static constexpr size_t DEDUP_SZ = 1024;
        uint64_t ht_key[DEDUP_SZ]{};
        int16_t ht_uid[DEDUP_SZ];

        float best_eq[21];
        Board best_post[21]{};
        uint8_t has_mv[21]{};
        for (int r = 0; r < 21; ++r) best_eq[r] = -1e30f;

        bool need_pass_eval = false;
        int pass_slot = -1;
        ridge_detail::OutcomeLimits pass_limits{};

        for (int r = 0; r < 21; ++r) {
            const auto& rl = dcfn_detail::ROLLS_21[r];
            tls_cands.clear();
            possible_boards_unsorted(roller_b, rl.d1, rl.d2, tls_cands);
            if (tls_cands.empty()) {
                has_mv[r] = 0;
                need_pass_eval = true;
                continue;
            }
            has_mv[r] = 1;
            for (const Board& pb : tls_cands) {
                const uint64_t hk = dcfn_detail::hash_board26_fast(pb);
                size_t idx = static_cast<size_t>(hk) & (DEDUP_SZ - 1u);
                int16_t hit_uid = -1;
                while (ht_key[idx] != 0ULL) {
                    if (ht_key[idx] == hk && tls_uniq[static_cast<size_t>(ht_uid[idx])].post_b == pb) {
                        hit_uid = ht_uid[idx];
                        break;
                    }
                    idx = (idx + 1u) & (DEDUP_SZ - 1u);
                }
                if (hit_uid >= 0) {
                    tls_refs.push_back({static_cast<int8_t>(r), hit_uid});
                    continue;
                }

                const Board ob = flip(pb);
                const GameResult gov = check_game_over(ob);
                int aw = static_cast<int>(gov);
                if (!aw) aw = ridge_detail::certain_next_award(ob, player_borne_off(ob));
                if (aw != 0) {
                    float eq_c = 0.0f;
                    if (gov != GameResult::NOT_OVER || !opp_ica) {
                        eq_c = -dcfn_detail::award_equity_norm(aw, opp_ci);
                    } else {
                        CubeInfo tk = opp_ci;
                        tk.cube_value = 2 * opp_ci.cube_value;
                        tk.owner = CubeOwner::OPPONENT;
                        eq_c = -dcfn_detail::combine_nd_take_direct(
                            dcfn_detail::award_equity_norm(aw, opp_ci),
                            dcfn_detail::award_equity_norm(aw, tk),
                            opp_ci).optimal_equity;
                    }
                    if (eq_c > best_eq[r] || (eq_c == best_eq[r] && pb < best_post[r])) {
                        best_eq[r] = eq_c;
                        best_post[r] = pb;
                    }
                    continue;
                }
                if (opp_dead_bdb && train_bdb->is_bearoff(ob)) {
                    const auto p = train_bdb->lookup_probs(ob, /*post_move=*/false);
                    float opp_v = 0.0f;
                    if (opp_ci.is_money()) {
                        opp_v = 2.0f * p[0] - 1.0f + p[1] + p[2] - p[3] - p[4];
                    } else {
                        const float mwc = cubeless_mwc(p, opp_ci.match.away1, opp_ci.match.away2,
                                                       opp_ci.cube_value, opp_ci.match.is_crawford);
                        opp_v = mwc2eq(mwc, opp_ci.match.away1, opp_ci.match.away2,
                                       opp_ci.cube_value, opp_ci.match.is_crawford);
                    }
                    const float eq_c = -opp_v;
                    if (eq_c > best_eq[r] || (eq_c == best_eq[r] && pb < best_post[r])) {
                        best_eq[r] = eq_c;
                        best_post[r] = pb;
                    }
                    continue;
                }

                const size_t slot = tls_uniq.size();
                if ((slot + 2u) * static_cast<size_t>(v5_.S) > tls_h0.size()) {
                    tls_h0.resize((slot + 256u) * static_cast<size_t>(v5_.S));
                    tls_ph16.resize((slot + 256u) * dcfn_v5::PHASE_DIM);
                }
                alignas(64) float child_g101[dcfn_v5::GLOB_DIM];
                ridge_detail::OutcomeLimits lim{};
                dcfn_v5::encode_glob101_impl(ob, pb,
                                             base_aux80 ? &roller_b : nullptr,
                                             base_aux80, base_front, child_g101, &lim);
                alignas(64) float z_child[dcfn_v5::MAX_STEM_2S];
                std::memcpy(z_child, p0_slot, static_cast<size_t>(v5_.S2) * sizeof(float));
                v5_.compute_board_stem_delta(roller_b, par_bo4, par_g101, pb, child_g101, z_child);
                dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(z_child, v5_.S, tls_h0.data() + slot * static_cast<size_t>(v5_.S));
                std::memcpy(tls_ph16.data() + slot * dcfn_v5::PHASE_DIM, child_g101, dcfn_v5::PHASE_DIM * sizeof(float));

                const int16_t uid = static_cast<int16_t>(slot);
                if (slot < 768u) {
                    ht_key[idx] = hk;
                    ht_uid[idx] = uid;
                }
                tls_uniq.push_back({pb, lim});
                tls_refs.push_back({static_cast<int8_t>(r), uid});
            }
        }

        if (need_pass_eval) {
            pass_slot = static_cast<int>(tls_uniq.size());
            if (static_cast<size_t>(pass_slot + 1) * static_cast<size_t>(v5_.S) > tls_h0.size()) {
                tls_h0.resize(static_cast<size_t>(pass_slot + 16) * static_cast<size_t>(v5_.S));
                tls_ph16.resize(static_cast<size_t>(pass_slot + 16) * dcfn_v5::PHASE_DIM);
            }
            dcfn_v5::UnifiedDcfnV5::apply_reglu_pair(p0_slot, v5_.S, tls_h0.data() + static_cast<size_t>(pass_slot) * static_cast<size_t>(v5_.S));
            std::memcpy(tls_ph16.data() + static_cast<size_t>(pass_slot) * dcfn_v5::PHASE_DIM, par_g101, dcfn_v5::PHASE_DIM * sizeof(float));
            pass_limits = ridge_detail::outcome_limits(par_opp_b, is_race(par_opp_b));
        }

        const int n_uniq = static_cast<int>(tls_uniq.size());
        const int total_nn = n_uniq + (need_pass_eval ? 1 : 0);
        if (total_nn > 0) {
            static thread_local std::vector<float> tls_raw;
            static thread_local std::vector<float> tls_eq;
            if (static_cast<int>(tls_raw.size()) < total_nn) tls_raw.resize(total_nn);
            if (static_cast<int>(tls_eq.size()) < n_uniq) tls_eq.resize(std::max(64, n_uniq));
            v5_.forward_from_h0(tls_h0.data(), tls_ph16.data(), &cctx, nullptr, total_nn, tls_raw.data(), nullptr);

            for (int j = 0; j < n_uniq; ++j) {
                const auto bnds = dcfn_detail::structural_bounds(tls_uniq[static_cast<size_t>(j)].limits, opp_ci);
                const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(tls_raw[static_cast<size_t>(j)]);
                tls_eq[static_cast<size_t>(j)] = -opp_v;
            }
            for (const auto& rf : tls_refs) {
                const int r = rf.roll_idx;
                const auto uid = static_cast<size_t>(rf.uid);
                const float eq_c = tls_eq[uid];
                const Board& pb = tls_uniq[uid].post_b;
                if (eq_c > best_eq[r] || (eq_c == best_eq[r] && pb < best_post[r])) {
                    best_eq[r] = eq_c;
                    best_post[r] = pb;
                }
            }
            if (need_pass_eval) {
                const auto bnds = dcfn_detail::structural_bounds(pass_limits, opp_ci);
                const float opp_v = (bnds.high - bnds.low <= 1e-6f) ? bnds.low : bnds.apply(tls_raw[pass_slot]);
                const float pass_eq = -opp_v;
                for (int r = 0; r < 21; ++r) {
                    if (!has_mv[r]) best_eq[r] = pass_eq;
                }
            }
        }

        double mean_eq_v5 = 0.0;
        for (int r = 0; r < 21; ++r) {
            mean_eq_v5 += (static_cast<double>(dcfn_detail::ROLLS_21[r].weight) / 36.0) * static_cast<double>(best_eq[r]);
            if (out_roll_eq21) out_roll_eq21[r] = best_eq[r];
            if (out_roll_post21) out_roll_post21[r] = best_post[r];
            if (out_roll_has21) out_roll_has21[r] = has_mv[r];
        }
        return static_cast<float>(mean_eq_v5);
    }

    // Parallel multi-context 21-roll Bellman self-play + seeded-curriculum collector
    // with Counterfactual Take-Boundary evaluation (curing Pass-Censoring Blindness!).
    void collect_v4_bellman_episodes(
        int n_episodes,
        uint64_t base_seed,
        bool oneply_targets,
        int n_threads,
        const std::vector<Board>& seed_boards,
        float seed_prob,
        const BearoffDB* train_bdb,
        std::vector<float>& out_x224,
        std::vector<float>& out_target,
        std::vector<float>& out_bounds2,
        int& out_kept_episodes) const
    {
        if (!is_v4_) throw std::runtime_error("collect_v4_bellman_episodes requires a DCFN v4 engine");
        const int nw = std::max(1, std::min(n_episodes, n_threads <= 0 ? 16 : n_threads));
        std::vector<std::vector<float>> wx(nw), wy(nw), wb(nw);
        std::vector<int> wkept(nw, 0);

        auto sample_context = [](std::mt19937_64& rng, bool from_seed) -> CubeInfo {
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            const float u = u01(rng);
            CubeInfo ci{};
            if (u < 0.60f) {
                // Unlimited games across rule variants (heavy weight on standard jacoby=T, beaver=F, plus all rule combos)
                ci.match = {0, 0, false};
                if (u < 0.44f) {
                    ci.jacoby = true;
                    ci.beaver = false;
                    ci.max_cube_value = (u < 0.24f) ? 64 : 0;
                } else if (u < 0.50f) {
                    ci.jacoby = true;
                    ci.beaver = true;
                    ci.max_cube_value = (u < 0.47f) ? 0 : 64;
                } else if (u < 0.56f) {
                    ci.jacoby = false;
                    ci.beaver = false;
                    ci.max_cube_value = 0;
                } else {
                    static constexpr int CAPS[5] = {2, 4, 8, 16, 32};
                    ci.jacoby = (rng() & 1u) != 0;
                    ci.beaver = (rng() & 1u) != 0;
                    ci.max_cube_value = CAPS[rng() % 5];
                }
                ci.cube_value = 1;
                ci.owner = CubeOwner::CENTERED;
                if (from_seed && u01(rng) < 0.45f) {
                    const int cv_pick = (rng() & 1u) ? 2 : 4;
                    if (ci.max_cube_value == 0 || cv_pick <= ci.max_cube_value) {
                        ci.cube_value = cv_pick;
                        ci.owner = (rng() & 1u) ? CubeOwner::PLAYER : CubeOwner::OPPONENT;
                    }
                }
            } else {
                // Match play across high-leverage & long scores (1a..25a)
                ci.jacoby = false;
                ci.beaver = false;
                ci.max_cube_value = 0;
                int a1 = 1, a2 = 1;
                bool craw = false;
                const float um = u01(rng);
                if (um < 0.10f) {
                    a1 = 1; a2 = 1; craw = true; // DMP
                } else if (um < 0.25f) {
                    const int other = 2 + static_cast<int>(rng() % 8);
                    craw = (rng() & 1u) != 0; // 50% Crawford, 50% post-Crawford!
                    if (rng() & 1u) { a1 = 1; a2 = other; }
                    else            { a1 = other; a2 = 1; }
                } else if (um < 0.72f) {
                    a1 = 2 + static_cast<int>(rng() % 7); // 2a..8a high-leverage cube zone
                    a2 = 2 + static_cast<int>(rng() % 7);
                } else {
                    a1 = 2 + static_cast<int>(rng() % 24); // up to 25-away
                    a2 = 2 + static_cast<int>(rng() % 24);
                }
                ci.match = {a1, a2, craw};
                ci.cube_value = 1;
                ci.owner = CubeOwner::CENTERED;
                if (from_seed && !craw && a1 > 2 && a2 > 2 && u01(rng) < 0.35f) {
                    ci.cube_value = 2;
                    ci.owner = (rng() & 1u) ? CubeOwner::PLAYER : CubeOwner::OPPONENT;
                }
            }
            return ci;
        };

        auto worker = [&](int tid, int ep0, int ep1) {
            auto& lx = wx[tid];
            auto& ly = wy[tid];
            auto& lb = wb[tid];
            lx.reserve(static_cast<size_t>(ep1 - ep0) * 52u * v4_.in_dim);
            ly.reserve(static_cast<size_t>(ep1 - ep0) * 52u);
            lb.reserve(static_cast<size_t>(ep1 - ep0) * 52u * 2u);

            auto push_sample = [&](const Board& b, const CubeInfo& c, bool ica, float tgt) {
                const size_t off = lx.size();
                lx.resize(off + v4_.in_dim);
                dcfn_v4::encode_full_v4(b, c, ica, v4_.in_dim, dcfn_detail::universal_payoff_psi20, lx.data() + off);
                ly.push_back(tgt);
                const auto lim = ridge_detail::outcome_limits(b, lx[off + 196] > 0.5f);
                const auto bnd = dcfn_detail::structural_bounds(lim, c);
                lb.push_back(bnd.low);
                lb.push_back(bnd.high);
            };

            Board start_b{};
            start_b.fill(0);
            start_b[1] = -2; start_b[6] = 5; start_b[8] = 3; start_b[12] = -5;
            start_b[13] = 5; start_b[17] = -3; start_b[19] = -5; start_b[24] = 2;

            for (int ep = ep0; ep < ep1; ++ep) {
                std::mt19937_64 rng(base_seed + static_cast<uint64_t>(ep) * 0x9E3779B97F4A7C15ULL + 1ULL);
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                const bool use_seed = (!seed_boards.empty() && u01(rng) < seed_prob);
                Board cur_b = use_seed ? seed_boards[rng() % seed_boards.size()] : start_b;
                if (use_seed && (rng() & 1u)) cur_b = flip(cur_b);
                if (check_game_over(cur_b) != GameResult::NOT_OVER) cur_b = start_b;

                CubeInfo cur_ci = sample_context(rng, use_seed);
                bool opening = !use_seed;
                const size_t x_mark = lx.size();
                const size_t y_mark = ly.size();
                const size_t b_mark = lb.size();
                bool kept = true;

                for (int ply = 0; ply < 240; ++ply) {
                    if (check_game_over(cur_b) != GameResult::NOT_OVER) break;

                    // Sample dice roll for this turn (no doubles on standard opening roll)
                    int d1 = 1, d2 = 2;
                    if (opening) {
                        do {
                            d1 = static_cast<int>(rng() % 6) + 1;
                            d2 = static_cast<int>(rng() % 6) + 1;
                        } while (d1 == d2);
                    } else {
                        d1 = static_cast<int>(rng() % 6) + 1;
                        d2 = static_cast<int>(rng() % 6) + 1;
                    }
                    const int hi = std::max(d1, d2), lo = std::min(d1, d2);
                    int r_idx = 0;
                    for (int r = 0; r < 21; ++r) {
                        if (dcfn_detail::ROLLS_21[r].d1 == hi && dcfn_detail::ROLLS_21[r].d2 == lo) { r_idx = r; break; }
                    }

                    bool precomputed_roll = false;
                    float cur_v1 = 0.0f;
                    Board roll_post[21]{};
                    uint8_t roll_has[21]{};

                    // --- Phase 1: Pre-Cube Decision (ica = true) ---
                    if (!opening && can_double(cur_ci)) {
                        const auto cd0 = eval_cube_1ply_v4(cur_b, cur_ci, false);
                        if (!oneply_targets) {
                            push_sample(cur_b, cur_ci, /*ica=*/true, cd0.optimal_equity);
                            if (cd0.should_double) {
                                if (!cd0.should_take) break; // passed
                                cur_ci.cube_value *= (cd0.is_beaver ? 4 : 2);
                                cur_ci.owner = CubeOwner::OPPONENT;
                            }
                        } else {
                            float rb_eq_nd[21]{};
                            const float v1_nd = eval_v4_21rolls(cur_b, cur_ci, train_bdb, rb_eq_nd, roll_post, roll_has);
                            const float offer0 = std::min(1.0f, cd0.equity_dt);
                            const bool live_window = cd0.should_double ||
                                                     (offer0 - cd0.equity_nd > -0.18f) ||
                                                     (std::abs(cd0.equity_dt - 1.0f) < 0.35f);
                            if (!live_window) {
                                push_sample(cur_b, cur_ci, /*ica=*/true, v1_nd);
                                cur_v1 = v1_nd;
                                precomputed_roll = true;
                            } else {
                                CubeInfo tk_ci = cur_ci;
                                tk_ci.cube_value = 2 * cur_ci.cube_value;
                                tk_ci.owner = CubeOwner::OPPONENT;
                                Board tk_post[21]{};
                                uint8_t tk_has[21]{};
                                float tk_eq21[21]{};
                                const float v1_tk = eval_v4_21rolls(cur_b, tk_ci, train_bdb, tk_eq21, tk_post, tk_has);

                                float bev1 = std::numeric_limits<float>::infinity();
                                Board bev_post[21]{};
                                uint8_t bev_has[21]{};
                                float v1_bev_raw = 0.0f;
                                const bool has_cap_bev = cur_ci.is_money() && cur_ci.max_cube_value > 0 && can_beaver(cur_ci);
                                if (has_cap_bev) {
                                    CubeInfo bv_ci = cur_ci;
                                    bv_ci.cube_value = 4 * cur_ci.cube_value;
                                    bv_ci.owner = CubeOwner::OPPONENT;
                                    v1_bev_raw = eval_v4_21rolls(cur_b, bv_ci, train_bdb, nullptr, bev_post, bev_has);
                                    bev1 = 4.0f * v1_bev_raw;
                                }

                                const auto cd1 = dcfn_detail::combine_nd_take_direct(v1_nd, v1_tk, cur_ci, bev1);
                                // Always emit counterfactual TK(ica=0), ND(ica=0), and OPT(ica=1) — even on a PASS!
                                push_sample(cur_b, cur_ci, /*ica=*/true, cd1.optimal_equity);
                                push_sample(cur_b, tk_ci,  /*ica=*/false, v1_tk);

                                if (cd1.should_double && !cd1.should_take) {
                                    push_sample(cur_b, cur_ci, /*ica=*/false, v1_nd);
                                    break; // episode terminates on pass after recording counterfactual take target!
                                }
                                if (cd1.should_double && cd1.should_take) {
                                    push_sample(cur_b, cur_ci, /*ica=*/false, v1_nd);
                                    if (cd1.is_beaver) {
                                        cur_ci.cube_value *= 4;
                                        cur_ci.owner = CubeOwner::OPPONENT;
                                        if (has_cap_bev) {
                                            cur_v1 = v1_bev_raw;
                                            std::memcpy(roll_post, bev_post, sizeof(roll_post));
                                            std::memcpy(roll_has, bev_has, sizeof(roll_has));
                                            precomputed_roll = true;
                                        }
                                    } else {
                                        cur_ci = tk_ci;
                                        cur_v1 = v1_tk;
                                        std::memcpy(roll_post, tk_post, sizeof(roll_post));
                                        std::memcpy(roll_has, tk_has, sizeof(roll_has));
                                        precomputed_roll = true;
                                    }
                                } else {
                                    cur_v1 = v1_nd;
                                    precomputed_roll = true;
                                }
                            }
                        }
                    }

                    // --- Phase 2: Post-Cube / Pre-Roll Checker Phase (ica = false) ---
                    if (oneply_targets) {
                        if (!precomputed_roll) {
                            float rb_eq[21]{};
                            cur_v1 = eval_v4_21rolls(cur_b, cur_ci, train_bdb, rb_eq, roll_post, roll_has);
                        }
                        push_sample(cur_b, cur_ci, /*ica=*/false, cur_v1);
                        const Board next_b = roll_has[r_idx] ? flip(roll_post[r_idx]) : flip(cur_b);
                        if (check_game_over(next_b) != GameResult::NOT_OVER) break;
                        cur_b = next_b;
                        cur_ci = flip_cube_perspective(cur_ci);
                    } else {
                        const auto mvs = eval_checker_1ply_v4(cur_b, hi, lo, cur_ci, false);
                        if (mvs.empty()) {
                            const Board opp_pass = flip(cur_b);
                            const CubeInfo opp_ci = flip_cube_perspective(cur_ci);
                            const float v_pass = -eval_v4_single_val(opp_pass, opp_ci, can_double(opp_ci), nullptr);
                            push_sample(cur_b, cur_ci, /*ica=*/false, v_pass);
                            cur_b = opp_pass;
                            cur_ci = opp_ci;
                        } else {
                            push_sample(cur_b, cur_ci, /*ica=*/false, mvs[0].equity);
                            const Board next_b = flip(mvs[0].board);
                            if (check_game_over(next_b) != GameResult::NOT_OVER) break;
                            cur_b = next_b;
                            cur_ci = flip_cube_perspective(cur_ci);
                        }
                    }
                    opening = false;
                    if (ply == 239) kept = false;
                }

                if (!kept) {
                    lx.resize(x_mark);
                    ly.resize(y_mark);
                    lb.resize(b_mark);
                } else {
                    ++wkept[tid];
                }
            }
        };

        if (nw <= 1) {
            worker(0, 0, n_episodes);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nw);
            for (int t = 0; t < nw; ++t) {
                const int e0 = (n_episodes * t) / nw;
                const int e1 = (n_episodes * (t + 1)) / nw;
                pool.emplace_back(worker, t, e0, e1);
            }
            for (auto& th : pool) th.join();
        }

        size_t tot_y = 0;
        int tot_kept = 0;
        for (int t = 0; t < nw; ++t) {
            tot_y += wy[t].size();
            tot_kept += wkept[t];
        }
        out_x224.clear();
        out_target.clear();
        out_bounds2.clear();
        out_x224.reserve(tot_y * static_cast<size_t>(v4_.in_dim));
        out_target.reserve(tot_y);
        out_bounds2.reserve(tot_y * 2u);
        for (int t = 0; t < nw; ++t) {
            out_x224.insert(out_x224.end(), wx[t].begin(), wx[t].end());
            out_target.insert(out_target.end(), wy[t].begin(), wy[t].end());
            out_bounds2.insert(out_bounds2.end(), wb[t].begin(), wb[t].end());
        }
        out_kept_episodes = tot_kept;
    }

    // Parallel exact 21-roll Bellman target generator on an offline zero-leakage board/context array.
    void eval_v4_21roll_corpus_targets(
        const std::vector<Board>& roller_boards,
        const std::vector<CubeInfo>& roller_cis,
        int n_threads,
        const BearoffDB* train_bdb,
        std::vector<float>& out_nd1,
        std::vector<float>& out_tk1,
        std::vector<float>& out_opt1,
        std::vector<uint8_t>& out_has_tk) const
    {
        if (!is_v4_ && !is_v5_) throw std::runtime_error("eval_v4_21roll_corpus_targets requires a DCFN v4/v5 engine");
        const size_t n = roller_boards.size();
        out_nd1.assign(n, 0.0f);
        out_tk1.assign(n, 0.0f);
        out_opt1.assign(n, 0.0f);
        out_has_tk.assign(n, 0);
        if (n == 0) return;

        auto run_21 = [&](const Board& b, const CubeInfo& ci) -> float {
            return is_v5_ ? eval_v5_21rolls(b, ci, train_bdb, nullptr, nullptr, nullptr)
                          : eval_v4_21rolls(b, ci, train_bdb, nullptr, nullptr, nullptr);
        };

        const int nw = std::max(1, std::min(static_cast<int>(n), n_threads <= 0 ? 16 : n_threads));
        auto worker = [&](size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) {
                const Board& b = roller_boards[i];
                const CubeInfo& ci = roller_cis[i];
                const float v1_nd = run_21(b, ci);
                out_nd1[i] = v1_nd;
                if (!can_double(ci)) {
                    out_opt1[i] = v1_nd;
                    continue;
                }
                CubeInfo tk_ci = ci;
                tk_ci.cube_value = 2 * ci.cube_value;
                tk_ci.owner = CubeOwner::OPPONENT;
                const float v1_tk = run_21(b, tk_ci);
                out_tk1[i] = v1_tk;
                out_has_tk[i] = 1;

                float bev1 = std::numeric_limits<float>::infinity();
                if (ci.is_money() && ci.max_cube_value > 0 && can_beaver(ci)) {
                    CubeInfo bv_ci = ci;
                    bv_ci.cube_value = 4 * ci.cube_value;
                    bv_ci.owner = CubeOwner::OPPONENT;
                    bev1 = 4.0f * run_21(b, bv_ci);
                }
                out_opt1[i] = dcfn_detail::combine_nd_take_direct(v1_nd, v1_tk, ci, bev1).optimal_equity;
            }
        };

        if (nw <= 1) {
            worker(0, n);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nw);
            for (int t = 0; t < nw; ++t) {
                const size_t i0 = (n * static_cast<size_t>(t)) / static_cast<size_t>(nw);
                const size_t i1 = (n * static_cast<size_t>(t + 1)) / static_cast<size_t>(nw);
                pool.emplace_back(worker, i0, i1);
            }
            for (auto& th : pool) th.join();
        }
    }

    // Fast parallel 0-ply on-policy self-play trajectory state collector:
    // returns visited pre-turn (roller_boards [K], ctx6 [K*6]) states for GPU batch 21-roll Bellman backup!
    void collect_v4_selfplay_states(
        int n_episodes,
        uint64_t base_seed,
        int n_threads,
        const std::vector<Board>& seed_boards,
        float seed_prob,
        std::vector<int8_t>& out_boards26,
        std::vector<int16_t>& out_ctx6,
        int& out_kept_episodes) const
    {
        if (!is_v4_ && !is_v5_) throw std::runtime_error("collect_v4_selfplay_states requires a DCFN v4/v5 engine");
        const int nw = std::max(1, std::min(n_episodes, n_threads <= 0 ? 16 : n_threads));
        std::vector<std::vector<int8_t>> wb(nw);
        std::vector<std::vector<int16_t>> wc(nw);
        std::vector<int> wkept(nw, 0);

        auto pack_ci6 = [](const CubeInfo& c, std::vector<int16_t>& dst) {
            const int16_t cv = static_cast<int16_t>(std::min(32767, std::max(1, c.cube_value)));
            const int16_t ow = (c.owner == CubeOwner::PLAYER) ? 1 : ((c.owner == CubeOwner::OPPONENT) ? 2 : 0);
            const int16_t a1 = static_cast<int16_t>(c.match.away1);
            const int16_t a2 = static_cast<int16_t>(c.match.away2);
            int16_t fl = 0;
            if (c.match.is_crawford) fl |= 1;
            if (c.is_money() && c.jacoby) fl |= 2;
            if (c.is_money() && c.beaver) fl |= 4;
            const int16_t cap = static_cast<int16_t>(std::min(32767, std::max(0, c.max_cube_value)));
            dst.push_back(cv);
            dst.push_back(ow);
            dst.push_back(a1);
            dst.push_back(a2);
            dst.push_back(fl);
            dst.push_back(cap);
        };

        auto sample_context = [](std::mt19937_64& rng, bool from_seed) -> CubeInfo {
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            const float u = u01(rng);
            CubeInfo ci{};
            if (u < 0.60f) {
                ci.match = {0, 0, false};
                if (u < 0.44f) {
                    ci.jacoby = true;
                    ci.beaver = false;
                    ci.max_cube_value = (u < 0.24f) ? 64 : 0;
                } else if (u < 0.50f) {
                    ci.jacoby = true;
                    ci.beaver = true;
                    ci.max_cube_value = (u < 0.47f) ? 0 : 64;
                } else if (u < 0.56f) {
                    ci.jacoby = false;
                    ci.beaver = false;
                    ci.max_cube_value = 0;
                } else {
                    static constexpr int CAPS[5] = {2, 4, 8, 16, 32};
                    ci.jacoby = (rng() & 1u) != 0;
                    ci.beaver = (rng() & 1u) != 0;
                    ci.max_cube_value = CAPS[rng() % 5];
                }
                ci.cube_value = 1;
                ci.owner = CubeOwner::CENTERED;
                if (from_seed && u01(rng) < 0.45f) {
                    const int cv_pick = (rng() & 1u) ? 2 : 4;
                    if (ci.max_cube_value == 0 || cv_pick <= ci.max_cube_value) {
                        ci.cube_value = cv_pick;
                        ci.owner = (rng() & 1u) ? CubeOwner::PLAYER : CubeOwner::OPPONENT;
                    }
                }
            } else {
                ci.jacoby = false;
                ci.beaver = false;
                ci.max_cube_value = 0;
                int a1 = 1, a2 = 1;
                bool craw = false;
                const float um = u01(rng);
                if (um < 0.10f) {
                    a1 = 1; a2 = 1; craw = true;
                } else if (um < 0.25f) {
                    const int other = 2 + static_cast<int>(rng() % 8);
                    craw = (rng() & 1u) != 0;
                    if (rng() & 1u) { a1 = 1; a2 = other; }
                    else            { a1 = other; a2 = 1; }
                } else if (um < 0.72f) {
                    a1 = 2 + static_cast<int>(rng() % 7);
                    a2 = 2 + static_cast<int>(rng() % 7);
                } else {
                    a1 = 2 + static_cast<int>(rng() % 24);
                    a2 = 2 + static_cast<int>(rng() % 24);
                }
                ci.match = {a1, a2, craw};
                ci.cube_value = 1;
                ci.owner = CubeOwner::CENTERED;
                if (from_seed && !craw && a1 > 2 && a2 > 2 && u01(rng) < 0.35f) {
                    ci.cube_value = 2;
                    ci.owner = (rng() & 1u) ? CubeOwner::PLAYER : CubeOwner::OPPONENT;
                }
            }
            return ci;
        };

        auto worker = [&](int tid, int ep0, int ep1) {
            auto& lb = wb[tid];
            auto& lc = wc[tid];
            lb.reserve(static_cast<size_t>(ep1 - ep0) * 44u * 26u);
            lc.reserve(static_cast<size_t>(ep1 - ep0) * 44u * 6u);

            Board start_b{};
            start_b.fill(0);
            start_b[1] = -2; start_b[6] = 5; start_b[8] = 3; start_b[12] = -5;
            start_b[13] = 5; start_b[17] = -3; start_b[19] = -5; start_b[24] = 2;

            for (int ep = ep0; ep < ep1; ++ep) {
                std::mt19937_64 rng(base_seed + static_cast<uint64_t>(ep) * 0x9E3779B97F4A7C15ULL + 7ULL);
                std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                const bool use_seed = (!seed_boards.empty() && u01(rng) < seed_prob);
                Board cur_b = use_seed ? seed_boards[rng() % seed_boards.size()] : start_b;
                if (use_seed && (rng() & 1u)) cur_b = flip(cur_b);
                if (check_game_over(cur_b) != GameResult::NOT_OVER) cur_b = start_b;

                CubeInfo cur_ci = sample_context(rng, use_seed);
                bool opening = !use_seed;
                const size_t b_mark = lb.size();
                const size_t c_mark = lc.size();
                bool kept = true;

                for (int ply = 0; ply < 220; ++ply) {
                    if (check_game_over(cur_b) != GameResult::NOT_OVER) break;
                    // Record pre-turn state (GPU 21-roll Bellman evaluates ND, Counterfactual TK, and OPT on it!)
                    for (int k = 0; k < 26; ++k) lb.push_back(static_cast<int8_t>(cur_b[k]));
                    pack_ci6(cur_ci, lc);

                    if (!opening && can_double(cur_ci)) {
                        const auto cd0 = is_v5_ ? eval_cube_1ply_v5(cur_b, cur_ci, false)
                                                : eval_cube_1ply_v4(cur_b, cur_ci, false);
                        if (cd0.should_double) {
                            if (!cd0.should_take) break; // passed (state was ALREADY recorded above so TK gets 21-roll Bellman!)
                            if (cd0.is_beaver) {
                                cur_ci.cube_value = std::min(16384, cur_ci.cube_value * 4);
                            } else {
                                cur_ci.cube_value = std::min(16384, cur_ci.cube_value * 2);
                            }
                            cur_ci.owner = CubeOwner::OPPONENT;
                        }
                    }

                    int d1 = 1, d2 = 2;
                    if (opening) {
                        do {
                            d1 = static_cast<int>(rng() % 6) + 1;
                            d2 = static_cast<int>(rng() % 6) + 1;
                        } while (d1 == d2);
                    } else {
                        d1 = static_cast<int>(rng() % 6) + 1;
                        d2 = static_cast<int>(rng() % 6) + 1;
                    }
                    const auto mvs = is_v5_ ? eval_checker_1ply_v5(cur_b, std::max(d1, d2), std::min(d1, d2), cur_ci, false)
                                            : eval_checker_1ply_v4(cur_b, std::max(d1, d2), std::min(d1, d2), cur_ci, false);
                    const Board next_b = mvs.empty() ? flip(cur_b) : flip(mvs[0].board);
                    if (check_game_over(next_b) != GameResult::NOT_OVER) break;
                    cur_b = next_b;
                    cur_ci = flip_cube_perspective(cur_ci);
                    opening = false;
                    if (ply == 219) kept = false;
                }
                if (!kept) {
                    lb.resize(b_mark);
                    lc.resize(c_mark);
                } else {
                    ++wkept[tid];
                }
            }
        };

        if (nw <= 1) {
            worker(0, 0, n_episodes);
        } else {
            std::vector<std::thread> pool;
            pool.reserve(nw);
            for (int t = 0; t < nw; ++t) {
                const int e0 = (n_episodes * t) / nw;
                const int e1 = (n_episodes * (t + 1)) / nw;
                pool.emplace_back(worker, t, e0, e1);
            }
            for (auto& th : pool) th.join();
        }

        size_t tot_n = 0;
        int tot_kept = 0;
        for (int t = 0; t < nw; ++t) {
            tot_n += wc[t].size() / 6u;
            tot_kept += wkept[t];
        }
        out_boards26.clear();
        out_ctx6.clear();
        out_boards26.reserve(tot_n * 26u);
        out_ctx6.reserve(tot_n * 6u);
        for (int t = 0; t < nw; ++t) {
            out_boards26.insert(out_boards26.end(), wb[t].begin(), wb[t].end());
            out_ctx6.insert(out_ctx6.end(), wc[t].begin(), wc[t].end());
        }
        out_kept_episodes = tot_kept;
    }
};

} // namespace bgbot
