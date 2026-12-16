// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#include "bgbot/cube.h"
#include "bgbot/cube_vig_ridge.h"
#include "bgbot/cube_vig_match_fast.h"
#include "bgbot/stage12_cube_vig_weights.h"
#include "bgbot/cube_vig_math.h"
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#include "bgbot/bearoff.h"
#include "bgbot/board.h"
#include "bgbot/moves.h"
#include "bgbot/neural_net.h"
#include "bgbot/hybrid_nnue.h"
#include "bgbot/multipy.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <array>
#include <vector>
#include <unordered_map>
#include <atomic>

namespace bgbot {

// Profiling counters for cubeful recursion (for diagnostics)
static std::atomic<int64_t> g_leaf_count{0};
static std::atomic<int64_t> g_internal_count{0};
static std::atomic<int64_t> g_cache_hit_count{0};
static std::atomic<int64_t> g_move_gen_count{0};
static std::atomic<int64_t> g_total_candidates{0};

void reset_cubeful_counters() {
    g_leaf_count = 0;
    g_internal_count = 0;
    g_cache_hit_count = 0;
    g_move_gen_count = 0;
    g_total_candidates = 0;
}

void print_cubeful_counters() {
    printf("  Leaf evaluations: %lld\n", (long long)g_leaf_count.load());
    printf("  Internal nodes:   %lld\n", (long long)g_internal_count.load());
    printf("  Cache hits:       %lld\n", (long long)g_cache_hit_count.load());
    printf("  Move gen calls:   %lld\n", (long long)g_move_gen_count.load());
    printf("  Total candidates: %lld (avg %.1f)\n",
           (long long)g_total_candidates.load(),
           g_move_gen_count.load() > 0
               ? (double)g_total_candidates.load() / g_move_gen_count.load()
               : 0.0);
}

CubefulCounters get_cubeful_counters() {
    return CubefulCounters{
        g_leaf_count.load(),
        g_internal_count.load(),
        g_cache_hit_count.load(),
        g_move_gen_count.load(),
        g_total_candidates.load(),
    };
}

void compute_WL(const std::array<float, NUM_OUTPUTS>& probs, float& W, float& L) {
    float p_win = probs[0];
    float p_gw = probs[1];
    float p_bw = probs[2];
    float p_gl = probs[3];
    float p_bl = probs[4];

    // W = average value of wins: 1 (single) + fraction that are gammon/bg
    if (p_win > 1e-7f) {
        W = 1.0f + (p_gw + p_bw) / p_win;
    } else {
        W = 1.0f;  // No wins — W doesn't matter, but avoid division by zero
    }

    // L = average value of losses
    float p_lose = 1.0f - p_win;
    if (p_lose > 1e-7f) {
        L = 1.0f + (p_gl + p_bl) / p_lose;
    } else {
        L = 1.0f;  // No losses
    }
}

float money_live(float W, float L, float p_win, CubeOwner owner,
                 bool jacoby) {
    // Take point and cash point (live cube)
    float TP = (L - 0.5f) / (W + L + 0.5f);
    float CP = (L + 1.0f) / (W + L + 0.5f);

    float p = p_win;

    switch (owner) {
        case CubeOwner::CENTERED: {
            // Interpolate through (0, -L), (TP, -1), (CP, +1), (1, +W)
            //
            // Under Jacoby, the extreme segments are clamped to ±1.0
            // (matching GNUbg's MoneyLive).  Rationale: above the cash
            // point, the player doubles and the opponent passes → +1.0;
            // below the take point, the opponent doubles and the player
            // passes → -1.0.  There is no "too good" / "too weak" premium
            // because gammons are worthless while the cube is centered.
            // The middle segment (doubling window) is unchanged because
            // once the cube is turned, gammons count — the real W/L apply.
            if (p < TP) {
                // Segment: (0, -L) → (TP, -1)
                return jacoby ? -1.0f
                              : -L + (-1.0f + L) * p / TP;
            } else if (p < CP) {
                // Segment: (TP, -1) → (CP, +1)
                return -1.0f + 2.0f * (p - TP) / (CP - TP);
            } else {
                // Segment: (CP, +1) → (1, +W)
                return jacoby ? 1.0f
                              : 1.0f + (W - 1.0f) * (p - CP) / (1.0f - CP);
            }
        }
        case CubeOwner::PLAYER: {
            // Player owns cube: interpolate through (0, -L), (CP, +1), (1, +W)
            if (p < CP) {
                return -L + (1.0f + L) * p / CP;
            } else {
                return 1.0f + (W - 1.0f) * (p - CP) / (1.0f - CP);
            }
        }
        case CubeOwner::OPPONENT: {
            // Opponent owns cube: interpolate through (0, -L), (TP, -1), (1, +W)
            if (p < TP) {
                return -L + (-1.0f + L) * p / TP;
            } else {
                return -1.0f + (W + 1.0f) * (p - TP) / (1.0f - TP);
            }
        }
    }
    return 0.0f;  // unreachable
}

float cl2cf_money(const std::array<float, NUM_OUTPUTS>& probs,
                  CubeOwner owner, float cube_x) {
    return cl2cf_money(probs, owner, cube_x, false);
}

float cl2cf_money(const std::array<float, NUM_OUTPUTS>& probs,
                  CubeOwner owner, float cube_x, bool jacoby_active) {
    float W, L;
    // Always compute real W/L from the full gammon/backgammon rates.
    // The live-cube equity uses real W/L because once the cube is turned,
    // gammons count (Jacoby deactivates).
    compute_WL(probs, W, L);

    // Dead-cube equity: under Jacoby with cube centered, the cube can
    // never be turned again means it stays centered forever, so gammons
    // never count → 2*P(win)-1.  Otherwise (Jacoby off, or cube already
    // turned) full cubeless equity with gammons/backgammons.
    float e_dead = jacoby_active ? (2.0f * probs[0] - 1.0f)
                                 : cubeless_equity(probs);

    // Live-cube equity: uses real W/L but with Jacoby clamping on the
    // extreme segments (p < TP → -1, p > CP → +1).  Matching GNUbg's
    // MoneyLive: the middle segment (doubling window) is unchanged because
    // doubling activates gammons; the extreme segments are clamped because
    // there is no "too good/too weak" premium under Jacoby (you'd just
    // double to cash or get doubled out).
    float e_live = money_live(W, L, probs[0], owner, jacoby_active);

    return e_dead * (1.0f - cube_x) + e_live * cube_x;
}

// ---------------------------------------------------------------------------
// Match play cubeful evaluation (Janowski in MWC space)
// ---------------------------------------------------------------------------

// Check if the cube is "dead" — no useful cube actions possible.
// This happens when the cube value is enough for both players to win the match
// on any win, or during Crawford game.
static bool is_dead_cube(const CubeInfo& cube) {
    if (cube_is_dead(cube)) return true;          // structural cap
    if (cube.is_money()) return false;
    if (cube.match.is_crawford) return true;
    // A cube can only be turned again by a player who BOTH may double it
    // (ownership) AND gains by doing so -- a player whose win at the current
    // cube value already takes the match gains nothing. Ownership matters:
    // with an owned cube only the owner can turn it, so the owner's away score
    // alone decides. Requiring BOTH away scores to be covered is correct only
    // for a CENTERED cube, and left e.g. 3-away/2-away with the cube on 2 owned
    // by the trailer looking live.
    const bool player_can_turn =
        (cube.owner == CubeOwner::CENTERED || cube.owner == CubeOwner::PLAYER)
        && cube.match.away1 > cube.cube_value;
    const bool opponent_can_turn =
        (cube.owner == CubeOwner::CENTERED || cube.owner == CubeOwner::OPPONENT)
        && cube.match.away2 > cube.cube_value;
    return !player_can_turn && !opponent_can_turn;
}

// Compute MWC-space take point and cash point for match play.
// These are the P(win) thresholds analogous to money game TP/CP.
//
// For the player's perspective:
// TP = opponent's take point (P(win) below which opponent should pass)
//    = (MWC_lose_cube - MWC_dp) / (MWC_lose_cube - MWC_win_cube)
// CP = player's cash point (P(win) above which player should play on for gammon)
//    = (MWC_dp - MWC_win_cube_lose) / (MWC_win_cube_win - MWC_win_cube_lose)
//
// But we use the Janowski formulation which works in MWC space directly.
// The take point and cash point in MWC space map to specific P(win) values.

// Compute cubeful MWC for match play — centered cube.
// Piecewise-linear interpolation with 3 regions:
//   p < opponent's TG: opponent too good to double
//   opponent's TG < p < player's TG: in doubling window
//   p > player's TG: player too good to double
// Automatic redouble detection (GNUbg's GetCubePrimeValue).
// When the doubler (away_i) is close enough that losing at cv or 2*cv costs
// the same, they always take a recube — making the effective cube 2*cv.
// Uses 1-indexed away values (GNUbg uses 0-indexed).
static int get_cube_prime_value(int away_i, int away_j, int cv) {
    if ((away_i - 1) < 2 * cv && (away_j - 1) >= 2 * cv)
        return 2 * cv;
    return cv;
}

// Compute live-cube cash points for both players simultaneously using
// GNUbg's recursive GetPoints algorithm.
//
// The algorithm works from the "dead" cube level (highest level where at
// least one player can't survive a recube) DOWN to the current cube level,
// computing cash points recursively.
//
// At dead cube levels: CP = (DTL - DP) / (DTL - DTW)
//   with the doubler's own prime for BOTH DTW and DTL.
// At live cube levels: CP = 1 - opp_CP_above * (DP - DTW) / (rRDP - DTW)
//   where rRDP = MWC after losing at the doubled value (recube-drop payoff).
//
// Parameters use 1-indexed away values. Gammon ratios are from the player's
// perspective: rG0/rBG0 for player's wins, rG1/rBG1 for player's losses.
static void match_points_with_limit(
    int away1, int away2, int cv, bool craw,
    float rG0, float rBG0,        // gammon/bg ratios for player's wins
    float rG1, float rBG1,        // gammon/bg ratios for player's losses
    float& player_cp,             // out: player's cash point
    float& opp_cp, int cap)       // cap=0 uses the score's natural cube limit
{
    // 0-indexed away values (GNUbg convention)
    int idx0 = away1 - 1;
    int idx1 = away2 - 1;

    // Gammon/bg ratios per side (0=player, 1=opponent)
    float arG[2] = {rG0, rG1};
    float arBG[2] = {rBG0, rBG1};

    // Find the dead cube level: highest cube where both can survive a recube
    int nDead = cv;
    int nMax = 0;
    while (idx0 >= 2 * nDead && idx1 >= 2 * nDead && (!cap || nDead < cap/2)) {
        nMax++;
        nDead *= 2;
    }

    // Cash points at each level (k=0: player, k=1: opponent)
    constexpr int MAX_LEVELS = 16;
    float arCPLive[2][MAX_LEVELS] = {};

    for (int nCubeValue = nDead, n = nMax; nCubeValue >= cv;
         nCubeValue >>= 1, n--) {
        // Auto-redouble primes at this cube level (0-indexed comparisons)
        int prime[2];
        const bool auto_redouble = !cap || nCubeValue <= cap/4;
        prime[0] = (auto_redouble && idx0 < 2*nCubeValue && idx1 >= 2*nCubeValue)
                   ? 2*nCubeValue : nCubeValue;
        prime[1] = (auto_redouble && idx1 < 2*nCubeValue && idx0 >= 2*nCubeValue)
                   ? 2*nCubeValue : nCubeValue;

        for (int k = 0; k < 2; k++) {
            // k=0: player doubles, k=1: opponent doubles
            int away_d = (k == 0) ? away1 : away2;
            int away_t = (k == 0) ? away2 : away1;
            int id = (k == 0) ? idx0 : idx1;
            int it = (k == 0) ? idx1 : idx0;

            float gW = arG[k], bgW = arBG[k];       // doubler's wins
            float gL = arG[1-k], bgL = arBG[1-k];   // doubler's losses

            if (id < 2*nCubeValue || it < 2*nCubeValue || (cap && nCubeValue >= cap/2)) {
                // Dead cube: at least one player can't survive a recube.
                // Use doubler's own prime for BOTH DTW and DTL.
                // The effective cube after DT (with possible auto-redouble) is
                // 2*prime[k], so outcomes are at 2*p, 4*p, 6*p (not p, 2p, 3p).
                int p = prime[k];
                int dp = 2 * p;  // effective cube level after DT + auto-redouble

                float rDP = get_met_after(away_d, away_t, nCubeValue, true, craw);

                float rDTW = (1.0f - gW - bgW)
                                * get_met_after(away_d, away_t, dp, true, craw)
                           + gW * get_met_after(away_d, away_t, 2*dp, true, craw)
                           + bgW * get_met_after(away_d, away_t, 3*dp, true, craw);

                float rDTL = (1.0f - gL - bgL)
                                * get_met_after(away_d, away_t, dp, false, craw)
                           + gL * get_met_after(away_d, away_t, 2*dp, false, craw)
                           + bgL * get_met_after(away_d, away_t, 3*dp, false, craw);

                float denom = rDTL - rDTW;
                if (std::abs(denom) < 1e-10f)
                    arCPLive[k][n] = 0.5f;
                else
                    arCPLive[k][n] = std::clamp(
                        (rDTL - rDP) / denom, 0.0f, 1.0f);
            } else {
                // Live cube: both players can survive a recube.
                // Use standard doubled value, recursive formula.
                int dcv = 2 * nCubeValue;

                float rDP = get_met_after(away_d, away_t,
                                          nCubeValue, true, craw);
                float rRDP = get_met_after(away_d, away_t,
                                           dcv, false, craw);

                float rDTW = (1.0f - gW - bgW)
                                * get_met_after(away_d, away_t, dcv, true, craw)
                           + gW * get_met_after(away_d, away_t, 2*dcv, true, craw)
                           + bgW * get_met_after(away_d, away_t, 3*dcv, true, craw);

                float denom = rRDP - rDTW;
                if (std::abs(denom) < 1e-10f)
                    arCPLive[k][n] = 0.5f;
                else
                    arCPLive[k][n] = std::clamp(
                        1.0f - arCPLive[1-k][n+1] * (rDP - rDTW) / denom,
                        0.0f, 1.0f);
            }
        }
    }

    player_cp = arCPLive[0][0];
    opp_cp = arCPLive[1][0];
}

void get_match_points(int away1, int away2, int cv, bool craw,
                      float rG0, float rBG0, float rG1, float rBG1,
                      float& player_cp, float& opp_cp) {
    match_points_with_limit(away1, away2, cv, craw, rG0, rBG0, rG1, rBG1,
                            player_cp, opp_cp, 0);
}

static float cl2cf_match_centered(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    float cube_x, int cap)
{
    int away1 = cube.match.away1;
    int away2 = cube.match.away2;
    int cv = cube.cube_value;
    bool craw = cube.match.is_crawford;

    float p_win = probs[0];

    // Gammon/backgammon ratios
    float rG0, rBG0, rG1, rBG1;
    if (p_win > 1e-7f) {
        rG0 = (probs[1] - probs[2]) / p_win;
        rBG0 = probs[2] / p_win;
    } else {
        rG0 = 0.0f;
        rBG0 = 0.0f;
    }
    if (p_win < 1.0f - 1e-7f) {
        rG1 = (probs[3] - probs[4]) / (1.0f - p_win);
        rBG1 = probs[4] / (1.0f - p_win);
    } else {
        rG1 = 0.0f;
        rBG1 = 0.0f;
    }

    // Dead cube MWC (uses MET-weighted outcome values, not linear approximation)
    float mwc_dead = cubeless_mwc(probs, away1, away2, cv, craw);

    // MET lookups at current cube value (for no-double outcomes)
    float mwc_win_s  = get_met_after(away1, away2, cv, true, craw);
    float mwc_win_g  = get_met_after(away1, away2, 2*cv, true, craw);
    float mwc_win_b  = get_met_after(away1, away2, 3*cv, true, craw);
    float mwc_lose_s = get_met_after(away1, away2, cv, false, craw);
    float mwc_lose_g = get_met_after(away1, away2, 2*cv, false, craw);
    float mwc_lose_b = get_met_after(away1, away2, 3*cv, false, craw);

    // D/P MWC (player cashes cv points)
    float mwc_cash = mwc_win_s;
    // Opponent's D/P MWC (player loses cv points) — from player's perspective
    float mwc_opp_cash = mwc_lose_s;

    // Weighted MWCs for all win/loss types
    float mwc_win_all = (1.0f - rG0 - rBG0) * mwc_win_s
                      + rG0 * mwc_win_g + rBG0 * mwc_win_b;
    float mwc_lose_all = (1.0f - rG1 - rBG1) * mwc_lose_s
                       + rG1 * mwc_lose_g + rBG1 * mwc_lose_b;

    // Compute live-cube cash points using recursive algorithm (GNUbg GetPoints).
    float player_cp, opp_cp;
    match_points_with_limit(away1, away2, cv, craw, rG0, rBG0, rG1, rBG1,
                            player_cp, opp_cp, cap);

    // Convert to the thresholds used in the piecewise interpolation
    float opp_tg = 1.0f - opp_cp;   // Below this P(win), opponent is too good
    float player_tg = player_cp;      // Above this P(win), player is too good

    // Piecewise-linear live cube MWC (3 regions, following GNUbg Cl2CfMatchCentered)
    float mwc_live;

    if (p_win <= opp_tg) {
        // Region 1: Opponent too good to double
        // Linear from (0, mwc_lose_all) to (opp_tg, mwc_opp_cash)
        if (opp_tg > 1e-10f) {
            mwc_live = mwc_lose_all + (mwc_opp_cash - mwc_lose_all) * p_win / opp_tg;
        } else {
            mwc_live = mwc_lose_all;
        }
    } else if (p_win < player_tg) {
        // Region 2: In doubling window
        // Linear from (opp_tg, mwc_opp_cash) to (player_tg, mwc_cash)
        float range = player_tg - opp_tg;
        if (range > 1e-10f) {
            mwc_live = mwc_opp_cash + (mwc_cash - mwc_opp_cash) * (p_win - opp_tg) / range;
        } else {
            mwc_live = mwc_opp_cash;
        }
    } else {
        // Region 3: Player too good to double (play on for gammon)
        // Linear from (player_tg, mwc_cash) to (1, mwc_win_all)
        float range = 1.0f - player_tg;
        if (range > 1e-10f) {
            mwc_live = mwc_cash + (mwc_win_all - mwc_cash) * (p_win - player_tg) / range;
        } else {
            mwc_live = mwc_win_all;
        }
    }

    // Janowski interpolation in MWC space
    return mwc_dead * (1.0f - cube_x) + mwc_live * cube_x;
}

// Compute cubeful MWC for match play — player owns cube.
// Piecewise-linear interpolation with 2 regions:
//   p < player's TG: below cash point (only player can double)
//   p >= player's TG: above cash point (player plays on for gammon)
static float cl2cf_match_owned(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    float cube_x, int cap)
{
    int away1 = cube.match.away1;
    int away2 = cube.match.away2;
    int cv = cube.cube_value;
    bool craw = cube.match.is_crawford;

    float p_win = probs[0];

    // Gammon/backgammon ratios
    float rG0, rBG0, rG1, rBG1;
    if (p_win > 1e-7f) {
        rG0 = (probs[1] - probs[2]) / p_win;
        rBG0 = probs[2] / p_win;
    } else {
        rG0 = 0.0f;
        rBG0 = 0.0f;
    }
    if (p_win < 1.0f - 1e-7f) {
        rG1 = (probs[3] - probs[4]) / (1.0f - p_win);
        rBG1 = probs[4] / (1.0f - p_win);
    } else {
        rG1 = 0.0f;
        rBG1 = 0.0f;
    }

    // Dead cube MWC (uses MET-weighted outcome values, not linear approximation)
    float mwc_dead = cubeless_mwc(probs, away1, away2, cv, craw);

    // MET lookups at current cube value
    float mwc_win_s  = get_met_after(away1, away2, cv, true, craw);
    float mwc_win_g  = get_met_after(away1, away2, 2*cv, true, craw);
    float mwc_win_b  = get_met_after(away1, away2, 3*cv, true, craw);
    float mwc_lose_s = get_met_after(away1, away2, cv, false, craw);
    float mwc_lose_g = get_met_after(away1, away2, 2*cv, false, craw);
    float mwc_lose_b = get_met_after(away1, away2, 3*cv, false, craw);

    float mwc_cash = mwc_win_s;

    // Weighted MWCs
    float mwc_win_all = (1.0f - rG0 - rBG0) * mwc_win_s
                      + rG0 * mwc_win_g + rBG0 * mwc_win_b;
    float mwc_lose_all = (1.0f - rG1 - rBG1) * mwc_lose_s
                       + rG1 * mwc_lose_g + rBG1 * mwc_lose_b;

    // Player's cash point using recursive algorithm (GNUbg GetPoints)
    float player_cp_val, opp_cp_val;
    match_points_with_limit(away1, away2, cv, craw, rG0, rBG0, rG1, rBG1,
                            player_cp_val, opp_cp_val, cap);
    float player_tg = player_cp_val;

    float mwc_live;
    if (p_win <= player_tg) {
        // Region 1: Below cash point
        // Linear from (0, mwc_lose_all) to (player_tg, mwc_cash)
        if (player_tg > 1e-10f) {
            mwc_live = mwc_lose_all + (mwc_cash - mwc_lose_all) * p_win / player_tg;
        } else {
            mwc_live = mwc_lose_all;
        }
    } else {
        // Region 2: Player too good to double (play on for gammon)
        // Linear from (player_tg, mwc_cash) to (1, mwc_win_all)
        float range = 1.0f - player_tg;
        if (range > 1e-10f) {
            mwc_live = mwc_cash + (mwc_win_all - mwc_cash) * (p_win - player_tg) / range;
        } else {
            mwc_live = mwc_win_all;
        }
    }

    return mwc_dead * (1.0f - cube_x) + mwc_live * cube_x;
}

// Compute cubeful MWC for match play — opponent owns cube (unavailable to player).
// Piecewise-linear interpolation with 2 regions:
//   p < opponent's TG: opponent too good to double
//   p >= opponent's TG: above opponent's cash point
static float cl2cf_match_unavailable(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    float cube_x, int cap)
{
    int away1 = cube.match.away1;
    int away2 = cube.match.away2;
    int cv = cube.cube_value;
    bool craw = cube.match.is_crawford;

    float p_win = probs[0];

    // Gammon/backgammon ratios
    float rG0, rBG0, rG1, rBG1;
    if (p_win > 1e-7f) {
        rG0 = (probs[1] - probs[2]) / p_win;
        rBG0 = probs[2] / p_win;
    } else {
        rG0 = 0.0f;
        rBG0 = 0.0f;
    }
    if (p_win < 1.0f - 1e-7f) {
        rG1 = (probs[3] - probs[4]) / (1.0f - p_win);
        rBG1 = probs[4] / (1.0f - p_win);
    } else {
        rG1 = 0.0f;
        rBG1 = 0.0f;
    }

    // Dead cube MWC (uses MET-weighted outcome values, not linear approximation)
    float mwc_dead = cubeless_mwc(probs, away1, away2, cv, craw);

    // MET lookups at current cube value
    float mwc_win_s  = get_met_after(away1, away2, cv, true, craw);
    float mwc_win_g  = get_met_after(away1, away2, 2*cv, true, craw);
    float mwc_win_b  = get_met_after(away1, away2, 3*cv, true, craw);
    float mwc_lose_s = get_met_after(away1, away2, cv, false, craw);
    float mwc_lose_g = get_met_after(away1, away2, 2*cv, false, craw);
    float mwc_lose_b = get_met_after(away1, away2, 3*cv, false, craw);

    float mwc_opp_cash = mwc_lose_s;

    // Weighted MWCs
    float mwc_win_all = (1.0f - rG0 - rBG0) * mwc_win_s
                      + rG0 * mwc_win_g + rBG0 * mwc_win_b;
    float mwc_lose_all = (1.0f - rG1 - rBG1) * mwc_lose_s
                       + rG1 * mwc_lose_g + rBG1 * mwc_lose_b;

    // Opponent's cash point using recursive algorithm (GNUbg GetPoints)
    float player_cp_val, opp_cp_val;
    match_points_with_limit(away1, away2, cv, craw, rG0, rBG0, rG1, rBG1,
                            player_cp_val, opp_cp_val, cap);
    float opp_tg = 1.0f - opp_cp_val;

    float mwc_live;
    if (p_win <= opp_tg) {
        // Region 1: Opponent too good to double
        // Linear from (0, mwc_lose_all) to (opp_tg, mwc_opp_cash)
        if (opp_tg > 1e-10f) {
            mwc_live = mwc_lose_all + (mwc_opp_cash - mwc_lose_all) * p_win / opp_tg;
        } else {
            mwc_live = mwc_lose_all;
        }
    } else {
        // Region 2: Above opponent's cash point
        // Linear from (opp_tg, mwc_opp_cash) to (1, mwc_win_all)
        float range = 1.0f - opp_tg;
        if (range > 1e-10f) {
            mwc_live = mwc_opp_cash + (mwc_win_all - mwc_opp_cash) * (p_win - opp_tg) / range;
        } else {
            mwc_live = mwc_win_all;
        }
    }

    return mwc_dead * (1.0f - cube_x) + mwc_live * cube_x;
}

static float match_mwc_with_limit(const std::array<float, NUM_OUTPUTS>& probs,
                                  const CubeInfo& cube, float cube_x, int cap)
{
    // Dead cube: return cubeless MWC directly
    if (is_dead_cube(cube)) {
        return cubeless_value(probs, cube);
    }

    // Dispatch by cube ownership
    switch (cube.owner) {
        case CubeOwner::CENTERED:
            return cl2cf_match_centered(probs, cube, cube_x, cap);
        case CubeOwner::PLAYER:
            return cl2cf_match_owned(probs, cube, cube_x, cap);
        case CubeOwner::OPPONENT:
            return cl2cf_match_unavailable(probs, cube, cube_x, cap);
    }
    return 0.0f;  // unreachable
}

float cl2cf_match(const std::array<float, NUM_OUTPUTS>& probs,
                  const CubeInfo& cube, float cube_x) {
    return match_mwc_with_limit(probs, cube, cube_x, 0);
}

float cl2cf(const std::array<float, NUM_OUTPUTS>& probs,
            const CubeInfo& cube, float cube_x)
{
    // Dead cube: return cubeless equity directly (no Janowski interpolation)
    if (cube_is_dead(cube)) {
        if (cube.is_money()) {
            return cubeless_equity(probs);
        }
        // Match play: return cubeless MWC converted to equity
        float mwc = cubeless_value(probs, cube);
        return mwc2eq(mwc, cube.match.away1, cube.match.away2,
                      cube.cube_value, cube.match.is_crawford);
    }

    if (cube.is_money()) {
        return cl2cf_money(probs, cube.owner, cube_x, cube.jacoby_active());
    }
    // Match play: cl2cf_match returns MWC, convert to equity
    float mwc = cl2cf_match(probs, cube, cube_x);
    return mwc2eq(mwc, cube.match.away1, cube.match.away2,
                  cube.cube_value, cube.match.is_crawford);
}

float cube_efficiency(
    const std::array<float, NUM_OUTPUTS>& /*probs*/,
    bool is_race_pos,
    int player_pips,
    int opponent_pips,
    CubeVigModel mode,
    bool is_match)
{
    if (mode != CubeVigModel::Janowski || is_match)
        return ridge_detail::reference_cube_life(is_race_pos, player_pips, opponent_pips);
    // Calibrated on unlimited rollouts with both Jacoby/beaver settings.
    // See experiments/cube_vig/artifacts_janowski_life/joint_fit.json.
    if (!is_race_pos) return 0.758706102f;
    constexpr std::array<float, 5> pips{0.f, 15.f, 35.f, 60.f, 90.f};
    constexpr std::array<float, 5> life{0.f, .423252042f, .581221225f, .686341074f, .740386354f};
    const float average = 0.5f * (static_cast<float>(player_pips) + static_cast<float>(opponent_pips));
    if (average <= 0.f) return life.front();
    for (size_t i = 1; i < pips.size(); ++i) {
        if (average < pips[i]) {
            const float proportion = (average - pips[i-1]) / (pips[i] - pips[i-1]);
            return life[i-1] + proportion * (life[i] - life[i-1]);
        }
    }
    return life.back();
}

// Money game cube decision (1-ply / raw NN).
static CubeDecision cube_decision_1ply_money(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    float cube_x)
{
    CubeDecision result;
    result.equity_dp = 1.0f;  // Double/Pass: always +1.0 for money games

    // When cube is dead (max_cube_value reached), no cube actions possible.
    // ND = cubeless equity, DT/DP are degenerate, should_double = false.
    if (cube_is_dead(cube)) {
        float cl_eq = cubeless_equity(probs);
        result.equity_nd = cl_eq;
        result.equity_dt = cl_eq;  // Degenerate — can't double
        result.equity_dp = 1.0f;
        result.should_double = false;
        result.should_take = true;
        result.optimal_equity = cl_eq;
        result.is_beaver = false;
        return result;
    }

    // No Double equity: cubeful equity with current cube state.
    // With Jacoby and centered cube, gammons are zeroed (W=1, L=1).
    result.equity_nd = cl2cf_money(probs, cube.owner, cube_x, cube.jacoby_active());

    // Double/Take equity: cubeful equity if cube is doubled and opponent takes.
    // After doubling, the opponent owns the cube at 2x the current value.
    // Jacoby is NOT active here — the cube has been turned, gammons count.
    const int cap = cube.max_cube_value;
    const bool take_at_cap = cap > 0 && cube.cube_value >= cap / 2;
    const float take = 2.0f * (take_at_cap ? cubeless_equity(probs)
                                          : cl2cf_money(probs, CubeOwner::OPPONENT, cube_x, false));
    result.equity_dt = take;
    result.is_beaver = false;
    if (cube.beaver && (cap == 0 || cube.cube_value <= cap / 4)) {
        // Retaining the cube doubles the take value, unless the beaver itself
        // reaches the cap and extinguishes the receiver's recube rights.
        const float beaver = (cap > 0 && cube.cube_value == cap / 4)
                           ? 4.0f * cubeless_equity(probs) : 2.0f * take;
        if (beaver < take) {
            result.equity_dt = beaver;
            result.is_beaver = true;
        }
    }

    // A player who cannot double (the opponent owns the cube) has no
    // decision: report the equities and No Double, exactly as the match path
    // and every N-ply path do. (Until 2026-09-06 this path had no gate and
    // "doubled" whenever DT beat ND.)
    if (!can_double(cube)) {
        result.should_double = false;
        result.should_take = true;
        result.optimal_equity = result.equity_nd;
        return result;
    }

    // Decision logic
    // If we double, the opponent picks the response that gives us LESS equity.
    // With beaver: opponent already chose min(DT, DB, DP) — result.equity_dt
    // reflects the effective response (DB if beaver, DT otherwise).
    float best_double = std::min(result.equity_dt, result.equity_dp);
    result.should_double = (best_double > result.equity_nd);

    // Should opponent take? Take if effective DT < DP (beaver counts as take)
    result.should_take = (result.equity_dt <= result.equity_dp);

    // Optimal equity after both sides play optimally
    if (result.should_double) {
        result.optimal_equity = std::min(result.equity_dt, result.equity_dp);
    } else {
        result.optimal_equity = result.equity_nd;
    }

    return result;
}

// Match play cube decision (1-ply / raw NN).
// Computes ND/DT/DP in MWC space, then converts to equity at original cube value.
static CubeDecision cube_decision_1ply_match(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    float cube_x)
{
    int away1 = cube.match.away1;
    int away2 = cube.match.away2;
    int cv = cube.cube_value;
    bool craw = cube.match.is_crawford;

    CubeDecision result;

    // When cube is dead via max_cube_value, return cubeless MWC as equity.
    if (cube_is_dead(cube)) {
        float mwc = cubeless_value(probs, cube);
        float eq = mwc2eq(mwc, away1, away2, cv, craw);
        result.equity_nd = eq;
        result.equity_dt = eq;
        result.equity_dp = mwc2eq(dp_mwc(away1, away2, cv, craw), away1, away2, cv, craw);
        result.should_double = false;
        result.should_take = true;
        result.optimal_equity = eq;
        result.is_beaver = false;
        return result;
    }

    // DP MWC: opponent passes, player wins cv points
    float dp_m = dp_mwc(away1, away2, cv, craw);

    // ND MWC: cubeful MWC with current cube state
    float nd_m = cl2cf_match(probs, cube, cube_x);

    // DT MWC: cube is doubled and opponent takes.
    // After doubling: cube_value = 2*cv, opponent owns the cube.
    CubeInfo dt_cube = cube;
    dt_cube.cube_value = 2 * cv;
    dt_cube.owner = CubeOwner::OPPONENT;
    float dt_m = cl2cf_match(probs, dt_cube, cube_x);

    // Convert MWC values to equity for display.
    // All three use the SAME normalization (original cube value) so they're
    // directly comparable — matching GNUbg's FindCubeDecision convention.
    result.equity_nd = mwc2eq(nd_m, away1, away2, cv, craw);
    result.equity_dt = mwc2eq(dt_m, away1, away2, cv, craw);
    result.equity_dp = mwc2eq(dp_m, away1, away2, cv, craw);

    // Decision logic in MWC space for correctness (equities are all on the
    // same scale now, but MWC decisions are the canonical approach for match play).
    bool player_can_double = can_double(cube);

    // Post-Crawford automatic double: the trailing player (away1 > 1,
    // opponent at 1-away) should always double — losing costs the match
    // regardless of cube value, but winning scores more points.
    bool auto_double = (!craw && player_can_double && away1 > 1 && away2 == 1);

    if (!player_can_double) {
        // Player cannot double (Crawford, dead cube, etc.)
        result.should_double = false;
        result.should_take = true;  // Irrelevant since no double
        result.optimal_equity = result.equity_nd;
    } else if (auto_double) {
        result.should_double = true;
        result.should_take = (dt_m <= dp_m);
        result.optimal_equity = std::min(result.equity_dt, result.equity_dp);
    } else {
        float best_double_mwc = std::min(dt_m, dp_m);
        result.should_double = (best_double_mwc > nd_m);
        result.should_take = (dt_m <= dp_m);

        if (result.should_double) {
            result.optimal_equity = std::min(result.equity_dt, result.equity_dp);
        } else {
            result.optimal_equity = result.equity_nd;
        }
    }

    return result;
}

CubeDecision cube_decision_1ply(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    float cube_x)
{
    if (cube.is_money()) {
        return cube_decision_1ply_money(probs, cube, cube_x);
    }
    return cube_decision_1ply_match(probs, cube, cube_x);
}

CubeDecision cube_decision_1ply(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    const Board& board,
    bool is_race_pos)
{
    float x;
    if (cube.cube_x_override >= 0.0f) {
        x = cube.cube_x_override;
    } else {
        auto [pp, op] = pip_counts(board);
        x = cube_efficiency(probs, is_race_pos, pp, op, CubeVigModel::Janowski, !cube.is_money());
    }
    return cube_decision_1ply(probs, cube, x);
}

namespace {
using Probabilities = std::array<float, NUM_OUTPUTS>;

float award_equity(int award, const CubeInfo& cube) {
    if (cube.is_money()) return static_cast<float>(award);
    const auto& m = cube.match;
    const int points = static_cast<int>(std::min<int64_t>(
        std::max(m.away1, m.away2), int64_t(std::abs(award)) * cube.cube_value));
    float mwc = get_met_after(m.away1, m.away2, points, award > 0, m.is_crawford);
    return mwc2eq(mwc, m.away1, m.away2, cube.cube_value, m.is_crawford);
}

ridge_detail::EquityBounds rule_bounds(const ridge_detail::OutcomeLimits& limits,
                                       const CubeInfo& cube, float cubeless) {
    if (cube_is_dead(cube)) return {cubeless, cubeless};
    if (cube.jacoby_active()) return {-1.f, 1.f};
    float low = award_equity(-static_cast<int>(limits.max_loss), cube);
    float high = award_equity(static_cast<int>(limits.max_win), cube);
    float anchor = std::clamp(cubeless, low, high);
    if (is_dead_cube(cube)) return {anchor, anchor};
    if (cube.owner == CubeOwner::PLAYER) low = anchor;
    if (cube.owner == CubeOwner::OPPONENT) high = anchor;
    return {low, high};
}

CubeInfo accepted_cube(CubeInfo cube) {
    if (cube.cube_value <= std::numeric_limits<int>::max()/2) cube.cube_value *= 2;
    else cube.cube_value = std::numeric_limits<int>::max();
    cube.owner = CubeOwner::OPPONENT;
    return cube;
}

// Keep both continuations in their own stake's normalized units until the
// response to an offer is priced. In match play the two scales depend on MET.
CubeDecision transferred_decision(float nd, float take, const CubeInfo& cube,
                                  float beaver_price = std::numeric_limits<float>::infinity()) {
    CubeDecision result{};
    result.equity_nd = nd;
    result.equity_dp = 1.f;
    if (cube.is_money()) {
        result.equity_dt = 2.f * take;
        if (can_beaver(cube)) {
            if (!cube.max_cube_value) beaver_price = 4.f * take;
            if (beaver_price < result.equity_dt) {
                result.equity_dt = beaver_price;
                result.is_beaver = beaver_price <= result.equity_dp;
            }
        }
    } else {
        const auto& m = cube.match;
        const float mwc = eq2mwc(take, m.away1, m.away2, accepted_cube(cube).cube_value, m.is_crawford);
        result.equity_dt = mwc2eq(mwc, m.away1, m.away2, cube.cube_value, m.is_crawford);
    }
    const bool legal = can_double(cube);
    const float offer = std::min(result.equity_dt, result.equity_dp);
    // Even a post-Crawford trailer can be too good when a gammon is certain.
    result.should_double = legal && offer > nd;
    result.should_take = !legal || result.equity_dt <= result.equity_dp;
    result.optimal_equity = result.should_double ? offer : nd;
    return result;
}

#include "cube_vig_match_scores.inc"
#include "cube_vig_match_fast.inc"
#include "cube_vig_stage12.inc"

// Truncate the live-cube recursion at the last permitted double. Its take
// buys no recube, so its cash point is the dead doubled game's break-even
// probability against a one-point pass. One level down, interpolate between
// a win and passing the receiver's future redouble at their cash point.
float finite_money_delta(const Probabilities& p, const CubeInfo& ci, float life) {
    float W, L;
    compute_WL(p, W, L);
    float cp = (L + 0.5f) / (W + L);
    float opp_cp = (W + 0.5f) / (W + L);
    for (int stake = ci.max_cube_value / 2; stake > ci.cube_value; stake /= 2) {
        float next_cp = 1.f - opp_cp * (W - 0.5f) / (W + 1.f);
        opp_cp = 1.f - cp * (L - 0.5f) / (L + 1.f);
        cp = next_cp;
    }
    const float tp = 1.f - opp_cp;
    const float win = p[0];
    float limited;
    if (ci.owner == CubeOwner::PLAYER && win < cp)
        limited = -L + (1.f + L) * win / cp;
    else if (ci.owner == CubeOwner::OPPONENT && win >= tp)
        limited = -1.f + (W + 1.f) * (win - tp) / (1.f - tp);
    else if (win < tp)
        limited = ci.jacoby_active() ? -1.f : -L + (L - 1.f) * win / tp;
    else if (win >= cp)
        limited = ci.jacoby_active() ? 1.f : 1.f + (W - 1.f) * (win - cp) / (1.f - cp);
    else
        limited = -1.f + 2.f * (win - tp) / (cp - tp);
    return life * (limited - money_live(W, L, p[0], ci.owner, ci.jacoby_active()));
}

float finite_branch(const Probabilities& p, const CubeInfo& ci, float unlimited,
                    const ridge_detail::OutcomeLimits& limits, float life) {
    const float cl = cube_vig_cubeless(p, ci);
    if (is_dead_cube(ci)) return cl;
    float delta;
    if (ci.is_money()) {
        delta = finite_money_delta(p, ci, life);
    } else {
        const auto& m = ci.match;
        const bool cached_score = match_features::get(ci).use_prepared_values();
        const float limited = cached_score ? match_features::get(ci, ci.max_cube_value).cubeful_mwc(p, ci, life)
                                         : match_mwc_with_limit(p, ci, life, ci.max_cube_value);
        const float open = cached_score ? match_features::get(ci).cubeful_mwc(p, ci, life)
                                       : match_mwc_with_limit(p, ci, life, 0);
        delta = mwc2eq(limited, m.away1, m.away2, ci.cube_value, m.is_crawford)
              - mwc2eq(open, m.away1, m.away2, ci.cube_value, m.is_crawford);
    }
    return rule_bounds(limits, ci, cl).apply(unlimited + delta);
}

FittedCubeVig fitted_open_cube(const Board& board, const Probabilities& raw, const CubeInfo& cube,
                               const Strategy& strategy, bool need_take, ridge_detail::BoardFacts& facts);

FittedCubeVig fitted_finite_cube(const Board& board, const Probabilities& raw, const CubeInfo& cube,
                                 const Strategy& strategy, bool need_take, ridge_detail::BoardFacts& facts) {
    // No actions remain at the cap, including when there are hypothetical
    // gammon or beaver premiums in the unconstrained reference game.
    if (cube_is_dead(cube)) {
        int award = static_cast<int>(check_game_over(board));
        if (!award) award = ridge_detail::certain_next_award(board, player_borne_off(board));
        const float cl = award ? award_equity(award, cube) : cube_vig_cubeless(raw, cube);
        CubeDecision d{};
        d.equity_nd = d.equity_dt = d.optimal_equity = cl;
        d.equity_dp = 1.f;
        d.should_take = true;
        return {d, cl, award, cl};
    }

    CubeInfo open = cube;
    open.max_cube_value = 0;
    // At or above both away scores, another turn of the cube has no value.
    if (!cube.is_money() && cube.max_cube_value >= std::max(cube.match.away1, cube.match.away2))
        return fitted_open_cube(board, raw, open, strategy, need_take, facts);
    const CubeInfo taken = accepted_cube(cube);
    // At the last legal double there is no recube premium to estimate.
    FittedCubeVig fit = fitted_open_cube(board, raw, open, strategy, need_take && !cube_is_dead(taken), facts);
    if (fit.exact_outcome && check_game_over(board) != GameResult::NOT_OVER) return fit;
    const float ordinary = fit.take;
    float nd = fit.decision.equity_nd;
    float beaver = std::numeric_limits<float>::infinity();
    if (fit.exact_outcome) {
        if (can_beaver(cube)) beaver = 4.f * ordinary;
    } else {
        nd = finite_branch(raw, cube, nd, facts.limits, facts.life);
        if (need_take) fit.take = finite_branch(raw, taken, ordinary, facts.limits, facts.life);
        if (need_take && can_beaver(cube)) {
            // The receiver retains ownership after a beaver. Before limiting
            // future recubes the unlimited per-unit price equals ordinary take.
            beaver = 4.f * finite_branch(raw, accepted_cube(taken), ordinary, facts.limits, facts.life);
        }
    }
    fit.decision = transferred_decision(nd, fit.take, cube, beaver);
    return fit;
}
FittedCubeVig fitted_open_cube(const Board& board, const Probabilities& raw, const CubeInfo& cube,
                               const Strategy& strategy, bool need_take, ridge_detail::BoardFacts& facts) {
    CubeInfo reference = cube;
    reference.match = {};
    reference.jacoby = reference.beaver = true;
    CubeVigTactics match_inputs;
    stage12_vig::BoardFeatures s12_feats{};
    const bool use_s12_vig =
        (strategy.cube_vig_model() == CubeVigModel::BranchNet && strategy.is_stage12_funnel());
    const uint64_t s12_id = use_s12_vig ? strategy.eval_identity() : 0;
    const CubeInfo taken = accepted_cube(cube);
    FittedCubeVig fit{};
    // Each score-dead branch has singleton bounds below. Its learned
    // reference value drops out, but a forced award still supersedes the NN
    // probabilities, even for a private no-double-only search leaf.
    if (!cube.is_money() && is_dead_cube(cube) && (!need_take || is_dead_cube(taken))) {
        fit.exact_outcome = static_cast<int>(check_game_over(board));
        if (!fit.exact_outcome)
            fit.exact_outcome = ridge_detail::certain_next_award(board, player_borne_off(board));
        if (!fit.exact_outcome) {
            facts.race = is_race(board);
            facts.limits = ridge_detail::outcome_limits(board, facts.race);
            // finite_branch returns the fixed-stake value immediately for these branches.
            facts.life = 0.f;
        }
        fit.decision.equity_dp = 1.f;
        fit.decision.should_take = true;
    } else if (use_s12_vig) {
        fit = stage12_vig::reference_cube_vig(board, raw, reference, s12_id,
                                              cube.is_money() ? nullptr : &s12_feats,
                                              need_take, &facts);
        if (ridge_cube_vig_supported(cube)) return fit;
    } else {
        fit = reference_cube_vig(board, raw, reference, strategy.cube_vig_model(),
                                 cube.is_money() ? nullptr : &match_inputs, need_take, &facts);
        if (ridge_cube_vig_supported(cube)) return fit;
    }
    if (fit.exact_outcome) {
        const int award = fit.exact_outcome;
        fit.cubeless = award_equity(award, cube);
        fit.take = award_equity(award, taken);
        const float nd = cube.jacoby_active() ? (award > 0 ? 1.f : -1.f) : fit.cubeless;
        if (check_game_over(board) == GameResult::NOT_OVER) {
            fit.decision = transferred_decision(nd, fit.take, cube);
        } else {
            fit.decision.equity_nd = fit.decision.equity_dt = fit.decision.optimal_equity = nd;
        }
        return fit;
    }

    if (cube.is_money()) {
        float nd = fit.decision.equity_nd;
        if (cube.jacoby_active() != reference.jacoby_active()) {
            const float with_jacoby = cl2cf_money(raw, cube.owner, facts.life, true);
            nd += cl2cf_money(raw, cube.owner, facts.life, false) - with_jacoby;
            nd = rule_bounds(facts.limits, cube, fit.cubeless).apply(nd);
        }
        // Turning the cube ends Jacoby. The ordinary take already has the
        // applicable bounds, and beavers change only the offer response.
        fit.decision = transferred_decision(nd, fit.take, cube);
        return fit;
    }
    fit.cubeless = cube_vig_cubeless(raw, cube);
    const auto& limits = facts.limits;
    const auto nd_range = rule_bounds(limits, cube, fit.cubeless);
    const auto take_range = need_take ? rule_bounds(limits, taken, cube_vig_cubeless(raw, taken))
                                      : ridge_detail::EquityBounds{0.f, 0.f};
    float nd = fit.decision.equity_nd;
    if (nd_range.low < nd_range.high || (need_take && take_range.low < take_range.high)) {
        if (use_s12_vig) {
            stage12_vig::MatchBoardInputs local;
            const auto& inputs = stage12_vig::get_match_board_inputs(
                s12_id, board, raw, s12_feats, facts, !need_take, local);
            if (nd_range.low < nd_range.high)
                nd = stage12_vig::match_branch(inputs, limits, cube, nd, nd_range);
            if (need_take && take_range.low < take_range.high)
                fit.take = stage12_vig::match_branch(inputs, limits, taken, fit.take, take_range);
        } else {
            match_fast::BoardInputs local;
            const auto& inputs = match_fast::get_board_inputs(board, raw, match_inputs, facts,
                                                             !need_take, local);
            if (nd_range.low < nd_range.high)
                nd = match_fast::branch(inputs, limits, cube, nd, nd_range);
            if (need_take && take_range.low < take_range.high)
                fit.take = match_fast::branch(inputs, limits, taken, fit.take, take_range);
        }
    }
    fit.take = take_range.apply(fit.take);
    fit.decision = transferred_decision(nd_range.apply(nd), fit.take, cube);
    return fit;
}

const HybridFunnelStrategy* unwrap_pc_dovn_funnel(const Strategy& strategy) {
    const Strategy* s = &strategy;
    while (const auto* bs = dynamic_cast<const BearoffStrategy*>(s)) {
        s = &bs->base();
    }
    if (s->is_stage12_funnel()) {
        const auto* hf = static_cast<const HybridFunnelStrategy*>(s);
        if (hf->has_pc_dovn()) return hf;
    }
    return nullptr;
}

FittedCubeVig fit_with_facts(const Board& board, const Probabilities& raw, const CubeInfo& cube,
                             const Strategy& strategy, bool need_take, ridge_detail::BoardFacts& facts) {
    if (const auto* hf = unwrap_pc_dovn_funnel(strategy)) {
        return hf->evaluate_pc_dovn_cube(board, raw, cube, need_take, facts);
    }
    return cube.max_cube_value > 1 ? fitted_finite_cube(board, raw, cube, strategy, need_take, facts)
                                   : fitted_open_cube(board, raw, cube, strategy, need_take, facts);
}

float checker_from_fit(const CubeInfo& mover_cube, float mover_cubeless, const FittedCubeVig& next,
                       const ridge_detail::OutcomeLimits& limits) {
    if (next.exact_outcome) return -next.decision.optimal_equity;
    const float vig = next.cubeless - next.decision.optimal_equity;
    return rule_bounds(limits, mover_cube, mover_cubeless).apply(mover_cubeless + vig);
}

ridge_detail::OutcomeLimits flipped_limits(const ridge_detail::OutcomeLimits& limits) {
    return {limits.max_loss, limits.max_win, limits.opponent_off, limits.player_off};
}

// With no future cube rights the checker anchor determines the value on
// its own. A game ending on the next roll still settles at its exact award.
float fixed_checker_value(const Board& endpoint, Probabilities& mover_probs, const CubeInfo& cube,
                          const Strategy* strategy = nullptr) {
    int award = -static_cast<int>(check_game_over(endpoint));
    if (!award) {
        const int other_off = opponent_borne_off(endpoint);
        if (other_off >= 13) award = ridge_detail::certain_next_award(flip(endpoint), other_off);
    }
    if (award) {
        mover_probs = terminal_probs(static_cast<GameResult>(-award));
        return -award_equity(award, flip_cube_perspective(cube));
    }
    if (strategy) {
        if (const auto* hf = unwrap_pc_dovn_funnel(*strategy)) {
            hf->apply_post_move_score_film(endpoint, mover_probs, cube);
        }
    }
    const float cl = cube_vig_cubeless(mover_probs, cube);
    if (cube_is_dead(cube)) return cl;
    const auto limits = ridge_detail::outcome_limits(endpoint, is_race(endpoint));
    return rule_bounds(limits, cube, cl).apply(cl);
}
} // namespace

float gammonless_no_double(float dead, const CubeInfo& ci) {
    if (cube_is_dead(ci)) return dead;
    const Probabilities p{(1.f + dead) * .5f, 0.f, 0.f, 0.f, 0.f};
    float live = money_live(1.f, 1.f, p[0], ci.owner, false);
    if (ci.max_cube_value) live += finite_money_delta(p, ci, 1.f);
    const float vig = .70f * (live - dead);
    if (ci.gammonless == Gammonless::Janowski) return dead + vig;

    // Ridge residual on the frozen DMP and live-cube values. See
    // experiments/gammonless/fit.py. All features vanish at a certain result.
    constexpr float weights[3][4] = {
        {0.12687271f,  0.01136638f,  0.01555086f, -0.03281717f}, // centered
        {0.22716382f, -0.03110705f, -0.05553525f,  0.04816646f}, // roller owns
        {0.32575318f,  0.04601118f, -0.04411784f,  0.04254148f}, // opponent owns
    };
    const auto& w = weights[static_cast<int>(ci.owner)];
    const float tail = 1.f - std::abs(dead);
    const float v = dead + (1.f + w[0]) * vig + tail * (w[1] + w[2] * dead + w[3] * std::abs(dead));
    return std::clamp(v, ci.owner == CubeOwner::PLAYER ? dead : -1.f,
                         ci.owner == CubeOwner::OPPONENT ? dead : 1.f);
}

FittedCubeVig fitted_cube_vig(const Board& board, const Probabilities& raw,
                              const CubeInfo& cube, const Strategy& strategy, bool need_take) {
    ridge_detail::BoardFacts facts;
    return fit_with_facts(board, raw, cube, strategy, need_take, facts);
}

float fitted_checker_equity(const Board& mover_board, const CubeInfo& mover_cube,
                            float mover_cubeless, const FittedCubeVig& next,
                            bool settle_pass) {
    if (settle_pass && (next.exact_outcome || (next.decision.should_double && !next.decision.should_take)))
        return -next.decision.optimal_equity;
    if (ridge_cube_vig_supported(mover_cube))
        return ridge_checker_equity(mover_board, mover_cube, mover_cubeless, next);
    if (next.exact_outcome) return -next.decision.optimal_equity;
    const auto limits = ridge_detail::outcome_limits(mover_board, is_race(mover_board));
    return checker_from_fit(mover_cube, mover_cubeless, next, limits);
}

float fitted_leaf_continuation(const Board& board, const Probabilities& canonical,
                               const Probabilities& reported, const CubeInfo& cube,
                               const Strategy& strategy, int& exact_outcome) {
    ridge_detail::BoardFacts facts;
    auto fit = fit_with_facts(board, canonical, cube, strategy, false, facts);
    exact_outcome = fit.exact_outcome;
    fit.decision.optimal_equity = fit.decision.equity_nd;
    if (reported == canonical && unwrap_pc_dovn_funnel(strategy) != nullptr) {
        return fit.decision.equity_nd;
    }
    return -checker_from_fit(flip_cube_perspective(cube), -cube_vig_cubeless(reported, cube),
                             fit, flipped_limits(facts.limits));
}

CubeDecision evaluate_cube_vig_1ply(
    const Board& board, std::array<float, NUM_OUTPUTS>& roller_probs,
    const CubeInfo& cube, const Strategy& strategy, float cube_x)
{
    if (!fitted_cube_vig_supported(cube, strategy.cube_vig_model()))
        return cube_decision_1ply(roller_probs, cube, cube.cube_x_override >= 0.f ? cube.cube_x_override : cube_x);
    if (const auto* hf = unwrap_pc_dovn_funnel(strategy)) {
        if (hf->score_film_enabled() && !is_race(board)) {
            auto mover_p = invert_probs(roller_probs);
            hf->apply_post_move_score_film(flip(board), mover_p, flip_cube_perspective(cube));
            roller_probs = invert_probs(mover_p);
        }
    }
    const auto fit = fitted_cube_vig(board, roller_probs, cube, strategy);
    if (fit.exact_outcome)
        roller_probs = terminal_probs(static_cast<GameResult>(fit.exact_outcome));
    return fit.decision;
}

static float apply_checker_vig(const Board& endpoint, Probabilities& mover_probs,
                               const Probabilities& canonical, const CubeInfo& cube, const Strategy& strategy) {
    const auto next = flip_cube_perspective(cube);
    const bool legal = can_double(next);
    ridge_detail::BoardFacts facts;
    auto fit = fit_with_facts(flip(endpoint), canonical, next, strategy, legal, facts);
    if (!legal) fit.decision.optimal_equity = fit.decision.equity_nd;
    if (fit.exact_outcome) {
        mover_probs = terminal_probs(static_cast<GameResult>(-fit.exact_outcome));
    } else if (const auto* hf = unwrap_pc_dovn_funnel(strategy)) {
        hf->apply_post_move_score_film(endpoint, mover_probs, cube);
    }
    if (strategy.is_stage12_funnel() && legal && (fit.exact_outcome || (fit.decision.should_double && !fit.decision.should_take)))
        return -fit.decision.optimal_equity;
    return checker_from_fit(cube, cube_vig_cubeless(mover_probs, cube), fit, flipped_limits(facts.limits));
}

float checker_vig_from_endpoint_probs(const Board& endpoint, Probabilities& mover_probs,
                                      const CubeInfo& cube, const Strategy& strategy) {
    if (is_dead_cube(cube)) return fixed_checker_value(endpoint, mover_probs, cube, &strategy);
    return apply_checker_vig(endpoint, mover_probs, invert_probs(mover_probs), cube, strategy);
}

float evaluate_checker_vig_1ply(const Board& endpoint, Probabilities& mover_probs,
                                const CubeInfo& cube, const Strategy& strategy, float cube_x) {
    if (!fitted_cube_vig_supported(cube, strategy.cube_vig_model()))
        return post_move_cubeful_equity_1ply(endpoint, mover_probs, cube, cube_x, strategy.cube_vig_model());
    if (is_dead_cube(cube)) return fixed_checker_value(endpoint, mover_probs, cube, &strategy);
    if (const auto* hf = unwrap_pc_dovn_funnel(strategy)) {
        if (hf->canonical_1ply_checker() || hf->active_routing_mode() != PcRoutingMode::Hard20H) {
            return apply_checker_vig(endpoint, mover_probs, invert_probs(mover_probs), cube, strategy);
        }
    }
    const auto canonical = invert_probs(strategy.evaluate_probs(endpoint, is_race(endpoint)));
    return apply_checker_vig(endpoint, mover_probs, canonical, cube, strategy);
}

float post_move_cubeful_equity_1ply(
    const Board& board, const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube, float cube_x, CubeVigModel mode)
{
    const GameResult result = check_game_over(board);
    if (result == GameResult::NOT_OVER && cube_x < 0.0f && cube.cube_x_override < 0.0f
            && !cube_is_dead(cube)) {
        const auto [mover_pips, next_pips] = pip_counts(board);
        cube_x = cube_efficiency(invert_probs(probs), is_race(board), next_pips, mover_pips, mode, !cube.is_money());
    }
    return post_move_cubeful_equity_1ply(probs, cube, cube_x, result);
}

float post_move_cubeful_equity_1ply(
    const std::array<float, NUM_OUTPUTS>& probs, const CubeInfo& cube,
    float cube_x, GameResult result)
{
    if (result != GameResult::NOT_OVER) {
        const int outcome = static_cast<int>(result);
        if (cube.is_money()) {
            // In the engine's explicit cubeless mode (cap 1), gammons count.
            if (cube.jacoby_active() && !cube_is_dead(cube))
                return outcome > 0 ? 1.0f : -1.0f;
            return static_cast<float>(outcome);
        }
        return award_equity(outcome, cube);
    }

    if (cube_is_dead(cube)) return cl2cf(probs, cube, cube_x);
    const auto next_probs = invert_probs(probs);
    const CubeInfo next_cube = flip_cube_perspective(cube);
    if (cube.cube_x_override >= 0.0f) cube_x = cube.cube_x_override;
    if (!can_double(next_cube))
        return -cl2cf(next_probs, next_cube, cube_x);
    return -cube_decision_1ply(next_probs, next_cube, cube_x).optimal_equity;
}

// ---------------------------------------------------------------------------
// N-ply cubeful evaluation
// ---------------------------------------------------------------------------

// The public N-ply cubeful entry points below delegate to the evaluation
// engine in cube_eval.cpp (cubeful_equity_nply_multi).

float cubeful_equity_nply(
    const Board& board,
    CubeOwner owner,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter,
    int n_threads,
    const Strategy* move_filter)
{
    CubeInfo cube;
    cube.cube_value = 1;
    cube.owner = owner;
    float out = 0.0f;
    cubeful_equity_nply_multi(board, &cube, 1, strategy, n_plies, &out,
                              filter, n_threads, move_filter);
    return out;
}

// Match play overload: returns cubeful equity (NOT MWC).
float cubeful_equity_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter,
    int n_threads,
    const Strategy* move_filter)
{
    float out = 0.0f;
    cubeful_equity_nply_multi(board, &cube, 1, strategy, n_plies, &out,
                              filter, n_threads, move_filter);
    return out;
}

// Returns post-roll probabilities from the N-ply CUBE-AWARE tree, in the
// player-on-roll's perspective at `board`. Same traversal as
// cubeful_equity_nply (the probs are accumulated through the tree), so the
// returned probs reflect cube/match-aware interior move picks throughout.
//
// Used by `post_move_analytics` when the inner analyzer is N-ply and the
// caller wants probs that depend on cube state (e.g. for a 1-away match score).
std::array<float, NUM_OUTPUTS> cubeful_probs_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter,
    int n_threads,
    const Strategy* move_filter)
{
    float out = 0.0f;
    std::array<float, NUM_OUTPUTS> probs{};
    cubeful_equity_nply_multi(board, &cube, 1, strategy, n_plies, &out,
                              filter, n_threads, move_filter, false, &probs);
    return probs;
}

// Returns BOTH the cube-aware probs and the cubeful equity from a single
// traversal of the cubeful tree. Avoids a second tree walk when callers want
// both (per-candidate checker play analytics).
CubefulProbsAndEquity cubeful_probs_and_equity_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter,
    int n_threads,
    const Strategy* move_filter,
    const Board* root_board)
{
    float out = 0.0f;
    std::array<float, NUM_OUTPUTS> probs{};
    cubeful_equity_nply_multi(board, &cube, 1, strategy, n_plies, &out,
                              filter, n_threads, move_filter, false, &probs,
                              /*deep_prefilter=*/false, root_board);
    return {probs, out};
}

} // namespace bgbot
