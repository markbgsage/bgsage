// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#pragma once

#include "strategy.h"
#include "multipy.h"
#include "match_equity.h"
#include "types.h"
#include <array>
#include <cstdint>
#include <memory>

namespace bgbot {

// Who owns the doubling cube.
// CENTERED: either player can double (initial state).
// PLAYER: the player on roll owns the cube.
// OPPONENT: the opponent owns the cube.
enum class CubeOwner { CENTERED, PLAYER, OPPONENT };

// Stage 13 and 14 unlimited variants. The last two are experimental comparison policies.
enum class Gammonless : uint8_t { Off, Fitted, Janowski, ZeroPrice };

// Current state of the doubling cube (money game or match play).
struct CubeInfo {
    int cube_value = 1;                      // 1, 2, 4, 8, ...
    CubeOwner owner = CubeOwner::CENTERED;
    MatchInfo match;                         // Default: {0,0,false} = money game
    float cube_x_override = -1.0f;          // If >= 0, override auto-detected cube efficiency
    bool jacoby = false;                     // Jacoby rule (money games only)
    bool beaver = false;                     // Beaver rule (money games only)
    int max_cube_value = 0;                  // 0 = unlimited, >0 = cap (1 = cubeless)

    Gammonless gammonless = Gammonless::Off;
    bool singles_only() const { return gammonless != Gammonless::Off; }

    bool is_money() const { return match.is_money(); }

    // Is Jacoby rule currently active? Only when: money game + Jacoby enabled +
    // cube has never been turned (centered). Once the cube is turned, gammons count.
    bool jacoby_active() const {
        return !singles_only() && jacoby && is_money() && owner == CubeOwner::CENTERED;
    }
};

// Flip cube ownership (PLAYER <-> OPPONENT, CENTERED stays).
// Used when flipping the board perspective after a half-move.
inline CubeOwner flip_owner(CubeOwner o) {
    if (o == CubeOwner::PLAYER) return CubeOwner::OPPONENT;
    if (o == CubeOwner::OPPONENT) return CubeOwner::PLAYER;
    return CubeOwner::CENTERED;
}

// Flip a CubeInfo to the opponent's perspective.
// PLAYER ↔ OPPONENT, CENTERED stays. Match away values swapped.
inline CubeInfo flip_cube_perspective(const CubeInfo& cube) {
    CubeInfo opp;
    opp.cube_value = cube.cube_value;
    opp.owner = flip_owner(cube.owner);
    opp.match = cube.match.flip();
    opp.cube_x_override = cube.cube_x_override;
    opp.jacoby = cube.jacoby;
    opp.gammonless = cube.gammonless;
    opp.beaver = cube.beaver;
    opp.max_cube_value = cube.max_cube_value;
    return opp;
}

// Can the player on roll legally double?
inline bool can_double(const CubeInfo& ci) {
    // Cube at or above max → cannot double (max_cube_value=1 means cubeless)
    if (ci.max_cube_value > 0 && ci.cube_value >= ci.max_cube_value)
        return false;
    if (!ci.is_money()) {
        return can_double_match(ci.match.away1, ci.match.away2,
                                ci.cube_value, ci.owner, ci.match.is_crawford);
    }
    return ci.owner == CubeOwner::CENTERED || ci.owner == CubeOwner::PLAYER;
}

// True when losing at the current stake already costs the player on roll the
// match, as for the trailer after the Crawford game. Doubling then risks nothing.
inline bool loss_ends_match(const CubeInfo& ci) {
    return !ci.is_money() && ci.match.away2 <= ci.cube_value;
}

// Availability of an immediate beaver in the hypothetical offered branch.
// The comparison avoids multiplying the current stake by four.
inline bool can_beaver(const CubeInfo& ci) {
    return ci.is_money() && ci.beaver &&
           (ci.max_cube_value == 0 || ci.cube_value <= ci.max_cube_value / 4);
}

// True when the cube can never be turned again.
// Used to skip all cubeful overhead (Janowski, cubeful VR, cube checks).
// Typical use: max_cube_value=1 makes the entire game cubeless.
inline bool cube_is_dead(const CubeInfo& ci) {
    // A rule cap is independent of match-score cube ownership. Score-based
    // dead cubes are handled by is_dead_cube() during conversion. A fixed
    // match stake still uses the MET for checker play and settlement.
    return ci.max_cube_value > 0 && ci.cube_value >= ci.max_cube_value;
}

// Compute W (average win value) and L (average loss value) from cubeless probs.
// W = 1 + (P(gw) + P(bw)) / P(win)
// L = 1 + (P(gl) + P(bl)) / (1 - P(win))
// Edge cases: if P(win)=0, W=1; if P(win)=1, L=1.
void compute_WL(const std::array<float, NUM_OUTPUTS>& probs, float& W, float& L);

// Live cube equity (piecewise linear, depends on cube ownership).
// Returns equity normalized to cube value 1.
float money_live(float W, float L, float p_win, CubeOwner owner,
                 bool jacoby = false);

// Cubeless equity from probabilities.
// E = 2*P(win) - 1 + P(gw) - P(gl) + P(bw) - P(bl)
inline float cubeless_equity(const std::array<float, NUM_OUTPUTS>& probs) {
    return 2.0f * probs[0] - 1.0f + probs[1] - probs[3] + probs[2] - probs[4];
}

// Epsilon within which two candidate selection values count as TIED for
// move-selection purposes. See pick_best_with_tiebreak().
inline constexpr float MOVE_TIE_EPSILON = 1e-6f;

// Choose the best candidate index given per-candidate selection `values`
// (higher is better) and their cubeless probability vectors, breaking ties on
// money cubeless equity.
//
// WHY. The selection value can be genuinely flat across every legal move: at
// 3-away/2-away with the cube on 2, a single, a gammon and a backgammon all
// simply lose the match, so all 105 moves of a 5-5 came out at EXACTLY the
// same equity (measured spread 0.000000). Selection was then arbitrary and the
// engine happily left checkers in the opponent's home board, reporting a 3.57%
// backgammon loss for a position whose true value is 0% -- the unlimited game,
// where the same position has a real 0.12 equity spread, gets it right. Where
// the primary value cannot distinguish two moves, prefer the one that is
// better on raw cubeless merit; it costs nothing and it is what a human does.
//
// This does NOT change any reported equity -- only which of several
// equal-equity moves is picked, so attributed error (and therefore PR) is
// unchanged.
//
// Deterministic and order-independent: the maximum is found first, so the
// result never depends on candidate ordering (a running-best comparison with
// an epsilon would).
//
// PERSPECTIVE: this MAXIMISES, so `values` and `probs` must both be in the
// MOVER's perspective. Some rankings (the N-ply cubeful rescore in
// multipy.cpp) hold opponent-POV values and argmin them; applying this
// helper there unchanged would select the WORST move in every flat
// position. Rank the mover's own post-move probs instead.
//
// VR CONTRACT: rollout variance reduction requires the move the trial PLAYS
// and the move the VR MEAN assumes to be selected by an IDENTICAL rule. Any
// site that adopts this tie-break must be reachable from both, or luck stops
// having zero mean and every rolled-out probability is biased.
inline int pick_best_with_tiebreak(const float* values,
                                   const std::array<float, NUM_OUTPUTS>* probs,
                                   int n)
{
    if (n <= 0) return 0;
    float best_v = values[0];
    for (int i = 1; i < n; ++i) {
        if (values[i] > best_v) best_v = values[i];
    }
    int best = 0;
    float best_cl = -1e30f;
    for (int i = 0; i < n; ++i) {
        if (values[i] < best_v - MOVE_TIE_EPSILON) continue;
        const float cl = cubeless_equity(probs[i]);
        if (cl > best_cl) { best_cl = cl; best = i; }
    }
    return best;
}

// Cubeless value of a position expressed in the units the cubeful evaluation
// carries: EQUITY for money, MWC for match play. The N-ply cubeful recursion
// works entirely in MWC space for match (cl2cf_match returns MWC), so a dead
// cube that short-circuits the Janowski interpolation must insert a cubeless
// MWC there -- inserting money equity silently corrupts the result once it is
// normalised (observed: a 2-ply match ND of +10.43 where +0.31 was correct).
// Money behaviour is exactly cubeless_equity(), unchanged.
inline float cubeless_value(const std::array<float, NUM_OUTPUTS>& probs,
                            const CubeInfo& ci) {
    if (ci.is_money()) return cubeless_equity(probs);
    return cubeless_mwc(probs, ci.match.away1, ci.match.away2,
                        ci.cube_value, ci.match.is_crawford);
}

// Cubeless anchor in the same units as the displayed cube equities, at ci's
// stake. A match search uses MWC internally and normalizes at its boundary.
inline float cube_vig_cubeless(const std::array<float, NUM_OUTPUTS>& probs,
                               const CubeInfo& ci) {
    if (ci.is_money()) return cubeless_equity(probs);
    return mwc2eq(cubeless_value(probs, ci), ci.match.away1, ci.match.away2,
                  ci.cube_value, ci.match.is_crawford);
}

inline float cube_vig_cubeless(const std::array<float, NUM_OUTPUTS>& probs,
                               const CubeInfo& ci, CubeVigModel mode) {
    return mode == CubeVigModel::BranchNet && ci.max_cube_value != 1 && ci.cube_x_override < 0.f
           ? cube_vig_cubeless(probs, ci) : cubeless_equity(probs);
}

// Cubeless-to-cubeful conversion (Janowski interpolation).
// E_cubeful = E_dead * (1 - x) + E_live * x
// Returns cubeful equity normalized to cube value 1.
float cl2cf_money(const std::array<float, NUM_OUTPUTS>& probs,
                  CubeOwner owner, float cube_x);

// Jacoby-aware overload: when jacoby_active, gammons/backgammons are zeroed
// (W=1, L=1, dead-cube equity = 2*P(win)-1).
float cl2cf_money(const std::array<float, NUM_OUTPUTS>& probs,
                  CubeOwner owner, float cube_x, bool jacoby_active);

// Gammonless no-double value from the Stage 13 DMP readout, per current cube.
float gammonless_no_double(float dead, const CubeInfo& ci);

// Unlimited Janowski uses the calibrated contact index or the pure-race pip
// curve. Match play and fitted residuals keep their original interpolation.
float cube_efficiency(
    const std::array<float, NUM_OUTPUTS>& probs,
    bool is_race_pos,
    int player_pips,
    int opponent_pips,
    CubeVigModel mode = CubeVigModel::Janowski,
    bool is_match = false);

// ---------------------------------------------------------------------------
// Match play cubeful evaluation (Janowski in MWC space)
// ---------------------------------------------------------------------------

// Live-cube cash points for match play (GNUbg GetPoints recursion).
// Works from the highest cube level where both players can survive a recube
// (nDead) back down to `cv`, handling dead-cube and live-cube branches and
// automatic redoubles per the MET. Gammon/backgammon ratios are from the
// player's perspective (rG0/rBG0 for player wins, rG1/rBG1 for player losses).
// Returns via out parameters the live-cube cash points in each player's own
// P(win) space:
//   player_cp = above this P(win), opponent would pass the player's double
//   opp_cp    = above opponent's P(win) = 1 - p, opponent would cash by doubling
// Player's live-cube take point (their own P(win) threshold below which they
// pass an opponent's double) = 1 - opp_cp.
void get_match_points(
    int away1, int away2, int cv, bool craw,
    float rG0, float rBG0,        // gammon/bg ratios for player's wins
    float rG1, float rBG1,        // gammon/bg ratios for player's losses
    float& player_cp,             // out: player's cash point
    float& opp_cp);               // out: opponent's cash point

// Cubeless-to-cubeful for match play (returns MWC).
// Uses Janowski interpolation in MWC space with MET-based anchor points.
// Three internal variants by ownership (centered/owned/unavailable).
float cl2cf_match(const std::array<float, NUM_OUTPUTS>& probs,
                  const CubeInfo& cube, float cube_x);

// Unified cubeless-to-cubeful: dispatches to cl2cf_money() or cl2cf_match().
// For money game: returns cubeful equity.
// For match play: returns cubeful equity (MWC converted to equity via mwc2eq).
float cl2cf(const std::array<float, NUM_OUTPUTS>& probs,
            const CubeInfo& cube, float cube_x);

// Result of a cube decision analysis.
struct CubeDecision {
    float equity_nd;      // No Double equity (normalized to cube=1)
    float equity_dt;      // Double/Take equity (or Double/Beaver if is_beaver)
    float equity_dp;      // Double/Pass equity (+1.0 for money, MET-based for match)
    bool should_double;   // True if doubling is correct
    bool should_take;     // True if opponent should take (vs pass/beaver counts as take)
    float optimal_equity; // Cubeful equity after optimal play by both sides
    bool is_beaver = false; // True if opponent would beaver (DT field = DB equity)
};

// ---------------------------------------------------------------------------
// 2-ply detail structures for cube decision analysis
// ---------------------------------------------------------------------------

// Detail for a single opponent roll within the 2-ply detail view.
struct OpponentRollDetail {
    int die1, die2;
    Board post_move_board;    // Player's perspective (original player, not opponent)
    float cubeful_equity;     // Player's perspective, per-initial-cube
    // Cubeless probabilities [W, Gw, Bw, Gl, Bl] in the original player's
    // perspective, averaged over the same N-ply paths as cubeful_equity.
    std::array<float, NUM_OUTPUTS> probs{};
};

// Detail for a single player roll within the 2-ply detail view.
struct PlayerRollDetail {
    int die1, die2;
    Board post_move_board;    // Player's perspective
    float cubeful_equity;     // Player's perspective, per-initial-cube,
                              // incorporates opponent's optimal cube decision
    // Cubeless probabilities [W, Gw, Bw, Gl, Bl] in the player's perspective,
    // averaged along the checker plays used by the cube search.
    std::array<float, NUM_OUTPUTS> probs{};
    bool is_terminal = false; // Player's move ended the game (no opponent rolls)
    bool opponent_dp = false; // Opponent has Double/Pass (game over, no opponent rolls)
    std::vector<OpponentRollDetail> opponent_rolls; // 21 entries (empty if terminal/DP)
};

// Per-roll details for the first two turns of a cube decision analysis.
// Two sections: ND (No Double) and DT (Double/Take) scenarios.
struct TwoPlyDetails {
    std::vector<PlayerRollDetail> nd_player_rolls; // ND scenario: 21 entries
    std::vector<PlayerRollDetail> dt_player_rolls; // DT scenario: 21 entries
};

// Board-aware entry points for the evaluator's selected 1P model. The checker
// keeps its parent-routed cubeless anchor. An exact settlement updates probs.
CubeDecision evaluate_cube_vig_1ply(
    const Board& board, std::array<float, NUM_OUTPUTS>& roller_probs,
    const CubeInfo& cube, const Strategy& strategy, float cube_x);
float evaluate_checker_vig_1ply(
    const Board& endpoint, std::array<float, NUM_OUTPUTS>& mover_probs,
    const CubeInfo& cube, const Strategy& strategy, float cube_x = -1.0f);

// Compute cube decision for a pre-roll position (1-ply / raw NN).
// `probs` are cubeless pre-roll probabilities from the player's perspective.
// Uses Janowski interpolation with the given cube efficiency.
CubeDecision cube_decision_1ply(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    float cube_x);

// Convenience: compute cube decision using auto-detected cube efficiency.
CubeDecision cube_decision_1ply(
    const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube,
    const Board& board,
    bool is_race_pos);

// Value a completed checker play, including the next roller's immediate cube
// decision. Board, probabilities, cube and returned normalized equity are all
// in the mover's perspective. A settled board pays out directly. A CubeInfo
// efficiency override takes precedence over an optional precomputed index.
float post_move_cubeful_equity_1ply(
    const Board& board, const std::array<float, NUM_OUTPUTS>& probs,
    const CubeInfo& cube, float cube_x = -1.0f, CubeVigModel mode = CubeVigModel::Janowski);

// Same value when a caller has already resolved the index and terminal result.
float post_move_cubeful_equity_1ply(
    const std::array<float, NUM_OUTPUTS>& probs, const CubeInfo& cube,
    float cube_x, GameResult result);

// ---------------------------------------------------------------------------
// N-ply cubeful evaluation
// ---------------------------------------------------------------------------

// Compute cubeful equity for a pre-roll position at N-ply depth (money game).
// The position is from the player-on-roll's perspective (before rolling).
// Cube efficiency x is only used at 1-ply leaves (Janowski).
// At internal nodes, cube decisions emerge naturally from recursion.
//
// `owner` is from the player-on-roll's perspective:
//   PLAYER   = the player on roll owns the cube
//   OPPONENT = the opponent owns the cube
//   CENTERED = cube is in the center
//
// Returns cubeful equity normalized to cube value 1.
//
// Checker play uses cubeless evaluation (negligible impact on move selection).
float cubeful_equity_nply(
    const Board& board,           // pre-roll, player's perspective
    CubeOwner owner,              // cube ownership from player's perspective
    const Strategy& strategy,     // cubeless base strategy
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr);

// Compute cubeful equity for a pre-roll position at N-ply depth (money or match).
// Uses full CubeInfo including match state. For money game, dispatches to
// the CubeOwner overload. For match play, works in MWC space internally
// and returns cubeful equity (MWC converted via mwc2eq).
float cubeful_equity_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr);

// Returns post-roll probabilities from the N-ply CUBE-AWARE tree, in the
// player-on-roll's perspective at `board`. Mirrors `cubeful_equity_nply` (CubeInfo
// overload) but accumulates probs from the same tree — interior move picks use
// 1-ply cubeful equity against `cube` (shared-cube MVP), so the returned probs
// reflect match-aware play throughout, unlike `evaluate_probs_nply` which uses
// cubeless interior picks.
std::array<float, NUM_OUTPUTS> cubeful_probs_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr);

// Returns BOTH post-roll probabilities AND cubeful equity from a single
// traversal of the N-ply CUBE-AWARE tree. Same probs as `cubeful_probs_nply`,
// same equity as `cubeful_equity_nply` (CubeInfo overload). Use this when the
// caller wants both (e.g. per-candidate checker play analytics) to avoid two
// independent tree traversals.
struct CubefulProbsAndEquity {
    std::array<float, NUM_OUTPUTS> probs;
    float equity;
};

CubefulProbsAndEquity cubeful_probs_and_equity_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr,
    const Board* root_board = nullptr);   // root routing: the decision's pre-move board

// Evaluate all legal checker endpoints using the shared decision context.
std::vector<CubefulProbsAndEquity> cubeful_checker_endpoints_nply(
    const Board& before, const std::vector<Board>& endpoints, const CubeInfo& cube,
    const Strategy& strategy, int plies, int threads);

// Batched version: evaluate cubeful equity for the SAME board at N-ply depth
// against MULTIPLE cube states simultaneously. Returns one equity per cube
// state in `out`, in the same order as `cubes`.
//
// This is the key optimization for rollout truncation with two cube branches
// (ND and DT): the cubeful recursion shares move selection, cubeless NN
// evaluations and recursive tree traversal across cube states -- only the
// Janowski leaf conversions and the cube-decision collapses at internal nodes
// differ per state. Result is numerically equivalent to calling the single-
// cube `cubeful_equity_nply` once per state, but typically ~Nx faster when
// there are N cube states sharing the same tree.
//
// All cubes must be the same flavor (all money OR all match, and if match
// the same away1/away2/is_crawford). In practice the rollout's ND and DT
// branches satisfy this by construction.
//
// The returned values are equities (money game) or equities-via-mwc2eq
// (match play), matching the single-cube overload's return semantics.
// probs_out: when non-null, receives the tree's cubeless pre-roll probs in
// the player-on-roll's perspective (same convention as cubeful_probs_nply),
// accumulated through the same traversal — no extra tree walk.
//
// deep_prefilter: when true, nodes strictly below the entry ply prune
// candidates to the PubEval-top-14 before NN evaluation. Used by
// rollout-internal evaluations (truncation, in-trial cube decisions, cubeful
// move rescoring), where the slight per-call shift averages out over hundreds
// of trials. Standalone deterministic N-ply analytics leave it off.
void cubeful_equity_nply_multi(
    const Board& board,
    const CubeInfo* cubes,
    int n_cubes,
    const Strategy& strategy,
    int n_plies,
    float* out,                              // size n_cubes
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr,
    bool fTop = false,                       // true: caller already built ND+DT pairs
    std::array<float, NUM_OUTPUTS>* probs_out = nullptr,
    bool deep_prefilter = false,
    const Board* root_board = nullptr);   // root routing: the decision's pre-move board

// Batched cube decision: evaluate cube decisions for multiple branches that
// share the same board.  For each input cube in `cubes`, this is exactly
// equivalent to calling `cube_decision_nply` individually.  Internally all
// branches are processed in a single recursion with cci = 2 * n_cubes and
// fTop = true, so move selection and the cubeless NN evaluations are shared
// across all branches.  Writes N CubeDecision results into `out`.
// deep_prefilter: see cubeful_equity_nply_multi.
void cube_decision_nply_multi(
    const Board& board,
    const CubeInfo* cubes,
    int n_cubes,
    const Strategy& strategy,
    int n_plies,
    CubeDecision* out,                       // size n_cubes
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr,
    bool deep_prefilter = false);

// Compute full cube decision at N-ply depth.
// `board` is pre-roll from the player's perspective.
// Returns CubeDecision with ND/DT/DP equities and optimal play decisions.
// move_filter: optional cheap strategy (e.g. PubEval) for pre-filtering candidates
// in move selection before evaluating survivors with the full strategy.
CubeDecision cube_decision_nply(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter = MoveFilters::TINY,
    int n_threads = 1,
    const Strategy* move_filter = nullptr,
    std::array<float, NUM_OUTPUTS>* probs_out = nullptr);

// Compute full cube decision at N-ply depth, with per-roll details for the
// first two turns (player + opponent) under the No Double scenario.
// Requires n_plies >= 2. Populates 21 player-roll entries on nonterminal
// boards. At 3-ply and above it includes opponent rolls if play continues.
// Both the details and probs_out come from the decision tree.
// All equities are per-initial-cube, from the player's perspective.
CubeDecision cube_decision_nply_with_details(
    const Board& board,
    const CubeInfo& cube,
    const Strategy& strategy,
    int n_plies,
    const MoveFilter& filter,
    int n_threads,
    TwoPlyDetails& details,
    const Strategy* move_filter = nullptr,
    std::array<float, NUM_OUTPUTS>* probs_out = nullptr);

// Compute cube decision from cubeless pre-roll probabilities (Janowski conversion).
// This is the simplest form of cubeful evaluation from any source of cubeless probs
// (rollout, N-ply, etc.) — just applies Janowski to the given probs.
// Same as cube_decision_1ply but with auto-detected cube efficiency.
inline CubeDecision cube_decision_from_probs(
    const std::array<float, NUM_OUTPUTS>& cubeless_probs,
    const CubeInfo& cube,
    const Board& board,
    bool is_race_pos)
{
    return cube_decision_1ply(cubeless_probs, cube, board, is_race_pos);
}

// Clear this thread's cubeful evaluation cache (the per-thread,
// cube-state-keyed memoization table used by the N-ply cubeful engine).
// Entries persist across calls on a thread; call this before reusing a
// thread for an unrelated evaluation batch (rollout dispatch does this for
// each worker at the start of every rollout).
void clear_cubeful_eval_cache();

// Fingerprint of a cube-state array. Used for the cubeful evaluation cache
// keys and for validating shared cube-decision caches across rollout trials.
uint64_t cube_state_fingerprint(const CubeInfo* cubes, int n);

// Multi-ply ND/DT checker-trajectory bifurcation policy (for Experiment 3):
//   0 = SharedND (default: all cube branches share ND's checker move)
//   1 = BifurcateTop (fork ND vs DT checker move at root roll ply only)
//   2 = BifurcateAll (fork ND vs DT checker move at any ply where picks diverge)
//   3 = BifurcateMargin (fork only when secondary branch regret >= margin)
enum class NplyBifurcationPolicy : int {
    SharedND = 0,
    BifurcateTop = 1,
    BifurcateAll = 2,
    BifurcateMargin = 3,
};
void set_nply_bifurcation_policy(int policy, float margin = 0.003f);
int get_nply_bifurcation_policy();
float get_nply_bifurcation_margin();

// Profiling counters for cubeful recursion (debug only)
void reset_cubeful_counters();
void print_cubeful_counters();

struct CubefulCounters {
    int64_t leaf_count;
    int64_t internal_count;
    int64_t cache_hit_count;
    int64_t move_gen_count;
    int64_t total_candidates;
};
CubefulCounters get_cubeful_counters();

} // namespace bgbot
