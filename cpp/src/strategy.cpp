// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#include "bgbot/strategy.h"
#include "bgbot/board.h"
#include "bgbot/cube.h"        // for cube-aware checker scoring
#include "bgbot/encoding.h"
#include "bgbot/neural_net.h"
#include "bgbot/hybrid_nnue.h"
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <typeinfo>
#include <vector>

namespace bgbot {

CubeVigModel parse_cube_vig_model(std::string_view name, std::string_view strategy_type) {
    if (name == "janowski") return CubeVigModel::Janowski;
    if (name != "ridge" && name != "branch_net")
        throw std::invalid_argument("cube_vig must be 'janowski', 'ridge', or 'branch_net'");
    if (strategy_type != "backgame_pair_phased" && strategy_type != "hybrid_funnel")
        throw std::invalid_argument("Fitted cube vig requires a phased S11 or Stage 12 strategy");
    return name == "ridge" ? CubeVigModel::Ridge : CubeVigModel::BranchNet;
}

std::array<float, NUM_OUTPUTS> Strategy::evaluate_probs(
    const Board& board, bool pre_move_is_race) const
{
    // Default: approximate from equity. Non-NN strategies (e.g. PubEval)
    // only produce a single equity value; we map it to a win probability.
    double eq = evaluate(board, pre_move_is_race);
    float p_win = static_cast<float>(std::clamp((eq + 1.0) / 2.0, 0.0, 1.0));
    return {p_win, 0.0f, 0.0f, 0.0f, 0.0f};
}

std::array<float, NUM_OUTPUTS> Strategy::evaluate_probs(
    const Board& board, const Board& pre_move_board) const
{
    return evaluate_probs(board, is_race(pre_move_board));
}

int Strategy::best_move_index(const std::vector<Board>& candidates,
                              bool pre_move_is_race) const {
    int best_idx = 0;
    double best_val = -1e30;

    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        double val = evaluate(candidates[i], pre_move_is_race);
        if (val > best_val) {
            best_val = val;
            best_idx = i;
        }
    }
    return best_idx;
}

int Strategy::best_move_index(const std::vector<Board>& candidates,
                              const Board& pre_move_board) const {
    return best_move_index(candidates, is_race(pre_move_board));
}

// ----- Cube-aware move selection (default implementations) -----
//
// Clamp the candidate probabilities to enforce position invariants before
// scoring the next roller's cube decision. Both selectors share the same tie-break rule.

int Strategy::best_move_index_cubeful(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    const CubeInfo& ci,
    float cube_x) const
{
    const int n = static_cast<int>(candidates.size());
    std::vector<std::array<float, NUM_OUTPUTS>> probs_per(n);
    std::vector<double> equities(n);
    batch_evaluate_candidates_equity_probs(candidates, pre_move_board,
                                           equities.data(), probs_per.data());

    // Same ranking rule as best_move_index_cubeful_multi below -- cubeful
    // equity, ties broken on money cubeless equity. These two must never
    // diverge: they are the cube-aware selection entry points, and a rollout's
    // VR mean and its played move have to agree on the rule or luck stops
    // having zero mean.
    std::vector<float> cf_vals(n);
    for (int i = 0; i < n; ++i) {
        clamp_probs_to_board(probs_per[i], candidates[i]);
        cf_vals[i] = evaluate_checker_vig_1ply(candidates[i], probs_per[i], ci, *this, cube_x);
    }
    return pick_best_with_tiebreak(cf_vals.data(), probs_per.data(), n);
}

void Strategy::best_move_index_cubeful_multi(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    const CubeInfo* cubes,
    int n_cubes,
    float cube_x,
    int* out_indices) const
{
    // Evaluate cubeless probs once per candidate (expensive part — NN batch),
    // then score the next cube decision for each cube state.
    const int n = static_cast<int>(candidates.size());
    std::vector<std::array<float, NUM_OUTPUTS>> probs_per(n);
    if (typeid(*this) == typeid(BackgameAwarePairStrategy) ||
        typeid(*this) == typeid(HybridFunnelStrategy)) {
        // Siblings share their pre-move network and hidden-layer base. The
        // batch writes both arrays, even though only probabilities rank moves.
        thread_local std::vector<double> equities;
        equities.resize(n);
        batch_evaluate_candidates_equity_probs(
            candidates, pre_move_board, equities.data(), probs_per.data());
    } else {
        for (int i = 0; i < n; ++i) {
            const GameResult result = check_game_over(candidates[i]);
            probs_per[i] = result == GameResult::NOT_OVER
                ? evaluate_probs(candidates[i], pre_move_board) : terminal_probs(result);
        }
    }
    for (int i = 0; i < n; ++i) {
        clamp_probs_to_board(probs_per[i], candidates[i]);
    }

    // Rank by cubeful equity, breaking exact ties on money cubeless equity
    // (see pick_best_with_tiebreak in cube.h). probs_per is already in hand,
    // so the tie-break costs a handful of flops per candidate.
    std::vector<float> cf_vals(n);
    for (int c = 0; c < n_cubes; ++c) {
        for (int i = 0; i < n; ++i) {
            cf_vals[i] = evaluate_checker_vig_1ply(candidates[i], probs_per[i], cubes[c], *this, cube_x);
        }
        out_indices[c] = pick_best_with_tiebreak(cf_vals.data(), probs_per.data(), n);
    }
}

// ----- Default batch evaluation implementations -----
// These loop over candidates individually. Concrete strategies override
// with optimized batch encoding + forward pass implementations.

int Strategy::evaluate_candidates_equity(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    double* equities) const
{
    int best_idx = 0;
    double best_eq = -1e30;
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        GameResult r = check_game_over(candidates[i]);
        double eq;
        if (r != GameResult::NOT_OVER) {
            eq = compute_equity(terminal_probs(r));
        } else {
            eq = compute_equity(evaluate_probs(candidates[i], pre_move_board));
        }
        if (equities) equities[i] = eq;
        if (eq > best_eq) {
            best_eq = eq;
            best_idx = i;
        }
    }
    return best_idx;
}

int Strategy::batch_evaluate_candidates_equity(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    double* equities) const
{
    return evaluate_candidates_equity(candidates, pre_move_board, equities);
}

int Strategy::batch_evaluate_candidates_equity_probs(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    double* equities,
    std::array<float, NUM_OUTPUTS>* probs_out) const
{
    int best_idx = 0;
    double best_eq = -1e30;
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        GameResult r = check_game_over(candidates[i]);
        std::array<float, NUM_OUTPUTS> probs;
        double eq;
        if (r != GameResult::NOT_OVER) {
            probs = terminal_probs(r);
            eq = compute_equity(probs);
        } else {
            probs = evaluate_probs(candidates[i], pre_move_board);
            eq = compute_equity(probs);
        }
        if (equities) equities[i] = eq;
        if (probs_out) probs_out[i] = probs;
        if (eq > best_eq) {
            best_eq = eq;
            best_idx = i;
        }
    }
    return best_idx;
}

int Strategy::batch_evaluate_candidates_best_prob(
    const std::vector<Board>& candidates,
    const Board& pre_move_board,
    double* equities,
    std::array<float, NUM_OUTPUTS>* best_probs_out) const
{
    int best_idx = 0;
    double best_eq = -1e30;
    std::array<float, NUM_OUTPUTS> best_probs{};
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        GameResult r = check_game_over(candidates[i]);
        std::array<float, NUM_OUTPUTS> probs;
        double eq;
        if (r != GameResult::NOT_OVER) {
            probs = terminal_probs(r);
            eq = compute_equity(probs);
        } else {
            probs = evaluate_probs(candidates[i], pre_move_board);
            eq = compute_equity(probs);
        }
        if (equities) equities[i] = eq;
        if (eq > best_eq) {
            best_eq = eq;
            best_idx = i;
            best_probs = probs;
        }
    }
    if (best_probs_out) *best_probs_out = best_probs;
    return best_idx;
}

void Strategy::evaluate_indexed_candidates_probs(
    const std::vector<Board>& cands,
    const int* idxs,
    int n,
    const Board& /*node_board*/,
    uint64_t /*node_id*/,
    int /*node_depth*/,
    std::array<float, NUM_OUTPUTS>* out,
    int /*pinned*/) const
{
    for (int j = 0; j < n; ++j) {
        const Board& c = cands[idxs[j]];
        out[idxs[j]] = evaluate_probs(c, is_race(c));
    }
}

} // namespace bgbot
