// SPDX-License-Identifier: MPL-2.0
// Copyright (C) 2026 Mark Higgins
#pragma once

#include "strategy.h"
#include "multipy.h"
#include "cube.h"
#include "types.h"
#include <memory>
#include <array>
#include <vector>
#include <cstdint>
#include <cmath>
#include <atomic>
#include <functional>
#include <stdexcept>

namespace bgbot {

class BearoffDB;  // forward declaration

// Configuration for evaluation strength of a specific purpose (checker play or
// cube decisions) within rollout trials.
//
// When is_set() is false (ply=0, rollout_trials=0), the purpose inherits from
// the legacy decision_ply / late_ply fields in RolloutConfig.
//
// Two modes:
//   N-ply:  set ply >= 1 (1 = raw NN, 2+ = multi-ply lookahead)
//   Truncated rollout:  set rollout_trials > 0 (overrides ply)
struct TrialEvalConfig {
    int ply = 0;                    // 0 = unset (inherit default), 1+ = N-ply depth
    // Truncated rollout mode (when rollout_trials > 0, overrides ply)
    int rollout_trials = 0;         // 0 = N-ply mode, >0 = truncated rollout
    int rollout_depth = 5;          // Truncation depth for inner rollout
    int rollout_ply = 1;            // Decision ply within inner rollout

    bool is_set() const { return ply > 0 || rollout_trials > 0; }
    bool is_rollout() const { return rollout_trials > 0; }
};

// Exception thrown when a rollout is cancelled via cancel_flag.
struct RolloutCancelled : std::runtime_error {
    RolloutCancelled() : std::runtime_error("Rollout cancelled") {}
};

// Progress callback for rollout operations.
// Called periodically with (completed_trials, total_trials).
using RolloutProgressCallback = std::function<void(int completed, int total)>;

struct RolloutConfig {
    int n_trials = 36;           // Number of trial games per candidate
    int truncation_depth = 7;    // Half-moves before truncating (0 = play to completion)
    int decision_ply = 1;        // Default checker ply (backward compat, 1 = raw NN)
    int truncation_ply = -1;     // Ply for truncation evaluation (-1 = same as decision_ply)
    bool enable_vr = true;       // Use the 1-ply evaluator for the VR mean and actual
    bool parallelize_trials = false;  // Allow parallel trial dispatch for truncated N-ply rollouts
    MoveFilter filter = MoveFilters::TINY;  // Filter for candidate selection at top level
    int n_threads = 0;           // Threads for parallelizing trials (0 = auto)
    uint32_t seed = 42;
    int late_ply = -1;           // Default late checker ply (-1 = same as decision_ply)
    int late_threshold = 20;     // First half-move using the late checker strategy
    int ultra_late_threshold = 2; // First half-move using the 1-ply checker strategy

    // The move-1 cache picks each trial's second half-move at 1-ply by
    // default, whatever the checker configuration. When true it picks with the
    // checker strategy the trial uses at that half-move instead, so a rollout
    // configured never to play at 1-ply really never does. VR is unaffected:
    // its mean and actual stay 1-ply.
    bool move1_full_ply = false;

    // When true (default), trial-level checker move selection uses CUBEFUL
    // equity including the next roller's cube option instead of
    // cubeless equity. A single active branch selects for its own cube state.
    // The ND and DT branches share the chosen board, with ND driving selection
    // while both are active. A post-move rollout uses this same two-branch
    // decision from the opponent's perspective. See ROLLOUT.md.
    bool cubeful_trial_moves = true;

    // When cubeful_trial_moves is on, stop using cube-aware selection at
    // half-move >= this threshold and fall back to cubeless selection at
    // those moves. Late-game cube state is usually settled (cube turned
    // to a level both branches accepted, or D/P'd ending one branch), so
    // cube-aware selection adds little signal but real cost. 0 = inherit
    // from ultra_late_threshold (no separate fallback). For full rollouts
    // with ultra_late_threshold=9999, set this to a smaller value (e.g. 12)
    // to bound cube-aware work to the early game.
    int cubeful_late_threshold = 0;

    // Per-purpose evaluation overrides.
    // When is_set(), override the legacy decision_ply / late_ply defaults.
    // When unset: checker inherits decision_ply, cube inherits decision_ply.
    TrialEvalConfig checker;        // Checker play evaluation
    TrialEvalConfig checker_late;   // Late-game checker play
    TrialEvalConfig cube;           // Cube decision evaluation
    TrialEvalConfig cube_late;      // Compatibility field. Take/pass uses cube throughout the trial.

    // A direct 1P opening checker or cube decision uses the selected cube-vig
    // model. When both start deeper, all trial evaluators use Janowski.
    bool uses_selected_cube_vig() const {
        const auto is_one_ply = [this](const TrialEvalConfig& eval) {
            return !eval.is_rollout() && (eval.is_set() ? eval.ply : decision_ply) <= 1;
        };
        return is_one_ply(checker) || is_one_ply(cube);
    }

    // Cancellation flag. When non-null and set to true, the rollout aborts
    // between trial chunks. Checked by run_trials_parallel() and
    // cubeful_cube_decision(). Thread-safe: read with relaxed ordering.
    std::atomic<bool>* cancel_flag = nullptr;

    // Target-standard-error batch mode (opt-in). When target_se > 0, the
    // cube-decision rollout treats n_trials as a BATCH size and runs repeated
    // batches with different seeds (sharing all caches), accumulating per-trial
    // statistics until the ND-equity standard error drops below target_se (or
    // max_batches batches have run). 0 = disabled (single batch, existing
    // behavior). Only the cube-decision path consults this; the per-candidate
    // checker rollout is driven by a separate lockstep loop.
    double target_se = 0.0;
    int max_batches = 50;   // safety cap on the number of batches
};

// Result of rolling out a single position.
struct RolloutResult {
    double equity = 0.0;                             // From per-prob VR corrected probs
    double std_error = 0.0;                          // SE of equity
    std::array<float, NUM_OUTPUTS> mean_probs = {};
    std::array<float, NUM_OUTPUTS> prob_std_errors = {};  // SE per probability component
    double scalar_vr_equity = 0.0;                   // Scalar equity VR (diagnostic)
    double scalar_vr_se = 0.0;                       // SE of scalar equity VR
};

// Monte Carlo rollout strategy with XG-style variance reduction.
//
// Wraps a base strategy and evaluates positions by playing out trial games
// from the given position. At each half-move in a trial:
//   1. VR mean: evaluate best move for all 21 dice outcomes at 1-ply
//   2. Move selection: pick best move for actual roll using checker strategy
//   3. Cube decisions: evaluate pre-roll probabilities with the trial cube policy
//   4. VR luck: evaluate chosen move at 1-ply, luck = actual(1-ply) - mean(1-ply)
//   5. Accumulate luck from starting player's perspective
//   6. At truncation/game-end: VR result = outcome - accumulated luck
//
// VR is decoupled from the decision strategy: VR always uses base_ (1-ply)
// regardless of checker/cube strategies. Since VR tracks luck = (actual - mean)
// with both at 1-ply, biases cancel.
//
// Checker play and cube decisions can use different evaluation strengths:
//   - N-ply (MultiPlyStrategy) for fast multi-ply lookahead
//   - Truncated rollout (inner RolloutStrategy with n_threads=1) for higher accuracy
// Both support late/ultra-late fallback to cheaper strategies at depth.
//
// Truncation evaluation runs through the cubeful evaluation engine
// (cube_eval.cpp) at truncation_ply (defaults to decision_ply) — a fused
// cubeful walk for live cube branches, a dead-cube walk for cubeless
// trials. Bearoff truncation positions short-circuit to exact DB probs;
// 1-ply truncation uses the base strategy directly.
//
// Move-0 caching: all trials share the same starting position, so there are
// only 21 possible first-roll decisions. These are computed once and shared
// via Move0Cache, eliminating (n_trials - 21) redundant N-ply evaluations.
//
// Parallelism: trials are distributed across threads (not scenarios).
// N-ply strategies inside trials use serial evaluation (parallel_evaluate=false).
// The base strategy is used read-only and must be thread-safe.
//
// Unified trial function: run_trial_unified handles both cubeless (n_branches=0)
// and cubeful (n_branches>0) rollout modes. When all branches have dead cubes
// (cube_is_dead), all cubeful overhead is skipped — zero performance cost
// compared to a dedicated cubeless function.
class RolloutStrategy : public Strategy {
public:
    CubeVigModel cube_vig_model() const override { return base_->cube_vig_model(); }
    RolloutStrategy(std::shared_ptr<Strategy> base, RolloutConfig config);

    // Hybrid constructor: uses filter_base for 1-ply filtering/opponent move
    // selection within multi-ply strategies, base for leaf evaluations and VR.
    RolloutStrategy(std::shared_ptr<Strategy> base,
                    std::shared_ptr<Strategy> filter_base,
                    RolloutConfig config);

    // Strategy interface
    double evaluate(const Board& board, bool pre_move_is_race) const override;
    std::array<float, NUM_OUTPUTS> evaluate_probs(
        const Board& board, bool pre_move_is_race) const override;
    std::array<float, NUM_OUTPUTS> evaluate_probs(
        const Board& board, const Board& pre_move_board) const override;
    int best_move_index(const std::vector<Board>& candidates,
                        bool pre_move_is_race) const override;
    int best_move_index(const std::vector<Board>& candidates,
                        const Board& pre_move_board) const override;

    // Screen endpoints by 1-ply post-move equity for each cube, then evaluate
    // survivors with cubeful_rollout_position. The filter uses cube_x and
    // the deeper rollouts compute their own leaf cube efficiencies.
    //
    // NOTE: This is expensive (per-candidate per-cube cubeful rollout). The
    // primary use case is when this RolloutStrategy is the trial-level checker
    // strategy of an outer rollout (truncated-rollout-within-rollout), where
    // n_trials is small (e.g. 42-360) and n_threads = 1.
    int best_move_index_cubeful(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        const CubeInfo& ci,
        float cube_x) const override;

    void best_move_index_cubeful_multi(
        const std::vector<Board>& candidates,
        const Board& pre_move_board,
        const CubeInfo* cubes,
        int n_cubes,
        float cube_x,
        int* out_indices) const override;

    // Rollout a single post-move position.
    RolloutResult rollout_position(
        const Board& board,
        RolloutProgressCallback progress = nullptr) const;

    // Result of a cubeful cube decision rollout.
    struct CubefulRolloutResult {
        double nd_equity = 0.0;     // ND cubeful equity (basis cube units)
        double nd_se = 0.0;         // Standard error of ND
        double dt_equity = 0.0;     // DT cubeful equity (basis cube units)
        double dt_se = 0.0;         // Standard error of DT
        double db_equity = 0.0;     // Independently priced fourfold branch for a finite cap.
        double db_se = 0.0;
        // Covariances of the branch means with the ND mean. Every branch is
        // scored on the same trial games, so they move together; these let a
        // caller price the uncertainty of a *difference* between branches,
        // which can be smaller than the branches' own SEs suggest.
        double nd_dt_cov = 0.0;
        double nd_db_cov = 0.0;

        bool prefers_beaver_to_take(const CubeInfo& cube) const {
            return can_beaver(cube) && (cube.max_cube_value ? db_equity < dt_equity : dt_equity < 0.0);
        }
        bool is_beaver(const CubeInfo& cube) const {
            return prefers_beaver_to_take(cube) && (!cube.max_cube_value || db_equity <= 1.0);
        }
        double effective_dt(const CubeInfo& cube) const {
            if (!prefers_beaver_to_take(cube)) return dt_equity;
            return cube.max_cube_value ? db_equity : 2.0 * dt_equity;
        }
        double effective_dt_se(const CubeInfo& cube) const {
            // Uncapped rollouts report the standard error of the ordinary take.
            return cube.max_cube_value && prefers_beaver_to_take(cube) ? db_se : dt_se;
        }
        // Standard error of effective_dt(cube) - nd_equity: the doubling
        // question's own uncertainty. Uses the shared-trial covariance, so it
        // is the SE of the paired difference, not sqrt(nd_se^2 + dt_se^2).
        double double_gap_se(const CubeInfo& cube) const {
            double a = 1.0, se = dt_se, cov = nd_dt_cov;
            if (prefers_beaver_to_take(cube)) {
                if (cube.max_cube_value) { se = db_se; cov = nd_db_cov; }
                else a = 2.0;
            }
            double var = a * a * se * se + nd_se * nd_se - 2.0 * a * cov;
            return std::sqrt(var > 0.0 ? var : 0.0);
        }

        // Cubeless pre-roll rollout (from player-on-roll's perspective)
        RolloutResult cubeless;

        // Target-SE batch mode bookkeeping (target_se mode only).
        int n_batches = 1;            // batches actually run
        long long total_trials = 0;   // total trials across batches (0 => n_trials)
        bool se_converged = true;     // false if max_batches hit before target_se
    };

    // Cubeful rollout for cube decisions. Common dice price no double,
    // ordinary take, and, for a finite cap that permits it, a separate beaver.
    // Cube decisions at subsequent half-moves use the configured cube strategy.
    // `pre_roll_board` is from the player-on-roll's perspective (before rolling).
    CubefulRolloutResult cubeful_cube_decision(
        const Board& pre_roll_board,
        const CubeInfo& cube,
        RolloutProgressCallback progress = nullptr) const;

    // Target-standard-error variant of cubeful_cube_decision. Treats n_trials
    // as a batch size and runs repeated batches with different seeds (sharing
    // the Move0/Move1 caches, prefilled once, and the SharedPosCache),
    // accumulating until the ND-equity SE <= config.target_se or
    // config.max_batches batches have run. Batch 0 uses config.seed, so with
    // max_batches==1 the result is identical to cubeful_cube_decision().
    CubefulRolloutResult cubeful_cube_decision_batched(
        const Board& pre_roll_board,
        const CubeInfo& cube,
        RolloutProgressCallback progress = nullptr) const;

    // Result of a cubeful position rollout (single-branch, for checker play).
    struct CubefulPositionResult {
        double cubeful_equity = 0.0;   // Cubeful equity (basis cube units, mover perspective)
        double cubeful_se = 0.0;       // Standard error of cubeful equity
        RolloutResult cubeless;         // Cubeless probs/equity from same trials
    };

    // Rollout-level cubeful equity of a post-move position, INCLUDING the
    // opponent's optimal cube action at the start of their turn. Used by the
    // checker-play analyzer; mirrors the multi-ply pattern
    // cubeful_equity_nply(opp_perspective) so that
    //   checker_play_cubeful_equity(move M) ==
    //     -cube_action_optimal_equity(opp_perspective_after_M)
    // at the same eval level.
    //
    // `post_move_board` is from the just-moved player's (SP's) perspective.
    // `cube` is also from SP's perspective. The returned cubeful_equity is in
    // basis-cube units (i.e. per `cube.cube_value`).
    //
    // Implementation is a thin wrapper around `cubeful_cube_decision` on the
    // flipped (opponent's perspective) position: the opp's ND/DT/DP options
    // are collapsed into the optimal cube action using the same rule the
    // cube_decision pybind binding applies, then sign-flipped back to SP.
    // Cubeless probs from the same trials are inverted to SP's perspective.
    CubefulPositionResult cubeful_rollout_position(
        const Board& post_move_board,
        const CubeInfo& cube,
        RolloutProgressCallback progress = nullptr) const;

    // ---- Recorded rollouts (the Rollout Simulator) ----
    //
    // record_paths runs n_trials trials of ONE cubeful branch from a pre-roll
    // position and keeps every game: each half-move's cube action, dice, play,
    // the decision values the engine used, the top candidate plays as the
    // engine scored them, and the roll luck. ROLLOUT.md "Recorded rollouts" has
    // the full contract. Conventions:
    //   * The starting mover (SP) is the player on roll in `pre_roll_board`.
    //   * Value fields (raw, luck, value_after, cl_*) are in SP's perspective,
    //     exactly as the engine accumulates them. Money values are points per
    //     basis cube; match values are SP's match-winning chance (MWC).
    //   * Boards, cube decisions and candidates are in the MOVER's perspective.
    //     Their money values are equity per CURRENT cube; match values are the
    //     mover's MWC.
    static constexpr int RECORD_TOP_K = 5;
    static constexpr uint8_t RECORD_PLY_EXACT = 255;

    struct RecordedCandidate {
        Board board{};                               // post-move, mover perspective
        float equity = 0.0f;                         // see conventions above
        std::array<float, NUM_OUTPUTS> probs{};      // post-move, mover perspective
        uint8_t ply = 1;                             // 1, N, or RECORD_PLY_EXACT
    };

    // One half-move by the player on roll: an optional cube action, then the
    // roll and the play. A pass ends the game at this step and has no dice.
    struct RecordedStep {
        Board board_after{};          // mover perspective; the pre-roll board on a pass
        uint8_t die1 = 0, die2 = 0;   // as rolled; 0, 0 on a pass
        uint8_t cube_action = 0;      // 0 none, 1 no double, 2 double/take,
                                      // 3 double/beaver, 4 double/pass
        int32_t cube_value_before = 1;
        int8_t cube_owner_before = 0; // mover-relative: 0 centred, 1 mover, 2 opponent
        int32_t cube_value_after = 1;
        int8_t cube_owner_after = 0;
        bool can_double = false;
        std::array<float, 3> cd_values{};            // ND, DT, DP (NaN when no decision)
        std::array<float, NUM_OUTPUTS> cd_probs{};   // mover's pre-roll probs (NaN when none)
        uint8_t cd_ply = 0;                          // 1, N, RECORD_PLY_EXACT; 0 = none
        std::array<float, NUM_OUTPUTS> probs_after{};// 1-ply post-move, mover view (NaN on a pass)
        float value_after = 0.0f;                    // its 1-ply cubeful value, SP view (NaN on a pass)
        double luck = 0.0;                           // cubeful roll luck, SP view, as added
        std::array<double, NUM_OUTPUTS> luck_cl{};   // cubeless roll luck, SP view, as added
        bool luck_valid = false;                     // false at step 0 and on a pass
        uint8_t cand_count = 0;
        uint16_t n_legal = 0;
    };

    struct RecordedTrial {
        std::vector<RecordedStep> steps;
        std::vector<RecordedCandidate> cands;   // steps' candidates, in step order
        uint8_t end_kind = 0;      // 1 bear-off, 2 pass, 3 move cap
        int8_t winner = 0;         // +1 SP, -1 the other side, 0 cap
        uint8_t multiplier = 0;    // 1/2/3 at a bear-off, 1 for a pass, 0 at the cap
        bool jacoby_single = false;
        int32_t final_cube = 0;    // the cube the game was scored at
        int8_t final_owner = 0;    // 0 centred, +1 SP, -1 the other side
        int32_t offered_cube = 0;  // the cube offered, when the game ended by a pass
        double raw = 0.0;          // the branch's raw (non-VR) result, SP view
        std::array<double, NUM_OUTPUTS> cl_raw{};       // raw cubeless outcome, SP view
        std::array<double, NUM_OUTPUTS> cl_cont_luck{}; // cubeless roll luck after a pass
    };

    struct RecordedPaths {
        int n_trials = 0;
        uint32_t seed = 0;
        int basis_cube = 1;
        std::vector<RecordedTrial> trials;
    };

    // `branch_cube` is the cube state the trials play with, AFTER the root cube
    // decision (which is the caller's: move 0 has no cube check). `basis_cube`
    // is the cube before that decision and normalises money values. Requires a
    // full rollout with VR, cube-aware trial moves and no ply drop-off
    // (truncation_depth == 0, ultra_late_threshold >= 200, cubeful_late_threshold
    // in {0, >= 200}), n_trials a multiple of 36, N-ply (not truncated-rollout)
    // checker and cube evaluators, and a starting cube below any configured
    // maximum. Throws std::invalid_argument otherwise.
    RecordedPaths record_paths(
        const Board& pre_roll_board,
        const CubeInfo& branch_cube,
        int basis_cube,
        RolloutProgressCallback progress = nullptr) const;

    const RolloutConfig& config() const { return config_; }
    // The rollout's own 1P policy, including exact bearoff once configured.
    // Public checker filters use the same evaluator as their simulated trials.
    const std::shared_ptr<Strategy>& trial_evaluator() const {
        return base_bearoff_ ? base_bearoff_ : base_;
    }

    // Reseed the rollout RNG (changes the stratified dice). Used to run
    // independent seeded batches of the same position while keeping the
    // SharedPosCache warm (e.g. lockstep target-SE checker rollouts driven
    // from Python). Clears the cached dice so the next rollout regenerates them.
    void set_seed(uint32_t seed) {
        config_.seed = seed;
        cached_dice_.clear();
        cached_max_moves_ = 0;
    }

    // Bearoff DB: when set, positions in the DB are evaluated exactly.
    // Input positions that are bearoff get immediate results (no simulation).
    // Truncation evaluations also use the DB when applicable.
    void set_bearoff_db(const BearoffDB* db);
    const BearoffDB* bearoff_db() const { return bearoff_db_; }

    // Set a cheap filter strategy (e.g. PubEval) for pre-filtering candidates
    // in cubeful N-ply recursion during trials. Reduces expensive NN evaluations
    // by narrowing candidates before full-model evaluation.
    void set_move_filter(std::shared_ptr<Strategy> filter);  // defined in rollout.cpp

    // Clear thread-local N-ply caches. Call between independent positions
    // when reusing the same strategy to prevent state accumulation.
    void clear_internal_caches() const;

    // Request cancellation of an in-progress rollout. Thread-safe.
    // After calling cancel(), all subsequent rollout_position() and
    // cubeful_cube_decision() calls will abort early.
    // Call reset_cancel() before reusing the strategy for a new rollout.
    void cancel();
    void reset_cancel();
    bool is_cancelled() const;

private:
    // Owned cancel flag for strategies created via Python bindings.
    // config_.cancel_flag points to this when set via cancel().
    std::atomic<bool> owned_cancel_flag_{false};
    mutable std::vector<std::vector<std::pair<int, int>>> cached_dice_;
    mutable int cached_max_moves_ = 0;

    std::shared_ptr<Strategy> base_;
    std::shared_ptr<Strategy> base_bearoff_;  // base_ wrapped in BearoffStrategy (when DB set)
    const BearoffDB* bearoff_db_ = nullptr;

    // Optional cheap filter strategy for pre-filtering candidates in cubeful
    // N-ply recursion (e.g., PubEval). When set, move selection inside
    // cubeful_eval_recursive narrows candidates with this filter before
    // evaluating survivors with the full model.
    std::shared_ptr<Strategy> move_filter_;
    RolloutConfig config_;
    mutable std::unique_ptr<SharedPosCache> shared_pos_cache_;

    // Checker play strategies (move selection during trials).
    // If checker config specifies >1-ply, wraps base_ in MultiPlyStrategy.
    // If checker config specifies truncated rollout, wraps in child RolloutStrategy.
    std::shared_ptr<Strategy> checker_strat_;

    // Late-game checker play strategy (used after late_threshold half-moves).
    std::shared_ptr<Strategy> checker_late_strat_;

    // Cube decision evaluation configs (resolved from RolloutConfig).
    // Used to dispatch to the right cube decision function during trials:
    //   ply == 1: the selected 1-ply cube approximation
    //   ply > 1:  cube_decision_nply (full cubeful N-ply recursion)
    //   is_rollout: inner_rollout->cubeful_cube_decision (cubeful rollout)
    TrialEvalConfig cube_eval_config_;
    TrialEvalConfig cube_late_eval_config_;

    // Inner RolloutStrategy for truncated rollout cube decisions (n_threads=1).
    // Only created when cube config specifies rollout_trials > 0.
    std::shared_ptr<RolloutStrategy> cube_inner_rollout_;
    std::shared_ptr<RolloutStrategy> cube_late_inner_rollout_;

    // Truncation evaluation strategy — always the base (1-ply) strategy,
    // used only when truncation_ply == 1. N-ply truncation evaluations go
    // through the cubeful evaluation engine instead (see run_trial_unified).
    std::shared_ptr<Strategy> truncation_strat_;

    // Effective truncation ply level (for N-ply cubeful evaluation at truncation).
    int truncation_ply_;

    // Whether VR is enabled (from config_.enable_vr).
    bool vr_enabled_;

    // The 21 unique dice rolls (shared with MultiPlyStrategy).
    struct DiceRoll { int d1, d2, weight; };
    static const std::array<DiceRoll, 21> ALL_ROLLS;

    // Result from a single trial.
    struct TrialResult {
        std::array<float, NUM_OUTPUTS> probs;  // Per-prob VR corrected, SP perspective
        double equity;                         // Final equity from `probs`
        double scalar_vr_equity;               // Scalar equity VR corrected, SP perspective
    };

    // --- Move-0 shared cache ---
    //
    // All trials in a rollout share the same starting position. There are only
    // 21 possible first rolls, so the move-0 N-ply decision can be computed
    // once and shared across all trials with the same first roll. This avoids
    // (n_trials - 21) redundant N-ply evaluations at move 0.
    //
    // Parallel nonbatched cubeful rollouts reserve all scheduled move-0 and
    // move-1 entries before dispatch. One prefill worker per first roll
    // writes each entry and release-stores ready. Readers acquire-load the
    // state and wait only for their required roll. Unreserved entries may
    // be claimed on demand by a trial using compare_exchange.
    struct Move0Cache {
        static constexpr int N_ROLLS = 21;
        std::atomic<int> state[N_ROLLS];  // 0=empty, 1=computing, 2=ready
        Board chosen[N_ROLLS];            // The best post-move board for each roll

        Move0Cache() {
            for (int i = 0; i < N_ROLLS; ++i)
                state[i].store(0, std::memory_order_relaxed);
        }
    };

    struct VarianceReductionCache;

    // Precomputed move-1 data for cubeful pre-roll rollouts.
    // After move 0 there are only 21 possible boards (one per first roll), so
    // we can share the entire move-1 VR table and actual-roll decision across
    // all trials that hit the same first roll.
    struct Move1Cache {
        struct Entry {
            bool race = false;
            float cube_x = 0.0f;
            std::array<float, NUM_OUTPUTS> mover_probs = {};
            std::array<std::array<float, NUM_OUTPUTS>, Move0Cache::N_ROLLS> roll_best_probs = {};
            std::array<int, Move0Cache::N_ROLLS> best_candidate_idx = {};
            std::array<GameResult, Move0Cache::N_ROLLS> roll_results = {};
            std::array<double, NUM_OUTPUTS> cl_mean_probs = {0, 0, 0, 0, 0};
            double cl_mean_eq = 0.0;
            std::array<Board, Move0Cache::N_ROLLS> chosen = {};
        };

        std::atomic<int> state[Move0Cache::N_ROLLS];  // 0=empty, 1=computing, 2=ready
        std::array<Entry, Move0Cache::N_ROLLS> entries = {};

        // Per-first-roll cube-decision cache. At half-move 1 the board (one
        // per first roll) and both branch cube states are identical across
        // all trials, so the escalated N-ply cube decisions can be computed
        // once per first roll instead of once per trial. cd_fp stores each
        // branch's cube fingerprint for defensive validation.
        std::atomic<int> cd_state[Move0Cache::N_ROLLS];  // 0=empty,1=computing,2=ready
        uint8_t cd_mask[Move0Cache::N_ROLLS] = {};       // bit b: cd[r][b] valid
        uint64_t cd_fp[Move0Cache::N_ROLLS][2] = {};
        CubeDecision cd[Move0Cache::N_ROLLS][2] = {};

        // Shared between trials of this position, including after move 1.
        std::unique_ptr<VarianceReductionCache> vr_cache;
        explicit Move1Cache(const RolloutConfig& config);
        ~Move1Cache();
    };

    // --- Cubeful rollout internals ---

    // Per-branch state during a cubeful trial.
    struct CubefulBranch {
        CubeInfo cube;           // Current cube state (mover's perspective)
        int basis_cube;          // For normalization (same for all branches)
        double vr_luck;          // Accumulated VR luck (basis cube units, SP perspective)
        bool finished;
        double final_equity;     // Result (basis cube units, SP perspective)
    };

    // Build ND, ordinary take and (only when needed) a finite-cube beaver.
    // Keep the first branch as the shared trajectory's checker-play policy.
    static int cube_decision_branches(const CubeInfo& cube,
                                      std::array<CubefulBranch, 3>& branches);

    // Unified trial function for both cubeless and cubeful rollout.
    //
    // When start_post_move=true: evaluates a post-move position (opponent first).
    //   Board is flipped at start. SP parity: is_sp = (move_num % 2 == 1).
    //   Used by: run_trials_parallel → rollout_position → evaluate_probs, best_move_index.
    //
    // When start_post_move=false: evaluates a pre-roll position (SP first).
    //   No flip at start. SP parity: is_sp = (move_num % 2 == 0).
    //   Used by: cubeful_cube_decision.
    //
    // When n_branches=0 (or all branches have dead cubes), all cubeful overhead
    // is skipped — zero performance cost vs a dedicated cubeless function.
    //
    // Returns: TrialResult with cubeless VR-corrected probs and equity.
    // Side effect: sets branches[b].final_equity for each active branch.
    //
    // Recording (record_paths only): when `rec` is non-null the trial is
    // recorded into it. branches[0] is then the recorded game and branches[1]
    // a continuation branch that starts finished; when branches[0] is passed,
    // branches[1] takes over the board (doubled cube, owned by the taker) for
    // the trial's cubeless accounting. `rec_opening` supplies step 0.
    struct RecordOpening;
    TrialResult run_trial_unified(
        const Board& start_board,
        bool start_post_move,
        CubefulBranch branches[], int n_branches,
        const std::pair<int,int>* dice_seq,
        int max_moves,
        Move0Cache* move0_cache = nullptr,
        Move1Cache* move1_cache = nullptr,
        RecordedTrial* rec = nullptr,
        const RecordOpening* rec_opening = nullptr) const;

    // Step-0 data of a recorded rollout, one entry per opening roll (the 21
    // canonical rolls of ALL_ROLLS). Move 0 runs no VR at stratified trial
    // counts, so these are computed once: the start board's VR fan gives the
    // (display-only) roll luck, and each opening play is evaluated at 1-ply.
    struct RecordOpening {
        CubeInfo cube;            // the recorded branch's cube at move 0
        int basis_cube = 1;
        float cube_x = 0.0f;
        std::array<double, 21> luck{};
        std::array<std::array<double, NUM_OUTPUTS>, 21> luck_cl{};
        // Filled by the move-0 prefill, before each roll's entry is published.
        std::array<std::array<float, NUM_OUTPUTS>, 21> probs_after{};
        std::array<float, 21> value_after{};
        std::array<uint16_t, 21> n_legal{};
        std::array<std::vector<RecordedCandidate>, 21> cands;
    };

    // The single cubeful trial driver behind cubeful_cube_decision and
    // record_paths: stratified cached dice, the Move0/Move1 prefill (stamped
    // with `select_cubes`), the thread pool, chunking, progress and cancel.
    // Each trial starts from a copy of templates[0..n_templates). Trial t
    // writes branch_equity[t * n_templates + b] and cubeless[t]; when
    // `recorded` is non-null it is recorded into recorded[t] and `opening`
    // (non-null) is completed by the move-0 prefill.
    void run_cubeful_trials(
        const Board& pre_roll_board,
        const CubefulBranch* templates, int n_templates,
        const CubeInfo* select_cubes, int n_select_cubes,
        double* branch_equity,
        TrialResult* cubeless,
        RecordedTrial* recorded,
        RecordOpening* opening,
        RolloutProgressCallback progress) const;

    // The move-0 choice for one opening roll, shared by every prefill. With
    // `opening`, also records that roll's step-0 data.
    Board choose_move0(const Board& start_board, int roll_idx,
                       const Strategy& strat,
                       const CubeInfo* select_cubes, int n_select_cubes,
                       float cube_x_stamp, RecordOpening* opening) const;

    // Append a recorded decision's candidates to `out`, best first with the
    // played move first: the N-ply selection's `scores` when given, else the
    // base net's 1-ply cubeful values (exact where `exact_db` covers them).
    void record_candidates(
        const std::vector<Board>& candidates, int chosen_idx,
        const std::vector<MultiPlyStrategy::ScoredCandidate>* scores,
        const BearoffDB* exact_db,
        const Board& pre_move_board, const CubeInfo& cube, float cube_x,
        std::vector<RecordedCandidate>& out) const;

    // Run N trials in parallel for a position, return mean + std error.
    RolloutResult run_trials_parallel(
        const Board& board,
        RolloutProgressCallback progress = nullptr) const;

    // GNUbg-style hierarchical permutation array for quasi-random dice.
    // 6 levels × 128 turns × 36 permutations.
    // For 36^N trials, the first N rolls are jointly stratified.
    struct PerArray {
        uint8_t perm[6][128][36];
        int seed = -1;
        void init(uint32_t s);
    };

    // Generate quasi-random dice for all trials using hierarchical permutations.
    static void generate_stratified_dice(
        int n_trials, int max_moves, uint32_t seed,
        std::vector<std::vector<std::pair<int,int>>>& dice_out);

    // Compute probs of the best move for a given roll (for VR computation).
    // Uses the provided strategy for both move selection and evaluation.
    // Returns probs from mover's perspective.
    std::array<float, NUM_OUTPUTS> best_move_probs(
        const Board& board, int d1, int d2,
        const Strategy& strat) const;

    // Resolve the worker count for trial parallelism. When n_threads=0, we
    // choose a conservative default that preserves cache locality for
    // truncated N-ply rollouts.
    int rollout_thread_count(int n_trials) const;

    // Internal helper: evaluate the best move among pre-generated candidate
    // boards (used by both VR mean computation and internal move loops).
    //
    // VR CONTRACT: the rule used here to pick the best candidate MUST match
    // the rule the trial uses to pick the move it actually plays. VR's luck
    // term is (value of the move played) - (mean over rolls of the value of
    // the move the policy would play); that has zero mean ONLY if both sides
    // rank candidates identically. When the trial selects by cubeful equity
    // (cubeful_trial_moves), pass `sel_cubes`/`n_sel_cubes`/`sel_cube_x` so
    // the mean ranks by the same cubeful criterion. Omitting them while the
    // trial selects cubefully biases every rolled-out probability and equity.
    std::array<float, NUM_OUTPUTS> best_move_probs_for_candidates(
        const Board& board, const std::vector<Board>& candidates,
        const Strategy& strat,
        int* best_index = nullptr,
        const CubeInfo* sel_cubes = nullptr,
        int n_sel_cubes = 0,
        float sel_cube_x = 0.0f) const;

    void evaluate_vr_rolls(
        const Board& board, const std::array<std::vector<Board>, 21>& candidates,
        const CubeInfo* cubes, int cube_count, float cube_x, std::array<int, 21>& picks,
        std::array<std::array<float, NUM_OUTPUTS>, 21>& probabilities,
        std::array<GameResult, 21>& results) const;

    // Precompute the move-0 choice for each opening roll.
    //
    // When `select_cubes` is non-null and `n_select_cubes > 0`
    // (cubeful_trial_moves on), the chosen move is the cubeful-best under
    // those cube states (matching the trial loop's multi-cube call exactly,
    // so cache values are byte-identical to per-trial recomputation). Only
    // the result for cubes[0] is stored in `chosen[]` — that's what the
    // shared-board MVP uses. The cube states are fixed across all trials
    // in a rollout, so the cache can be safely cube-stamped.
    void prefill_move0_cache(const Board& start_board, Move0Cache& cache,
                             int n_threads = 1,
                             SharedPosCache* shared = nullptr,
                             const CubeInfo* select_cubes = nullptr,
                             int n_select_cubes = 0) const;

    // Compute the move-1 cache entry for a specific first roll.
    // When `select_cubes` is non-null, `chosen[]` reflects cubeful-best
    // second moves under those cube states (cubes flipped internally to
    // match the move-1 mover's perspective). The selected boards determine
    // the stored static probabilities and weighted cubeless means.
    void populate_move1_cache_entry(const Move0Cache& move0_cache,
                                    int first_roll_idx,
                                    Move1Cache::Entry& entry,
                                    const CubeInfo* select_cubes = nullptr,
                                    int n_select_cubes = 0, bool is_match = false) const;

    // Precompute all move-1 cache entries. This is especially important for
    // cubeful rollouts, where move 1 is the first expensive opponent turn.
    void prefill_move1_cache(const Move0Cache& move0_cache, Move1Cache& cache,
                             int n_threads,
                             SharedPosCache* shared = nullptr,
                             const CubeInfo* select_cubes = nullptr,
                             int n_select_cubes = 0) const;
};

} // namespace bgbot
